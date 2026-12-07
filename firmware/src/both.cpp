// Recipe and Cocktail Maker in one: a start screen picks the app, and both models stay
// loaded (same shape, each with its own tokeniser), so switching is instant. Recipe Maker's
// model is at 0x190000 in flash (flash it from esp32-recipe-maker), Cocktail Maker's at
// 0x710000 (pio run -e recipe-and-cocktail -t upload_model). The single-app builds are
// main.cpp here and in esp32-recipe-maker.
//
// The inference code (llm.h, llm_s3.h, llm_s3_dot.S) comes from justinmclean/esp32-ai, a
// fork of slvDev/esp32-ai (MIT). The UI is based on
// Story Maker in esp-workshop.
//
// Memory placement:
//   flash   PLE table + token embedding, memory-mapped from the "model" partition
//   PSRAM   repacked 4-bit weights (those that don't fit internal RAM), quantised
//           attention cache, logits, drink canvas
//   SRAM    scratch, norm vectors, and as many repacked weights as fit, half for each model

#include <M5Unified.h>
#include "esp_partition.h"
#include "model_dir.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_random.h"

#define LLM_INT8_ACT 1
#include "llm_s3.h"     // the ESP32-S3 vector kernels; before llm.h
#include "llm.h"
#include "vocab.h"
#include "picks.h"
#include "recipe_picks.h"
#include "recipe_vocab.h"   // Recipe Maker's tokeniser; the cocktail model has its own (vocab.h)

// ---- tunables --------------------------------------------------------------
enum App { RECIPE, COCKTAIL };
static App app = COCKTAIL;
static int genMax() { return app == RECIPE ? 240 : 220; }   // max tokens per recipe / drink
// 0.5: with the device's 4-bit weights, 0.7 put the Unusual ingredient in 85% of drinks and
// 0.5 in 92%, with fewer method strays (8% against 12%); see training/score_drinks.py.
// Recipe Maker keeps its 0.7.
#define TEMPERATURE (app == RECIPE ? 0.7f : 0.5f)
// Where the cocktail model starts inside the "model" partition: 0x710000 in flash. Recipe
// Maker's model is at the start of the partition (0x190000).
static const size_t MODEL_OFFSET = 0x580000;
static const int   TOP_K       = 40;
// Internal RAM left for the app after the fastest weights move there from PSRAM.
static const size_t SRAM_RESERVE = 48 * 1024;

// ---- model state -----------------------------------------------------------
static Model models[2];
#define model (models[app])   // the app's model; everything below uses "model"
static Scratch s;

static void *ps(size_t n) { return heap_caps_malloc(n, MALLOC_CAP_SPIRAM); }
static void fatal(const char *msg) {
  Serial.printf("FATAL: %s\n", msg);
  M5.Display.fillScreen(TFT_BLACK);
  M5.Display.setTextColor(TFT_RED, TFT_BLACK);
  M5.Display.setTextDatum(top_left);
  M5.Display.setFont(&fonts::Font0);
  M5.Display.setTextSize(2);
  M5.Display.setCursor(4, 40);
  M5.Display.printf("FATAL: %s", msg);
  while (1) delay(1000);
}
static void *ps_or_die(size_t n, const char *what) {
  void *p = ps(n);
  if (!p) fatal(what);
  return p;
}
static void *sram_or_die(size_t n, const char *what) {
  void *p = heap_caps_malloc(n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!p) fatal(what);
  return p;
}

static void copy_norms_to_sram() {
  Cfg *c = &model.c;
  int D = c->dim, L = c->n_layers, P = c->ple_dim;
  const float **vecs[3 * 32 + 2];
  int sizes[3 * 32 + 2], n_vec = 0;
  vecs[n_vec] = &model.ple_proj_norm; sizes[n_vec++] = P;
  for (int l = 0; l < L; l++) {
    vecs[n_vec] = &model.attn_norm[l]; sizes[n_vec++] = D;
    vecs[n_vec] = &model.ffn_norm[l];  sizes[n_vec++] = D;
    vecs[n_vec] = &model.ple_norm[l];  sizes[n_vec++] = D;
  }
  vecs[n_vec] = &model.out_norm; sizes[n_vec++] = D;
  for (int i = 0; i < n_vec; i++) {
    size_t bytes = (size_t)sizes[i] * sizeof(float);
    void *dst = sram_or_die(bytes, "norm vector");
    memcpy(dst, *vecs[i], bytes);
    *vecs[i] = (const float *)dst;
  }
}

static void alloc_scratch() {
  Cfg *c = &model.c;
  int D = c->dim, L = c->n_layers, P = c->ple_dim, F = c->ffn, S = c->seq_len;
  s.x      = (float *)sram_or_die(D * 4, "x");
  s.h      = (float *)sram_or_die((F > D ? F : D) * 4, "h");
  s.qkv    = (float *)sram_or_die(3 * D * 4, "qkv");
  s.att    = (float *)sram_or_die(D * 4, "att");
  s.g1     = (float *)sram_or_die(F * 4, "g1");
  s.g2     = (float *)sram_or_die((P > F ? P : F) * 4, "g2");
  s.ple    = (float *)sram_or_die(L * P * 4, "ple");
  s.tmpP   = (float *)sram_or_die(L * P * 4, "tmpP");
  s.trow   = (float *)sram_or_die(L * P * 4, "trow");
  s.scores = (float *)sram_or_die(S * 4, "scores");
  s.logits = (float *)ps_or_die((size_t)model.out_vocab * 4, "logits");
  // The attention cache in 8-bit keys and 16-bit values (LLM_KV_QUANT), in place of floats.
  llm_kv_quant_bind(&model, &s, ps_or_die(llm_kv_main_bytes(&model), "kv cache"),
                    ps_or_die(llm_kv_key_bytes(&model), "kv keys"),
                    sram_or_die(llm_kv_hot_bytes(&model), "kv temporaries"));
}

static void load_model() {
  const esp_partition_t *part = esp_partition_find_first(
      ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "model");
  if (!part) fatal("model partition not found");
  const void *base;
  esp_partition_mmap_handle_t h;
  if (part->size <= MODEL_OFFSET ||
      esp_partition_mmap(part, 0, part->size, ESP_PARTITION_MMAP_DATA, &base, &h) != ESP_OK)
    fatal("mmap failed");
  int n[2];
  for (int a = 0; a < 2; a++) {
    app = (App)a;
    size_t off = a == RECIPE ? model_dir_find(part, "recipe", 0)   // the lookup table, else fixed
                             : model_dir_find(part, "cocktail", MODEL_OFFSET);
    if (llm_load((const uint8_t *)base + off, &model) || (a == RECIPE ? R_VOCAB_N : VOCAB_N) != model.out_vocab)
      fatal(a == RECIPE ? "no recipe model at 0x190000: flash it from esp32-recipe-maker"
                        : "no cocktail model at 0x710000: pio run -t upload_model");
    // One scratch area and KV cache serve both: the cores must have the same shape. The
    // vocabularies differ; the logits are sized for the larger (Recipe Maker's, loaded first).
    if (a == RECIPE) alloc_scratch();
    else {
      Cfg *r = &models[RECIPE].c, *c = &models[COCKTAIL].c;
      if (r->dim != c->dim || r->n_layers != c->n_layers || r->ple_dim != c->ple_dim ||
          r->ffn != c->ffn || r->seq_len != c->seq_len || r->n_heads != c->n_heads ||
          r->n_kv_heads != c->n_kv_heads || models[COCKTAIL].out_vocab > models[RECIPE].out_vocab)
        fatal("the two models differ in shape");
    }
    copy_norms_to_sram();
    // The S3's vector instructions on both cores. Internal RAM down to SRAM_RESERVE takes
    // weights, half of it for each model. If this fails, the portable code still runs.
    size_t free_sram = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    size_t budget = free_sram > SRAM_RESERVE ? free_sram - SRAM_RESERVE : 0;
    n[a] = llm_s3_init(&model, NULL, 1, a == RECIPE ? budget / 2 : budget);
  }
  app = COCKTAIL;
  Serial.printf("both models loaded: D=%d L=%d vocab=%d, PSRAM used %.2f MB, llm_s3_init %d and %d, "
                "%u KB of weights in internal RAM, %u KB internal RAM free\n",
                model.c.dim, model.c.n_layers, model.out_vocab,
                (heap_caps_get_total_size(MALLOC_CAP_SPIRAM) - heap_caps_get_free_size(MALLOC_CAP_SPIRAM)) / 1048576.0,
                n[RECIPE], n[COCKTAIL], (unsigned)(llm_s3_sram_used / 1024),
                (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024));
}

// Each app decodes with its own tokeniser's table.
static inline const unsigned char *tokBytes(int id) {
  return app == RECIPE ? R_VOCAB_BLOB + R_VOCAB_OFF[id] : VOCAB_BLOB + VOCAB_OFF[id];
}
static inline int tokLen(int id) {
  return app == RECIPE ? R_VOCAB_OFF[id + 1] - R_VOCAB_OFF[id] : VOCAB_OFF[id + 1] - VOCAB_OFF[id];
}

// ---- display basics --------------------------------------------------------
static const int BAR_H = 24;
static const int BTN_STRIP = 44;   // Again / New buttons under a finished drink
static int screenW, screenH;

static void drawBar(const char *msg, uint16_t bg = TFT_NAVY, const char *right = "") {
  M5.Display.fillRect(0, 0, screenW, BAR_H, bg);
  M5.Display.setTextColor(TFT_WHITE, bg);
  M5.Display.setTextSize(1);
  M5.Display.setFont(&fonts::FreeSansBold9pt7b);
  if (M5.Display.textWidth(msg) + M5.Display.textWidth(right) > screenW - 24)
    M5.Display.setFont(&fonts::Font2);
  // Still too long: the message matters more than the right-hand note.
  if (M5.Display.textWidth(msg) + M5.Display.textWidth(right) > screenW - 24) right = "";
  M5.Display.setTextDatum(middle_left);
  M5.Display.drawString(msg, 6, BAR_H / 2);
  M5.Display.setTextDatum(middle_right);
  M5.Display.drawString(right, screenW - 6, BAR_H / 2);
}

static const lgfx::IFont *const BUTTON_FONTS[] = { &fonts::FreeSansBold12pt7b, &fonts::FreeSansBold9pt7b,
                                                    &fonts::Font2 };

// The largest button font (index into BUTTON_FONTS) at which every label fits width w,
// so a grid of buttons shares one size.
static int buttonFont(int w, const char *const *labels, int n) {
  M5.Display.setTextSize(1);
  int i = 0;
  for (; i < 2; i++) {
    M5.Display.setFont(BUTTON_FONTS[i]);
    bool fits = true;
    for (int k = 0; k < n; k++) fits = fits && M5.Display.textWidth(labels[k]) <= w - 10;
    if (fits) break;
  }
  return i;
}

// minFont: start from this size, so a row or grid of buttons can share one size.
static void drawButton(int x, int y, int w, int h, const char *label, uint16_t fill, uint16_t text,
                       int minFont = 0) {
  M5.Display.fillRoundRect(x, y, w, h, 8, fill);
  M5.Display.setTextColor(text, fill);
  M5.Display.setTextDatum(middle_center);
  M5.Display.setTextSize(1);
  for (int i = minFont; i < 3; i++) {
    M5.Display.setFont(BUTTON_FONTS[i]);
    if (M5.Display.textWidth(label) <= w - 10) break;
  }
  M5.Display.drawString(label, x + w / 2, y + h / 2);
}

// ---- pickers -----------------------------------------------------------------
// A grid under the bar. Spirits: 3 x 4 (10 and the Unusual switch). Styles: 2 x 4 (6 and Back).
// Unusual ingredients: 3 x 4, the ones this spirit has, 11 to a page (10 and More if
// there are more than 11), and Back.
struct Grid { int cols, rows, count; };
static const Grid SPIRIT_GRID = { 3, 4, N_SPIRITS + 1 };
static const Grid STYLE_GRID = { 2, 4, N_STYLES + 1 };
// The Unusual pages: 2 x 7, so the longest names fit the portrait screen: 12 ingredients,
// More (cell 12) and Back (cell 13).
static const Grid WITH_GRID = { 2, 7, 14 };
static const int WITH_MORE = 12, WITH_BACK = 13;
// Recipe Maker's pickers: mains 2 x 7 (14), dishes 2 x 7 (12 and Back). The start screen: 1 x 2.
static const Grid MAIN_GRID = { 2, 7, N_MAINS };
static const Grid DISH_GRID = { 2, 7, N_DISHES + 1 };
static const Grid HOME_GRID = { 1, 2, 2 };
static const int BTN_UNUSUAL = N_SPIRITS, BTN_STYLE_BACK = N_STYLES;
static const uint16_t OFF_FILL = 0x2104, OFF_TEXT = 0x6B4D;   // dark grey, mid grey

static void cellRect(const Grid &g, int i, int &x, int &y, int &w, int &h) {
  const int pad = 5;
  w = (screenW - pad * (g.cols + 1)) / g.cols;
  h = (screenH - BAR_H - pad * (g.rows + 1)) / g.rows;
  x = pad + (i % g.cols) * (w + pad);
  y = BAR_H + pad + (i / g.cols) * (h + pad);
}

static int hitCell(const Grid &g, int tx, int ty) {
  for (int i = 0; i < g.count; i++) {
    int x, y, w, h;
    cellRect(g, i, x, y, w, h);
    if (tx >= x && tx < x + w && ty >= y && ty < y + h) return i;
  }
  return -1;
}

// The Unusual page lists every ingredient some spirit offers; picking one shows the spirits
// that go with it.
static int withList[N_UNUSUAL], withCount = 0, withPage = 0, pickWith = 0;
static int withSpirits[N_SPIRITS], withSpiritCount = 0;

static void listWiths() {
  withCount = 0;
  for (int u = 0; u < N_UNUSUAL; u++) {
    bool any = false;
    for (int m = 0; m < N_SPIRITS; m++) any = any || WITH_ENABLED[m][u];
    if (any) withList[withCount++] = u;
  }
}

static void listWithSpirits(int u) {
  withSpiritCount = 0;
  for (int m = 0; m < N_SPIRITS; m++) if (WITH_ENABLED[m][u]) withSpirits[withSpiritCount++] = m;
}

static bool spiritHasAny(int m) {
  for (int d = 0; d < N_STYLES; d++) if (PICK_ENABLED[m][d]) return true;
  return false;
}

static void drawSpiritPicker() {
  M5.Display.fillScreen(TFT_BLACK);
  drawBar("Pick a spirit");
  int x, y, w, h;
  cellRect(SPIRIT_GRID, 0, x, y, w, h);
  int f = buttonFont(w, SPIRIT_LABEL, N_SPIRITS);
  for (int i = 0; i < N_SPIRITS; i++) {
    cellRect(SPIRIT_GRID, i, x, y, w, h);
    bool on = spiritHasAny(i);
    drawButton(x, y, w, h, SPIRIT_LABEL[i], on ? TFT_DARKGREEN : OFF_FILL, on ? TFT_WHITE : OFF_TEXT, f);
  }
  cellRect(SPIRIT_GRID, BTN_UNUSUAL, x, y, w, h);
  drawButton(x, y, w, h, "Unusual...", TFT_PURPLE, TFT_WHITE, f);
}

static void drawStylePicker(int m) {
  M5.Display.fillScreen(TFT_BLACK);
  char t[48];
  snprintf(t, sizeof t, "%s: what style?", SPIRIT_LABEL[m]);
  drawBar(t);
  int x, y, w, h;
  cellRect(STYLE_GRID, 0, x, y, w, h);
  int f = buttonFont(w, STYLE_LABEL, N_STYLES);
  for (int i = 0; i < N_STYLES; i++) {
    cellRect(STYLE_GRID, i, x, y, w, h);
    bool on = PICK_ENABLED[m][i];
    drawButton(x, y, w, h, STYLE_LABEL[i], on ? TFT_MAROON : OFF_FILL, on ? TFT_WHITE : OFF_TEXT, f);
  }
  cellRect(STYLE_GRID, BTN_STYLE_BACK, x, y, w, h);
  drawButton(x, y, w, h, "Back", TFT_DARKGREY, TFT_WHITE, f);
}

// Page layout of the Unusual grid: how many ingredients this page shows and whether it has More.
static int withPerPage() { return withCount <= 13 ? 13 : 12; }
static int withPages() { return (withCount + withPerPage() - 1) / withPerPage(); }

static void drawWithPicker() {
  M5.Display.fillScreen(TFT_BLACK);
  char t[48];
  if (withPages() > 1) snprintf(t, sizeof t, "Unusual: pick one (%d/%d)", withPage + 1, withPages());
  else snprintf(t, sizeof t, "Unusual: pick one");
  drawBar(t, TFT_PURPLE);
  int x, y, w, h;
  cellRect(WITH_GRID, 0, x, y, w, h);
  int f = buttonFont(w, UNUSUAL_LABEL, N_UNUSUAL);
  int first = withPage * withPerPage();
  for (int i = 0; i < withPerPage() && first + i < withCount; i++) {
    cellRect(WITH_GRID, i, x, y, w, h);
    drawButton(x, y, w, h, UNUSUAL_LABEL[withList[first + i]], TFT_PURPLE, TFT_WHITE, f);
  }
  if (withPages() > 1) {
    cellRect(WITH_GRID, WITH_MORE, x, y, w, h);
    drawButton(x, y, w, h, "More", TFT_NAVY, TFT_WHITE, f);
  }
  cellRect(WITH_GRID, WITH_BACK, x, y, w, h);
  drawButton(x, y, w, h, "Back", TFT_DARKGREY, TFT_WHITE, f);
}

// The spirits that go with Unusual ingredient u, and Back.
static void drawWithSpiritPicker(int u) {
  M5.Display.fillScreen(TFT_BLACK);
  char t[48];
  snprintf(t, sizeof t, "%s with: pick a spirit", UNUSUAL_LABEL[u]);
  drawBar(t, TFT_PURPLE);
  int x, y, w, h;
  cellRect(WITH_GRID, 0, x, y, w, h);
  int f = buttonFont(w, SPIRIT_LABEL, N_SPIRITS);
  for (int i = 0; i < withSpiritCount; i++) {
    cellRect(WITH_GRID, i, x, y, w, h);
    drawButton(x, y, w, h, SPIRIT_LABEL[withSpirits[i]], TFT_DARKGREEN, TFT_WHITE, f);
  }
  cellRect(WITH_GRID, WITH_BACK, x, y, w, h);
  drawButton(x, y, w, h, "Back", TFT_DARKGREY, TFT_WHITE, f);
}

// A tap on the Unusual grid: an ingredient index, or -1 More, -2 Back, -3 nothing.
static int hitWith(int tx, int ty) {
  int b = hitCell(WITH_GRID, tx, ty);
  if (b == WITH_BACK) return -2;
  if (b == WITH_MORE && withPages() > 1) return -1;
  int i = withPage * withPerPage() + b;
  if (b < 0 || b >= withPerPage() || i >= withCount) return -3;
  return withList[i];
}

static void drawHome() {
  M5.Display.fillScreen(TFT_BLACK);
  drawBar("Recipe and Cocktail Maker");
  int x, y, w, h;
  cellRect(HOME_GRID, 0, x, y, w, h);
  drawButton(x, y, w, h, "Recipes", TFT_DARKGREEN, TFT_WHITE);
  cellRect(HOME_GRID, 1, x, y, w, h);
  drawButton(x, y, w, h, "Cocktails", TFT_MAROON, TFT_WHITE);
}

static bool mainHasAny(int m) {
  for (int d = 0; d < N_DISHES; d++) if (R_PICK_ENABLED[m][d]) return true;
  return false;
}

static void drawMainPicker() {
  M5.Display.fillScreen(TFT_BLACK);
  drawBar("Pick the main ingredient");
  int x, y, w, h;
  cellRect(MAIN_GRID, 0, x, y, w, h);
  int f = buttonFont(w, MAIN_LABEL, N_MAINS);
  for (int i = 0; i < N_MAINS; i++) {
    cellRect(MAIN_GRID, i, x, y, w, h);
    bool on = mainHasAny(i);
    drawButton(x, y, w, h, MAIN_LABEL[i], on ? TFT_DARKGREEN : OFF_FILL, on ? TFT_WHITE : OFF_TEXT, f);
  }
}

static void drawDishPicker(int m) {
  M5.Display.fillScreen(TFT_BLACK);
  char t[48];
  snprintf(t, sizeof t, "%s: what kind of dish?", MAIN_LABEL[m]);
  drawBar(t);
  int x, y, w, h;
  cellRect(DISH_GRID, 0, x, y, w, h);
  int f = buttonFont(w, DISH_LABEL, N_DISHES);
  for (int i = 0; i < N_DISHES; i++) {
    cellRect(DISH_GRID, i, x, y, w, h);
    bool on = R_PICK_ENABLED[m][i];
    drawButton(x, y, w, h, DISH_LABEL[i], on ? TFT_MAROON : OFF_FILL, on ? TFT_WHITE : OFF_TEXT, f);
  }
  cellRect(DISH_GRID, N_DISHES, x, y, w, h);
  drawButton(x, y, w, h, "Back", TFT_DARKGREY, TFT_WHITE, f);
}

// ---- drink view --------------------------------------------------------------
// The drink is drawn into a tall canvas in PSRAM. While it is written the view
// follows the newest line; once it is finished it can be dragged to scroll.
static const int CANVAS_H = 1400;
static M5Canvas page(&M5.Display);
static char cur[600];        // the line being written
static int  curLen = 0;
static int  lineY = 0;       // top of the current line in the canvas
static int  lineNo = 0;      // 0 is the title
static int  contentH = 0;    // bottom of everything drawn so far
static int  viewY = 0;       // canvas row shown at the top of the view
static bool section = false; // inside Ingredients or Method (after the title)
// Everything written so far, so a finished drink can be redrawn with its title on top: the
// cocktail model writes the title after the ingredients.
static char full[2400];
static int  fullLen = 0;

static int viewH(bool buttons) { return screenH - BAR_H - (buttons ? BTN_STRIP : 0); }

static bool follow = true;   // while writing, keep the newest line in view

// What the screen already shows, so a token that doesn't scroll the view sends only the
// rows it changed (usually one line of text) rather than the whole view.
static int  shownViewY = -1;               // viewY of the last push; -1: send everything
static bool shownBar = false;              // that push left room for the scroll bar
static int  dirtyTop = CANVAS_H, dirtyBot = 0;   // canvas rows changed since then
static int  drawnBot = 0;                  // bottom of what is drawn in the canvas

static void markDirty(int top, int bot) {
  if (top < dirtyTop) dirtyTop = top;
  if (bot > dirtyBot) dirtyBot = bot;
}

static void pushView(bool buttons) {
  int vh = viewH(buttons);
  int maxY = contentH - vh;
  if (viewY > maxY) viewY = maxY;
  if (viewY < 0) viewY = 0;
  // Scroll bar on the right edge when the drink is taller than the view. The page
  // never covers the bar's strip (text stops 6 px from the edge), and the strip is
  // painted around the bar rather than cleared first, so the bar does not flicker
  // as each token is drawn.
  bool bar = contentH > vh;
  int a = viewY, b = viewY + vh;           // canvas rows to send
  if (!buttons && viewY == shownViewY && bar == shownBar) {
    if (dirtyTop > a) a = dirtyTop;
    if (dirtyBot < b) b = dirtyBot;
  }
  M5.Display.startWrite();
  if (b > a) {
    M5.Display.setClipRect(0, BAR_H + a - viewY, bar ? screenW - 4 : screenW, b - a);
    page.pushSprite(0, BAR_H - viewY);
    M5.Display.clearClipRect();
  }
  shownViewY = buttons ? -1 : viewY;
  shownBar = bar;
  dirtyTop = CANVAS_H; dirtyBot = 0;
  if (bar) {
    int barH = vh * vh / contentH;
    if (barH < 16) barH = 16;
    int barY = BAR_H + (vh - barH) * viewY / (contentH - vh);
    int x = screenW - 4;
    M5.Display.fillRect(x, BAR_H, 4, barY - BAR_H, TFT_BLACK);
    M5.Display.fillRect(x, barY + barH, 4, BAR_H + vh - (barY + barH), TFT_BLACK);
    M5.Display.fillRect(x, barY, 4, barH, TFT_DARKGREY);   // square: every pixel repainted
  }
  M5.Display.endWrite();
}

// Swipe to scroll. Returns true if this update moved a finger on the drink.
// M5Unified calls a move a "drag" only after the finger has held still for about
// half a second; a normal swipe is a "flick", so both have to scroll.
static bool dragScroll(const m5::touch_detail_t &t, bool buttons) {
  if (!(t.isFlicking() || t.isDragging()) || t.base_y >= BAR_H + viewH(buttons)) return false;
  int dy = t.deltaY();
  if (dy) { viewY -= dy; pushView(buttons); }
  return true;
}

static bool isTitle(const char *text) {
  return !strncmp(text, "Title:", 6) || (app == RECIPE && lineNo == 0);
}

// Style for a line, chosen from what it starts with.
static void lineStyle(const char *text, const lgfx::IFont *&font, uint16_t &colour) {
  if (!strncmp(text, "Ingredients:", 12) || !strncmp(text, "Method:", 7)) {
    font = &fonts::FreeSansBold9pt7b; colour = TFT_CYAN; return;
  }
  if (isTitle(text)) { font = &fonts::FreeSansBold12pt7b; colour = TFT_YELLOW; return; }
  font = &fonts::Font2; colour = TFT_WHITE;
}

// Draw one drink line with word wrap at y. Returns the height it takes.
static int drawLine(const char *text, int y) {
  const lgfx::IFont *font;
  uint16_t colour;
  lineStyle(text, font, colour);
  if (!strncmp(text, "Title:", 6)) { text += 6; while (*text == ' ') text++; }   // draw the name only
  page.setFont(font);
  page.setTextColor(colour, TFT_BLACK);
  page.setTextDatum(top_left);
  const int left = 6, width = screenW - 12;
  const int lh = page.fontHeight() + 2;
  // Continuation rows of a list item or step are indented under its text.
  int indent = 0;
  if (text[0] == '-' && text[1] == ' ') indent = page.textWidth("- ");
  else if (isdigit((unsigned char)text[0])) {
    const char *dot = strchr(text, '.');
    if (dot && dot - text < 3) indent = page.textWidth("10. ");
  }
  int rowY = y, x = 0;
  const char *p = text;
  char word[128];
  while (*p) {
    int n = 0;
    while (*p == ' ' && n < 127) word[n++] = *p++;
    while (*p && *p != ' ' && n < 127) word[n++] = *p++;
    word[n] = 0;
    int w = page.textWidth(word);
    if (x > 0 && x + w > width) {
      rowY += lh;
      x = indent;
      char *q = word;
      while (*q == ' ') q++;
      memmove(word, q, strlen(q) + 1);
      w = page.textWidth(word);
    }
    page.drawString(word, left + x, rowY);
    x += w;
  }
  return rowY - y + lh;
}

static void titleToTop();

static void redrawCurrentLine() {
  // Below the current line the canvas is already black: clear only what it drew last time.
  int oldBot = drawnBot > lineY ? drawnBot : lineY;
  page.fillRect(0, lineY, screenW, oldBot - lineY, TFT_BLACK);
  markDirty(lineY, oldBot);
  drawnBot = lineY;
  cur[curLen] = 0;
  // The cocktail model writes its title after the ingredients. It is not drawn there: once
  // the line is finished the page is redrawn with the title on top (titleToTop).
  if (lineNo > 0 && !strncmp(cur, "Title:", 6)) { contentH = lineY; return; }
  int h = drawLine(cur, lineY);
  contentH = lineY + h;
  drawnBot = contentH;
  markDirty(lineY, contentH);
}

static void newDrinkView() {
  page.fillScreen(TFT_BLACK);
  shownViewY = -1; drawnBot = 0;
  curLen = 0; lineY = 4; lineNo = 0; contentH = 0; viewY = 0; section = false; fullLen = 0;
  follow = true;
  M5.Display.fillRect(0, BAR_H, screenW, screenH - BAR_H, TFT_BLACK);
}

// Add a generated token to the drink view. The model's text is shown as written.
static void emitText(const unsigned char *bytes, int len) {
  for (int i = 0; i < len; i++) {
    char c = (char)bytes[i];
    if (fullLen < (int)sizeof full - 1) full[fullLen++] = c;
    if (c == '\n' && lineNo > 0 && !strncmp(cur, "Title:", 6)) {
      cur[curLen] = 0;
      if (fullLen < (int)sizeof full - 1) full[fullLen] = 0;
      titleToTop();          // redraws everything so far, title first, and carries on below
      continue;
    }
    if (c == '\n') {
      redrawCurrentLine();
      lineY = contentH + (isTitle(cur) ? 6 : 0);
      if (!strncmp(cur, "Ingredients:", 12) || !strncmp(cur, "Method:", 7)) section = true;
      lineNo++;
      curLen = 0;
    } else if (c >= 32 && c < 127 && curLen < (int)sizeof cur - 1) {
      if (curLen == 0 && c == ' ') continue;   // the space after "Title:"
      cur[curLen++] = c;
    }
  }
  redrawCurrentLine();
  if (contentH > CANVAS_H - 60) contentH = CANVAS_H - 60;
  if (follow) viewY = contentH - viewH(false);
  pushView(false);
}

// Redraw the finished drink with its title line first: "Title: Gin Sour" moves above
// "Ingredients:". Nothing changes for a recipe, whose title is already first.
static void titleToTop() {
  full[fullLen] = 0;
  char *t = strstr(full, "\nTitle:");
  if (!t) return;
  char text[sizeof full];
  char *end = strchr(t + 1, '\n');
  int tl = end ? (int)(end - (t + 1)) : (int)strlen(t + 1);
  int n = snprintf(text, sizeof text, "%.*s\n", tl, t + 1);
  n += snprintf(text + n, sizeof text - n, "%.*s", (int)(t - full), full);
  if (end) snprintf(text + n, sizeof text - n, "%s", end);
  newDrinkView();
  emitText((const unsigned char *)text, strlen(text));
}

static void drawDoneButtons() {
  int y = screenH - BTN_STRIP + 4, h = BTN_STRIP - 8, w = (screenW - 24) / 3;
  M5.Display.fillRect(0, screenH - BTN_STRIP, screenW, BTN_STRIP, TFT_BLACK);
  drawButton(6, y, w, h, "Again", TFT_MAROON, TFT_WHITE);
  drawButton(12 + w, y, w, h, "New", TFT_DARKGREEN, TFT_WHITE);
  drawButton(18 + 2 * w, y, w, h, app == RECIPE ? "Cocktails" : "Recipes", TFT_NAVY, TFT_WHITE);
}

// 0 Again, 1 New, 2 the other app.
static int hitDoneButton(int tx, int ty) {
  if (ty < screenH - BTN_STRIP) return -1;
  return tx * 3 / screenW;
}

// ---- sampling --------------------------------------------------------------
static int sample(const float *logits, int n) {
  return llm_sample_top_k(logits, n, TOP_K, TEMPERATURE, esp_random() / 4294967296.0f);
}

// ---- app state machine -----------------------------------------------------
enum State { PICK_WITH_SPIRIT, HOME, PICK_MAIN, PICK_DISH, PICK_SPIRIT, PICK_STYLE, PICK_WITH, WRITING, DONE };
static State state = HOME;
static int pickMain = 0, pickDish = 0;
static int pickSpirit = 0, pickStyle = 0;   // pickStyle >= N_STYLES: Unusual ingredient pickStyle - N_STYLES
static int pos = 0, step = 0, maxSteps = 0;
static int64_t t_start = 0;
static char title[48];

static void showHome() { state = HOME; drawHome(); }
static void showMainPicker() { app = RECIPE; state = PICK_MAIN; drawMainPicker(); }
static void showDishPicker() { state = PICK_DISH; drawDishPicker(pickMain); }
static void showSpiritPicker() { app = COCKTAIL; state = PICK_SPIRIT; drawSpiritPicker(); }
static void showFirstPicker() { if (app == RECIPE) showMainPicker(); else showSpiritPicker(); }
static void showStylePicker() { state = PICK_STYLE; drawStylePicker(pickSpirit); }
static void showWithPicker() { state = PICK_WITH; listWiths(); drawWithPicker(); }

static void startRecipe(int m, int d) {
  app = RECIPE;
  pickMain = m; pickDish = d;
  snprintf(title, sizeof title, "%s %s", MAIN_LABEL[m], DISH_LABEL[d]);
  drawBar("thinking...");
  newDrinkView();
  Serial.printf("\n>>> Main: %s, Dish: %s\n", MAIN_LABEL[m], DISH_LABEL[d]);
  pos = 0; step = 0;
  // Prompt tokens before the last skip the output head: nothing reads their scores.
  int n = R_PROMPT_LEN[m][d];
  for (int i = 0; i < n; i++) llm_forward_prompt(&model, R_PROMPT_IDS[m][d][i], pos++, &s, i == n - 1);
  maxSteps = model.c.seq_len - pos;
  if (maxSteps > genMax()) maxSteps = genMax();
  t_start = esp_timer_get_time();
  state = WRITING;
}

static void startDrink(int m, int d) {
  app = COCKTAIL;
  pickSpirit = m; pickStyle = d;
  bool with = d >= N_STYLES;
  int u = d - N_STYLES;
  if (with && m == N_SPIRITS - 1) snprintf(title, sizeof title, "With %s", UNUSUAL_LABEL[u]);
  else if (with) snprintf(title, sizeof title, "%s with %s", SPIRIT_LABEL[m], UNUSUAL_LABEL[u]);
  else if (m == N_SPIRITS - 1) snprintf(title, sizeof title, "%s, no spirit", STYLE_LABEL[d]);
  else snprintf(title, sizeof title, "%s %s", SPIRIT_LABEL[m], STYLE_LABEL[d]);
  drawBar("thinking...");
  newDrinkView();
  if (with) Serial.printf("\n>>> Spirit: %s, With: %s\n", SPIRIT_WORD[m], UNUSUAL_LABEL[u]);
  else Serial.printf("\n>>> Spirit: %s, Style: %s\n", SPIRIT_WORD[m], STYLE_LABEL[d]);
  pos = 0; step = 0;
  int n = with ? WITH_PROMPT_LEN[m][u] : PROMPT_LEN[m][d];
  const unsigned short *ids = with ? WITH_PROMPT_IDS[m][u] : PROMPT_IDS[m][d];
  for (int i = 0; i < n; i++) llm_forward_prompt(&model, ids[i], pos++, &s, i == n - 1);
  emitText((const unsigned char *)"Ingredients:", 12);   // the prompt ends with it
  maxSteps = model.c.seq_len - pos;
  if (maxSteps > genMax()) maxSteps = genMax();
  t_start = esp_timer_get_time();
  state = WRITING;
}

static void finishDrink(bool stopped) {
  float secs = (esp_timer_get_time() - t_start) / 1e6f;
  float toks = step / secs;
  Serial.printf("\n--- %s: %d tokens in %.1f s, %.2f tok/s ---\n",
                stopped ? "stopped" : "done", step, secs, toks);
  char buf[24];
  snprintf(buf, sizeof buf, "%.1f tok/s", toks);
  drawBar(app == RECIPE ? "Made by AI: check times" : "Made by AI: taste it first", TFT_DARKGREY, buf);
  if (!strncmp(cur, "Title:", 6) || strstr(full, "\nTitle:")) titleToTop();
  drawDoneButtons();
  viewY = 0;            // back to the title
  pushView(true);
  state = DONE;
}

static void stepDrink() {
  int tok = sample(s.logits, model.out_vocab);
  if (tok == EOT_ID) { finishDrink(false); return; }
  const unsigned char *b = tokBytes(tok);
  int len = tokLen(tok);
  if ((int)Serial.availableForWrite() >= len) Serial.write(b, len);
  step++;
  emitText(b, len);
  llm_forward(&model, tok, pos++, &s);
  if ((step & 7) == 0) {
    char buf[24];
    snprintf(buf, sizeof buf, "%.1f tok/s", step * 1e6f / (esp_timer_get_time() - t_start));
    drawBar(title, TFT_NAVY, buf);
  }
  if (step >= maxSteps) finishDrink(true);
}

// ---- serial: "gin sour", "gin with chartreuse", "gin", "again", "new", "shot", "tap X Y" --
// "shot" sends the screen as raw RGB565 rows (tools/screenshot.py makes a PNG).
static void screenshot() {
  static uint16_t row[320];
  Serial.printf("SHOT %d %d\n", screenW, screenH);
  for (int y = 0; y < screenH; y++) {
    M5.Display.readRect(0, y, screenW, 1, row);
    Serial.write((const uint8_t *)row, screenW * 2);
  }
  Serial.flush();
}

static bool readSerialLine(char *buf, int cap) {
  static int len = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r' || c == '\n') {
      if (len == 0) continue;
      buf[len] = 0; len = 0;
      return true;
    }
    if (len < cap - 1) buf[len++] = c;
  }
  return false;
}

static int findLabel(const char *const *labels, int n, const char *word) {
  for (int i = 0; i < n; i++) if (!strcasecmp(labels[i], word)) return i;
  return -1;
}

// "gin", "no spirit", "none" or "other" -> spirit index, or -1.
static int findSpirit(const char *word) {
  int m = findLabel(SPIRIT_WORD, N_SPIRITS, word);
  if (m < 0) m = findLabel(SPIRIT_LABEL, N_SPIRITS, word);
  if (m < 0 && (!strcasecmp(word, "none") || !strcasecmp(word, "no"))) m = N_SPIRITS - 1;
  if (m < 0 && !strcasecmp(word, "whiskey")) m = findLabel(SPIRIT_WORD, N_SPIRITS, "whisky");
  return m;
}

static void again() { if (app == RECIPE) startRecipe(pickMain, pickDish); else startDrink(pickSpirit, pickStyle); }

// "pumpkin soup", "pumpkin": Recipe Maker's serial commands.
static bool recipeCommand(char *line) {
  char *sp = strchr(line, ' ');
  if (!sp) {
    int m = findLabel(MAIN_LABEL, N_MAINS, line);
    if (m < 0 || state == WRITING) return false;
    app = RECIPE; pickMain = m; showDishPicker();
    return true;
  }
  *sp = 0;
  int m = findLabel(MAIN_LABEL, N_MAINS, line), d = findLabel(DISH_LABEL, N_DISHES, sp + 1);
  *sp = ' ';
  if (m < 0 || d < 0) return false;
  if (!R_PICK_ENABLED[m][d]) { Serial.println("that pair is greyed out (too few recipes)"); return true; }
  if (state == WRITING) finishDrink(true);
  startRecipe(m, d);
  return true;
}

static bool fakeTap = false;
static int fakeX = 0, fakeY = 0;

static void serialCommand(char *line) {
  if (!strncasecmp(line, "tap ", 4)) {   // "tap 160 120": a touch at that point
    if (sscanf(line + 4, "%d %d", &fakeX, &fakeY) == 2) fakeTap = true;
    return;
  }
  if (!strcasecmp(line, "again")) { if (state == DONE) again(); return; }
  if (!strcasecmp(line, "new")) { if (state != WRITING) showFirstPicker(); return; }
  if (!strcasecmp(line, "home")) { if (state != WRITING) showHome(); return; }
  if (!strcasecmp(line, "recipes")) { if (state != WRITING) showMainPicker(); return; }
  if (!strcasecmp(line, "cocktails")) { if (state != WRITING) showSpiritPicker(); return; }
  if (recipeCommand(line)) return;
  if (!strcasecmp(line, "shot")) { screenshot(); return; }
  if (!strncasecmp(line, "no spirit", 9)) memmove(line + 2, line + 9, strlen(line + 9) + 1);  // "no sour"
  char *w = strcasestr(line, " with ");
  if (w) {   // "gin with chartreuse", "no with campari"
    *w = 0;
    int m = findSpirit(line), u = findLabel(UNUSUAL_LABEL, N_UNUSUAL, w + 6);
    if (m < 0 || u < 0) { Serial.println("unknown spirit or Unusual ingredient"); return; }
    if (!WITH_ENABLED[m][u]) { Serial.println("too few drinks with that spirit and ingredient"); return; }
    if (state == WRITING) finishDrink(true);
    startDrink(m, N_STYLES + u);
    return;
  }
  char *sp = strrchr(line, ' ');
  if (!sp) {
    int m = findSpirit(line);   // a spirit alone: show its styles
    if (m >= 0 && state != WRITING) { pickSpirit = m; showStylePicker(); return; }
    Serial.println("type a spirit and a style, e.g. gin sour");
    return;
  }
  *sp = 0;
  int m = findSpirit(line), d = findLabel(STYLE_LABEL, N_STYLES, sp + 1);
  if (m < 0 || d < 0) { Serial.println("unknown spirit or style"); return; }
  if (!PICK_ENABLED[m][d]) { Serial.println("that pair is greyed out (too few drinks)"); return; }
  if (state == WRITING) finishDrink(true);
  startDrink(m, d);
}

// ---- setup / loop ------------------------------------------------------------
void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  Serial.begin(115200);
  M5.Display.setRotation(1);
  screenW = M5.Display.width();
  screenH = M5.Display.height();
  M5.Display.fillScreen(TFT_BLACK);
  drawBar("loading model...");
  Serial.println("\n=== Recipe and Cocktail Maker ===");

  load_model();
  page.setPsram(true);
  page.setColorDepth(8);
  if (!page.createSprite(screenW, CANVAS_H)) fatal("drink canvas");
  Serial.println("ready: type \"pumpkin soup\", \"gin sour\", \"gin with chartreuse\", home, recipes or cocktails");
  showHome();
}

void loop() {
  M5.update();
  auto t = M5.Touch.getDetail();
  // A tap is a real touch, or "tap X Y" over serial (the same code path, for testing).
  bool click = t.wasClicked() || fakeTap;
  int tx = fakeTap ? fakeX : t.x, ty = fakeTap ? fakeY : t.y;
  fakeTap = false;

  static char line[64];
  if (readSerialLine(line, sizeof line)) { serialCommand(line); if (!fakeTap) return; }

  // A long press on any picker goes back to the start screen.
  if (t.wasHold() && state != WRITING && state != DONE && state != HOME) { showHome(); return; }

  switch (state) {
    case HOME:
      if (click) {
        int b = hitCell(HOME_GRID, tx, ty);
        if (b == 0) showMainPicker();
        else if (b == 1) showSpiritPicker();
      }
      break;
    case PICK_MAIN:
      if (click) {
        int b = hitCell(MAIN_GRID, tx, ty);
        if (b >= 0 && mainHasAny(b)) { pickMain = b; showDishPicker(); }
      }
      break;
    case PICK_DISH:
      if (click) {
        int b = hitCell(DISH_GRID, tx, ty);
        if (b == N_DISHES) showMainPicker();
        else if (b >= 0 && R_PICK_ENABLED[pickMain][b]) startRecipe(pickMain, b);
      }
      break;
    case PICK_SPIRIT:
      if (click) {
        int b = hitCell(SPIRIT_GRID, tx, ty);
        if (b == BTN_UNUSUAL) { withPage = 0; showWithPicker(); }
        else if (b >= 0 && spiritHasAny(b)) { pickSpirit = b; showStylePicker(); }
      }
      break;
    case PICK_STYLE:
      if (click) {
        int b = hitCell(STYLE_GRID, tx, ty);
        if (b == BTN_STYLE_BACK) showSpiritPicker();
        else if (b >= 0 && b < N_STYLES && PICK_ENABLED[pickSpirit][b]) startDrink(pickSpirit, b);
      }
      break;
    case PICK_WITH:
      if (click) {
        int u = hitWith(tx, ty);
        if (u == -2) showSpiritPicker();
        else if (u == -1) { withPage = (withPage + 1) % withPages(); drawWithPicker(); }
        else if (u >= 0) {
          pickWith = u;
          listWithSpirits(u);
          if (withSpiritCount == 1) startDrink(withSpirits[0], N_STYLES + u);
          else { state = PICK_WITH_SPIRIT; drawWithSpiritPicker(u); }
        }
      }
      break;
    case PICK_WITH_SPIRIT:
      if (click) {
        int b = hitCell(WITH_GRID, tx, ty);
        if (b == WITH_BACK) showWithPicker();
        else if (b >= 0 && b < withSpiritCount) startDrink(withSpirits[b], N_STYLES + pickWith);
      }
      break;
    case WRITING:
      // A drag scrolls back through what is written so far and stops the view
      // following; a tap stops the drink early.
      if (dragScroll(t, false)) follow = false;
      if (click) finishDrink(true);
      else stepDrink();
      break;
    case DONE: {
      dragScroll(t, true);
      if (click) {
        int b = hitDoneButton(tx, ty);
        if (b == 0) again();
        else if (b == 1) showFirstPicker();
        else if (b == 2) { if (app == RECIPE) showSpiritPicker(); else showMainPicker(); }
      }
      break;
    }
  }
  if (state != WRITING) delay(10);
}
