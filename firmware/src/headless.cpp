// Cocktail Maker without a screen: for any ESP32-S3 board with PSRAM. Type a spirit and a
// style over serial (115200), e.g. "gin sour", "no fizzy" or "rye with Benedictine", and it writes a drink back as
// it goes. Same model, prompts and sampling as the CoreS3 app.

#include <Arduino.h>
#include "esp_partition.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_random.h"

#define LLM_INT8_ACT 1
#include "llm_s3.h"     // the ESP32-S3 vector kernels; before llm.h
#include "llm.h"
#include "vocab.h"
#include "picks.h"

#ifndef MODEL_OFFSET
#define MODEL_OFFSET 0   // where the model starts inside the "model" partition
#endif
static const int N_GENERATE = 220;
static const float TEMPERATURE = 0.5f;   // as the CoreS3 app
static const int TOP_K = 40;

static Model model;
static Scratch s;

static void *ps(size_t n) {   // PSRAM when there is some, else internal RAM
  void *p = heap_caps_malloc(n, MALLOC_CAP_SPIRAM);
  return p ? p : malloc(n);
}

static bool load() {
  const esp_partition_t *part = esp_partition_find_first(
      ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "model");
  if (!part) { Serial.println("no \"model\" partition: check the partition table"); return false; }
  const void *base;
  esp_partition_mmap_handle_t h;
  if (esp_partition_mmap(part, MODEL_OFFSET, part->size - MODEL_OFFSET, ESP_PARTITION_MMAP_DATA, &base, &h) != ESP_OK ||
      llm_load((const uint8_t *)base, &model) || model.out_vocab != VOCAB_N) {
    Serial.println("no cocktail model: pio run -e <this env> -t upload_model");
    return false;
  }
  Cfg *c = &model.c;
  int D = c->dim, L = c->n_layers, P = c->ple_dim, F = c->ffn, S = c->seq_len;
  s.x = (float *)ps(D * 4); s.h = (float *)ps((F > D ? F : D) * 4); s.qkv = (float *)ps(3 * D * 4);
  s.att = (float *)ps(D * 4); s.g1 = (float *)ps(F * 4); s.g2 = (float *)ps((P > F ? P : F) * 4);
  s.ple = (float *)ps(L * P * 4); s.tmpP = (float *)ps(L * P * 4); s.trow = (float *)ps(L * P * 4);
  s.scores = (float *)ps(S * 4); s.logits = (float *)ps(model.out_vocab * 4);
  // The attention cache in 8-bit keys and 16-bit values (LLM_KV_QUANT), in place of floats.
  void *kv = ps(llm_kv_main_bytes(&model)), *keys = ps(llm_kv_key_bytes(&model));
  void *hot = heap_caps_malloc(llm_kv_hot_bytes(&model), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!kv || !keys || !hot || !s.logits) { Serial.println("not enough memory: this needs an ESP32-S3 with PSRAM"); return false; }
  llm_kv_quant_bind(&model, &s, kv, keys, hot);
  // The S3's vector instructions on both cores, with weights in internal RAM down to 48 KB free.
  size_t free_sram = heap_caps_get_free_size(MALLOC_CAP_INTERNAL), keep = 48 * 1024;
  int n = llm_s3_init(&model, NULL, 1, free_sram > keep ? free_sram - keep : 0);
  Serial.printf("cocktail model loaded: %d layers, width %d, llm_s3_init %d, %u KB of weights in internal RAM\n",
                L, D, n, (unsigned)(llm_s3_sram_used / 1024));
  return true;
}

static int sample(const float *logits, int n) {
  return llm_sample_top_k(logits, n, TOP_K, TEMPERATURE, esp_random() / 4294967296.0f);
}

// d < N_STYLES: a style; otherwise the Unusual ingredient d - N_STYLES.
static void write_drink(int m, int d) {
  bool with = d >= N_STYLES;
  if (with) Serial.printf("\n>>> Spirit: %s, With: %s\n", SPIRIT_WORD[m], UNUSUAL_LABEL[d - N_STYLES]);
  else Serial.printf("\n>>> Spirit: %s, Style: %s\n", SPIRIT_WORD[m], STYLE_LABEL[d]);
  int64_t t0 = esp_timer_get_time();
  int pos = 0, step = 0;
  int n = with ? WITH_PROMPT_LEN[m][d - N_STYLES] : PROMPT_LEN[m][d];
  const unsigned short *ids = with ? WITH_PROMPT_IDS[m][d - N_STYLES] : PROMPT_IDS[m][d];
  for (int i = 0; i < n; i++) llm_forward_prompt(&model, ids[i], pos++, &s, i == n - 1);
  Serial.print("Ingredients:");   // the prompt ends with it; the title comes after the list
  int max_steps = model.c.seq_len - pos < N_GENERATE ? model.c.seq_len - pos : N_GENERATE;
  for (; step < max_steps; step++) {
    int tok = sample(s.logits, model.out_vocab);
    if (tok == EOT_ID) break;
    Serial.write(VOCAB_BLOB + VOCAB_OFF[tok], VOCAB_OFF[tok + 1] - VOCAB_OFF[tok]);
    llm_forward(&model, tok, pos++, &s);
  }
  float secs = (esp_timer_get_time() - t0) / 1e6f;
  Serial.printf("\n--- done: %d tokens in %.1f s, %.2f tok/s ---\n", step, secs, step / secs);
}

static int find(const char *const *labels, int n, const char *word) {
  for (int i = 0; i < n; i++) if (!strcasecmp(labels[i], word)) return i;
  return -1;
}

static bool ready = false;

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("\n=== Cocktail Maker (no screen) ===");
  ready = load();
  if (ready) Serial.println("type a spirit and a style, e.g. gin sour");
}

void loop() {
  static char line[64];
  static int len = 0;
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch != '\r' && ch != '\n') { if (len < 63) line[len++] = ch; continue; }
    if (!len) continue;
    line[len] = 0;
    len = 0;
    if (!ready) { Serial.println("not ready: see the messages above"); continue; }
    if (!strncasecmp(line, "no spirit", 9)) memmove(line + 2, line + 9, strlen(line + 9) + 1);
    char *w = strcasestr(line, " with ");
    if (w) {
      *w = 0;
      int m = find(SPIRIT_WORD, N_SPIRITS, line), u = find(UNUSUAL_LABEL, N_UNUSUAL, w + 6);
      if (m < 0 && (!strcasecmp(line, "no") || !strcasecmp(line, "none"))) m = N_SPIRITS - 1;
      if (m < 0 || u < 0) { Serial.println("unknown spirit or Unusual ingredient"); continue; }
      if (!WITH_ENABLED[m][u]) { Serial.println("too few training drinks for that pair"); continue; }
      write_drink(m, N_STYLES + u);
      continue;
    }
    char *sp = strrchr(line, ' ');
    if (!sp) { Serial.println("type a spirit and a style, e.g. gin sour"); continue; }
    *sp = 0;
    int m = find(SPIRIT_WORD, N_SPIRITS, line), d = find(STYLE_LABEL, N_STYLES, sp + 1);
    if (m < 0 && (!strcasecmp(line, "no") || !strcasecmp(line, "none"))) m = N_SPIRITS - 1;
    if (m < 0 || d < 0) { Serial.println("unknown spirit or style"); continue; }
    if (!PICK_ENABLED[m][d]) { Serial.println("too few training drinks for that pair"); continue; }
    write_drink(m, d);
  }
  delay(5);
}
