/* Cocktail Maker on a computer: the same model file, inference code (firmware/src/llm.h),
 * prompts and sampling as the device, with the same 8-bit arithmetic, printing the
 * drink as it is written.
 *
 *   cc -O2 -o cocktail host/cocktail.c -lm
 *   ./cocktail gin sour               a spirit and a style
 *   ./cocktail rum tiki -n 3          three drinks
 *   ./cocktail none fizzy             no spirit (liqueurs, wine, vermouth)
 *   ./cocktail rye with Benedictine   a spirit with an Unusual ingredient
 *   ./cocktail -t 0.8 -s 7 whisky stirred   temperature and random seed
 *   ./cocktail --list                 the spirits and styles, and which pairs work
 *   ./cocktail --score 10 > d.txt     10 drinks for every pair the device offers, in the
 *                                     model's own layout, for training/score_drinks.py --from
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <ctype.h>
#include <time.h>

#define LLM_INT8_ACT 1
#include "../firmware/src/llm.h"
#include "../firmware/src/picks.h"
#include "../firmware/src/vocab.h"

#define N_GENERATE 220   /* as on the device */
#define TOP_K 40

static uint64_t rng_state;
static uint32_t rnd(void) {   /* xorshift64 */
  rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
  return (uint32_t)rng_state;
}

/* Top-k sampling, as the device's sample(). */
static int sample(const float *logits, int n, float temperature) {
  int idx[TOP_K];
  float val[TOP_K], pr[TOP_K];
  int cnt = 0;
  for (int v = 0; v < n; v++) {
    float x = logits[v];
    if (cnt < TOP_K || x > val[TOP_K - 1]) {
      int i = cnt < TOP_K ? cnt++ : TOP_K - 1;
      while (i > 0 && val[i - 1] < x) { val[i] = val[i - 1]; idx[i] = idx[i - 1]; i--; }
      val[i] = x; idx[i] = v;
    }
  }
  float mx = val[0], sum = 0.f;
  for (int i = 0; i < cnt; i++) { pr[i] = expf((val[i] - mx) / temperature); sum += pr[i]; }
  float r = (rnd() / 4294967296.0f) * sum;
  for (int i = 0; i < cnt; i++) { r -= pr[i]; if (r <= 0.f) return idx[i]; }
  return idx[cnt - 1];
}

/* Write one drink after the prompt into out (the model's layout: title after the list).
 * Returns 1 if it ended, 0 if it hit the token limit. */
static int write_drink(Model *m, Scratch *s, const unsigned short *ids, int np, float temperature,
                       char *out, int cap) {
  int pos = 0, n = 0, ended = 0;
  for (int i = 0; i < np; i++) llm_forward(m, ids[i], pos++, s);
  int S = m->c.seq_len, max_steps = S - pos < N_GENERATE ? S - pos : N_GENERATE;
  for (int step = 0; step < max_steps; step++) {
    int tok = sample(s->logits, m->out_vocab, temperature);
    if (tok == EOT_ID) { ended = 1; break; }
    int len = VOCAB_OFF[tok + 1] - VOCAB_OFF[tok];
    if (n + len < cap) { memcpy(out + n, VOCAB_BLOB + VOCAB_OFF[tok], len); n += len; }
    llm_forward(m, tok, pos++, s);
  }
  out[n] = 0;
  return ended;
}

static int find(const char *const *labels, int n, const char *word) {
  for (int i = 0; i < n; i++) if (!strcasecmp(labels[i], word)) return i;
  return -1;
}

static void list_picks(void) {
  printf("%-10s", "");
  for (int d = 0; d < N_STYLES; d++) printf(" %-8s", STYLE_LABEL[d]);
  printf("\n");
  for (int m = 0; m < N_SPIRITS; m++) {
    printf("%-10s", m == N_SPIRITS - 1 ? "none" : SPIRIT_WORD[m]);
    for (int d = 0; d < N_STYLES; d++) printf(" %-8s", PICK_ENABLED[m][d] ? "yes" : "-");
    printf("\n");
  }
  printf("\nwith an Unusual ingredient (cocktail <spirit> with <ingredient>):\n");
  for (int m = 0; m < N_SPIRITS; m++) {
    printf("%-10s", m == N_SPIRITS - 1 ? "none" : SPIRIT_WORD[m]);
    int first = 1;
    for (int u = 0; u < N_UNUSUAL; u++)
      if (WITH_ENABLED[m][u]) { printf("%s%s", first ? " " : ", ", UNUSUAL_LABEL[u]); first = 0; }
    printf("\n");
  }
}

int main(int argc, char **argv) {
  const char *model_path = "firmware/model/model.bin", *words[2] = {0, 0};
  char with_word[64] = "";
  int count = 1, nw = 0, score_n = 0;
  float temperature = 0.5f;   /* as on the device */
  rng_state = (uint64_t)time(NULL) * 2654435761ULL + 1;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-n") && i + 1 < argc) count = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-t") && i + 1 < argc) temperature = atof(argv[++i]);
    else if (!strcmp(argv[i], "-s") && i + 1 < argc) rng_state = strtoull(argv[++i], 0, 10) * 2654435761ULL + 1;
    else if (!strcmp(argv[i], "-m") && i + 1 < argc) model_path = argv[++i];
    else if (!strcmp(argv[i], "--list")) { list_picks(); return 0; }
    else if (!strcmp(argv[i], "--score") && i + 1 < argc) score_n = atoi(argv[++i]);
    else if (!strcasecmp(argv[i], "with") && nw == 1 && i + 1 < argc) {
      /* the words up to the next option are the ingredient: "Cherry Heering" */
      for (i++; i < argc && argv[i][0] != '-'; i++) {
        if (with_word[0]) strncat(with_word, " ", sizeof with_word - strlen(with_word) - 1);
        strncat(with_word, argv[i], sizeof with_word - strlen(with_word) - 1);
      }
      i--;
      words[nw++] = with_word;
    }
    else if (nw < 2) words[nw++] = argv[i];
    else { nw = 3; break; }
  }
  if (nw != 2 && !score_n) {
    fprintf(stderr, "usage: cocktail [-n count] [-t temperature] [-s seed] [-m model.bin] <spirit> <style>\n"
                    "       cocktail [options] <spirit> with <ingredient>\n"
                    "       cocktail --list\n");
    return 1;
  }
  int is_with = 0, mi = 0, di = 0;
  if (!score_n) {
  is_with = words[1] == with_word;
  mi = find(SPIRIT_WORD, N_SPIRITS, words[0]);
  di = is_with ? find(UNUSUAL_LABEL, N_UNUSUAL, words[1]) : find(STYLE_LABEL, N_STYLES, words[1]);
  if (mi < 0 && (!strcasecmp(words[0], "none") || !strcasecmp(words[0], "no"))) mi = N_SPIRITS - 1;
  if (mi < 0 && !strcasecmp(words[0], "whiskey")) mi = find(SPIRIT_WORD, N_SPIRITS, "whisky");
  if (mi < 0 || di < 0) { fprintf(stderr, "unknown spirit, style or ingredient: see cocktail --list\n"); return 1; }
  if (is_with ? !WITH_ENABLED[mi][di] : !PICK_ENABLED[mi][di]) {
    fprintf(stderr, "%s %s has too few training drinks: see cocktail --list\n", words[0], words[1]);
    return 1;
  }
  }

  FILE *f = fopen(model_path, "rb");
  if (!f) { fprintf(stderr, "can't open %s (run from the repo root, or pass -m)\n", model_path); return 1; }
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  uint8_t *base = malloc(n);
  if (fread(base, 1, n, f) != (size_t)n) return 1;
  fclose(f);
  Model m;
  if (llm_load(base, &m) || m.out_vocab != VOCAB_N) { fprintf(stderr, "not the cocktail model\n"); return 1; }
  /* Stage weights to int8, as the device does, so the arithmetic matches it. */
  llm_stage_core_int8_alloc(&m, malloc);
  void *head = malloc(llm_stage_int8_bytes(&m.out_head));
  llm_stage_int8(&m.out_head, head);
  Cfg *c = &m.c;
  int D = c->dim, L = c->n_layers, P = c->ple_dim, F = c->ffn, S = c->seq_len;
  Scratch s;
  s.x = malloc(D * 4); s.h = malloc((F > D ? F : D) * 4); s.qkv = malloc(3 * D * 4); s.att = malloc(D * 4);
  s.g1 = malloc(F * 4); s.g2 = malloc((P > F ? P : F) * 4); s.ple = malloc(L * P * 4);
  s.tmpP = malloc(L * P * 4); s.trow = malloc(L * P * 4); s.scores = malloc(S * 4);
  s.logits = malloc(m.out_vocab * 4);
  s.kcache = malloc((size_t)L * S * D * 4); s.vcache = malloc((size_t)L * S * D * 4);

  static char out[4096];
  if (score_n) {
    /* Every pair the device offers, the style pairs then the Unusual ones. */
    for (int w = 0; w < 2; w++)
      for (int a = 0; a < N_SPIRITS; a++)
        for (int b = 0; b < (w ? N_UNUSUAL : N_STYLES); b++) {
          if (w ? !WITH_ENABLED[a][b] : !PICK_ENABLED[a][b]) continue;
          for (int k = 0; k < score_n; k++) {
            int ended = write_drink(&m, &s, w ? WITH_PROMPT_IDS[a][b] : PROMPT_IDS[a][b],
                                    w ? WITH_PROMPT_LEN[a][b] : PROMPT_LEN[a][b], temperature, out, sizeof out);
            char style[32];
            snprintf(style, sizeof style, "%s", STYLE_LABEL[w ? 0 : b]);
            for (char *p = style; *p; p++) *p = (char)tolower((unsigned char)*p);
            printf("Spirit: %s\n%s: %s\nIngredients:%s\n%s\n", SPIRIT_WORD[a], w ? "With" : "Style",
                   w ? UNUSUAL_LABEL[b] : style, out, ended ? "<|endoftext|>" : "<|cut|>");
          }
        }
    return 0;
  }
  for (int k = 0; k < count; k++) {
    if (k) printf("\n----\n\n");
    int np = is_with ? WITH_PROMPT_LEN[mi][di] : PROMPT_LEN[mi][di];
    const unsigned short *ids = is_with ? WITH_PROMPT_IDS[mi][di] : PROMPT_IDS[mi][di];
    /* The model writes the title after the ingredients; print it first, as the device
     * shows a finished drink. */
    static char gen[4096];
    write_drink(&m, &s, ids, np, temperature, gen, sizeof gen);
    int n = snprintf(out, sizeof out, "Ingredients:%s", gen);
    (void)n;
    char *t = strstr(out, "\nTitle:");
    if (t) {
      char *end = strchr(t + 1, '\n');
      int tl = end ? (int)(end - (t + 1)) : (int)strlen(t + 1);
      printf("%.*s\n%.*s%s\n", tl, t + 1, (int)(t - out), out, end ? end : "");
    } else {
      printf("%s\n", out);
    }
  }
  return 0;
}
