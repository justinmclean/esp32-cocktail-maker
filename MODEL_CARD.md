---
license: cc-by-nc-4.0
library_name: esp32-ai
pipeline_tag: text-generation
language:
- en
tags:
- esp32
- esp32-s3
- microcontroller
- embedded
- edge
- per-layer-embeddings
- int4
- cocktails
- drinks
datasets:
- mbien/recipe_nlg
base_model:
- jmclean/esp32-recipe-maker
---

# Model Card for ESP32 Cocktail Maker

An 8.2-million-parameter transformer (1.1 million in its core) that writes new cocktails,
in Australian bar measures, on an ESP32-S3 microcontroller (M5Stack CoreS3), with nothing
off the chip. Pick a spirit and a style, or an unusual ingredient, and it writes an
ingredient list, a name and a method in 10 to 15 seconds.

![A drink written on the device](drink.png)

## Model Details

### Model Description

The model is prompted with `Spirit: <spirit>`, then `Style: <style>` or
`With: <ingredient>`, then `Ingredients:`, and writes the rest of the drink as text: the
ingredient list, `Title:` with a name, and `Method:`. There are 10 spirits (gin, vodka, rum,
tequila, bourbon, rye, scotch, whisky, brandy, other), 6 styles (sour, stirred, highball,
fizzy, creamy, tiki) and 22 Unusual ingredients (absinthe, Campari, elderflower, Chartreuse,
sherry, maraschino, cherry liqueur, Benedictine, Aperol, cassis, Lillet, orgeat, Galliano,
port, amaro, Cynar, Pimm's, sloe gin, Fernet, Drambuie, falernum, allspice dram); 38 spirit
and style pairs and 64 spirit and ingredient pairs have enough training drinks to use. It
runs on the ESP32-S3 with 4-bit weights at about 6.5 tokens a second.

- **Developed by:** Justin McLean
- **Model type:** decoder-only transformer with per-layer embeddings, byte-level BPE
  tokenizer with 8,192 tokens (Recipe Maker's)
- **Language:** English (Australian)
- **License:** CC BY-NC 4.0
- **Finetuned from:** [jmclean/esp32-recipe-maker](https://huggingface.co/jmclean/esp32-recipe-maker)
- **Inference code:** [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai) (MIT)

### Model Sources

- **Repository:** https://github.com/justinmclean/esp32-cocktail-maker

## Uses

### Direct Use

Writing made-up cocktails for fun, demos and learning, on an ESP32-S3 board or on a
computer (the repository's `host/cocktail.c`).

### Out-of-Scope Use

Serving drinks without tasting them, advice on alcohol or drinking, commercial use (see
Licence), or prompts other than the picks above.

## Bias, Risks, and Limitations

- The drinks are made up. Most hold one standard serve of alcohol (20 to 120 ml), but
  balance and strength are the model's guess.
- About one drink in 14 is named after a classic it is not (gin, lime and sugar called a
  Singapore Sling); real drinks do this 0.6% of the time.
- About one drink in twenty lists an ingredient twice, and about one in ten has a method
  naming something the list lacks.
- The training drinks come from US recipe websites, converted to Australian measures and
  names; the choice of drinks reflects those sites, not Australian bars.
- Hot drinks, drinks set on fire and drinks with crude names were left out of training.

### Recommendations

Use temperature 0.5 (the device's setting) with top-k 40. Taste before serving.

## How to Get Started with the Model

On a computer, with only a C compiler, from the GitHub repository:

```bash
cc -O2 -o cocktail host/cocktail.c -lm
```

```bash
./cocktail rye with Benedictine
```

On an M5Stack CoreS3, from the repository's `firmware/` folder:

```bash
pio run -e m5stack-cores3 -t upload_model
```

```bash
pio run -e m5stack-cores3 -t upload
```

## Files

- `model.bin`: the device model, 4-bit weights (4.2 MB). Flashed at 0xA00000.
- `tokenizer.json`: Recipe Maker's byte-level BPE tokeniser (8,192 tokens).
- `cocktail-maker.safetensors`: full-precision weights (33 MB), for fine-tuning. The
  repository's `training/weights.py` turns them into a checkpoint training can start from.

## Training Details

### Training Data

The drinks in RecipeNLG (2.2 million recipes from US websites; the copy at
[SandhyaKilari/RecipeNLG_dataset](https://huggingface.co/datasets/SandhyaKilari/RecipeNLG_dataset)): of 282,785 rows that name alcohol, 7,593 single drinks are kept, after dropping
food, batches, hot drinks, drinks set on fire, crude names, cookbooks.com, mixes and
mislabelled classics. Each is converted by the repository's `training/convert_drinks.py`:
Australian bar measures (5, 10, 15, 20, 30, 45, 60, 90 ml, then 30 ml steps), brands to
what is in the bottle, Australian names and spelling, and a spirit and style label from
rules. A drink using an Unusual ingredient is also trained with `With:` in place of its
style, with that ingredient listed first. 3% is held out for validation. RecipeNLG's terms
allow only non-commercial research and educational use.

### Training Procedure

Fine-tuned from Recipe Maker's model for 1,200 steps (batch 16 x 256 tokens, AdamW,
learning rate 3e-4 with 100 warmup steps and cosine decay), on next-token prediction with
these penalties added (unlikelihood training):

- continuing an ingredient name into an earlier line's;
- every 4 steps, on ingredient lists and titles the model writes itself: a line repeating
  an earlier one, and a title naming a classic drink the ingredients are not (99 classics
  and their defining ingredients);
- a method naming an ingredient the list lacks, and a method step listing something twice.

The last 600 steps are quantisation-aware: forward and backward use the weights rounded to
4 bits as the device has them, and updates go to the full-precision weights.

#### Speeds, Sizes, Times

- 8.2 million parameters (1.1 million in the core); 4.2 MB on the device at 4 bits
- About 8 minutes of training on an Apple M3 MacBook
- On the device: about 6.5 tokens a second; a drink in 10 to 15 seconds

## Evaluation

### Testing Data, Factors & Metrics

10 drinks for each of the 38 spirit and style pairs and 64 spirit and ingredient pairs,
written by the repository's `host/cocktail.c` as the device writes them (4-bit weights,
8-bit arithmetic, temperature 0.5, top-k 40), checked by `training/score_drinks.py`.

### Results

| 1,020 drinks as the device writes them | Score | Real drinks |
|---|---|---|
| Layout right (ingredients, name, method) | 100% | |
| Main spirit is the one picked | 99% (style picks), 98% (Unusual picks) | |
| Unusual ingredient is in the list | 98% | |
| Style matches, by the converter's rules | 78% (weakest: fizzy) | |
| One standard serve of alcohol (20 to 120 ml) | 96% | |
| Lists an ingredient twice | 5% | 0% |
| Method names an ingredient the list lacks | 9% | 2.8% |
| A method step lists something twice | 2% | 0.2% |
| Named after a classic it is not | 7% | 0.6% |
| Exact copy of a training drink | 5 of 1,020 | |

## Technical Specifications

### Model Architecture and Objective

6 transformer layers, width 96, 4 attention heads, SwiGLU feed-forward, RoPE positions,
per-layer embeddings of width 128, output head tied to the token embedding. Context 256
tokens. Next-token cross-entropy with the penalties above.

### Compute Infrastructure

- **Training:** Apple M3 MacBook (PyTorch, MPS)
- **Inference:** ESP32-S3 (M5Stack CoreS3) with 8 MB PSRAM, or any computer

## Licence

CC BY-NC 4.0. Fine-tuned from Recipe Maker's model and trained on RecipeNLG
([Bień et al., 2020](https://aclanthology.org/2020.inlg-1.4/)), whose terms allow only
non-commercial research and educational use.
