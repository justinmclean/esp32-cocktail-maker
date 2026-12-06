# ESP32 Cocktail Maker

A small model on an ESP32-S3 that writes new cocktails, in Australian bar measures, on the
M5Stack CoreS3. Pick a spirit and a style, or an unusual ingredient like Chartreuse,
Campari or Cynar, and a drink appears in 7 to 15 seconds, with nothing off the chip.

| Pick a spirit | Something unusual | A drink | Another |
|---|---|---|---|
| ![](docs/spirits.png) | ![](docs/unusual.png) | ![](docs/drink.png) | ![](docs/drink-2.png) |

The drinks are made up by a 1.5 MB model, trained from scratch on 7,600 drinks: they read like cocktails and usually balance, but
taste before you serve one, and see [How good is it?](#how-good-is-it) for what still
goes wrong.

## The model

The trained model is in this repo: **`firmware/model/model.bin`** (1.5 MB), with its
tokeniser `firmware/model/tokenizer.json`. Clone the repo and you have everything needed to run it:
on a computer, a CoreS3, or any ESP32-S3 with PSRAM (see [Run it](#run-it)).

The same files, with a model card and the full-precision weights for fine-tuning
(`cocktail-maker.safetensors`, 11 MB), are on Hugging Face:
[jmclean/esp32-cocktail-maker](https://huggingface.co/jmclean/esp32-cocktail-maker).
`training/weights.py` turns those weights into a checkpoint training can start from.

`model.bin` is the device format: 4-bit weights in the layout from
[slvDev/esp32-ai](https://github.com/slvDev/esp32-ai). The inference code in
`firmware/src` (`llm.h`, `llm_s3.h` and `llm_s3_dot.S`) is from
[justinmclean/esp32-ai](https://github.com/justinmclean/esp32-ai) at commit `074f6bd`,
which adds the ESP32-S3's vector instructions, a quantised attention cache and the second
core: 7.8 tokens a second became 11.1, and 26.9 in the build without a screen. Sending
only the rows of the screen that changed, instead of the whole view, took the screen
build to about 24.

## How it works

- **A drink is text:** the device feeds the model `Spirit: gin`, `Style: sour` and
  `Ingredients:`, and the model writes the list, then a name for the drink, then the
  method, one token at a time at about 24 tokens a second. The name comes after the
  ingredients, so it can follow what is in the glass; the screen moves it to the top.
- **Picks:** 10 spirits (gin, vodka, rum, tequila, bourbon, rye, Scotch, other whisky,
  brandy, or no spirit for drinks built on liqueurs, wine or vermouth) and 6 styles (sour,
  stirred, highball, fizzy, creamy, tiki). Pairs with fewer than 30 training drinks are
  greyed out: 38 of the 60 are on. **Unusual...** on the spirit page lists 22 ingredients
  with at least 30 drinks each (absinthe, Campari, elderflower, Chartreuse, sherry,
  maraschino, cherry liqueur, Benedictine, Aperol, cassis, Lillet, orgeat, Galliano, port,
  amaro, Cynar, Pimm's, sloe gin, Fernet, Drambuie, falernum, allspice dram); pick one,
  then a spirit it goes with.
- **The model** is trained from scratch on the drinks, with its own tokeniser (2,048
  tokens, byte-level BPE, learnt from the drinks: Chartreuse and Angostura are one token
  each). It has 2.9 million parameters: 1.6 million are per-layer embeddings and 0.2
  million the token embedding, read straight from flash, and the 1.1 million in the
  transformer core (6 layers, width 96) do the work, with 190 KB of them in internal RAM.
- **Trained on RecipeNLG's drinks** (RecipeNLG is 2.2 million recipes from US websites),
  converted to Australian style:
  - Measures are the ones Australian bars use: 5, 10, 15, 20, 30, 45, 60 and 90 ml, then
    30 ml steps for long pours (1 oz is 30 ml; 3/4 oz becomes 20 ml, 1/4 oz 10 ml).
  - Brands become what is in the bottle (Kahlua is coffee liqueur, Carpano Antica sweet
    vermouth, Cherry Heering cherry liqueur), except drinks with no plain name (Campari,
    Chartreuse, Benedictine, Lillet, Cynar, Pimm's).
  - Australian names and spelling: soda water, sugar syrup, caster sugar, lemonade for the
    lemon-lime soft drink and still lemonade for the US kind, flavoured.
- **Most of RecipeNLG's alcohol is dropped.** 282,785 rows name alcohol; 7,593 are kept:

  | Dropped because | Rows |
  |---|---|
  | Food, hot drinks, drinks set on fire or with a crude name (by title, method or an ingredient) | 217,532 |
  | From cookbooks.com (an old US community cookbook site) or kraftrecipes.com | 50,930 |
  | More than one drink (punch bowls, pitchers, "serves 6"), or no measured alcohol | 3,168 |
  | Mixes and concentrates, brands with no plain name, one-off words | 2,438 |
  | No style, broken measures, method problems, duplicates, a mislabelled classic | 1,124 |
  | **Kept** | **7,593** |

- **A drink that uses an Unusual ingredient is trained twice**, the second time as
  `With: Chartreuse` with that ingredient listed first, so the model learns both kinds of
  pick.
- **Penalties in training** push the model away from its common mistakes (all in
  `training/esp32-ai.patch`):
  - listing an ingredient twice ("1 dash orange bitters" then "2 dashes orange bitters"):
    on the training text, and on drinks the model writes itself every 4 steps;
  - naming a drink after a classic it is not (a "Negroni" with no Campari), checked
    against 99 classics and their defining ingredients in `training/classics.json`;
  - a method using an ingredient the list lacks, and a method step listing something
    twice.
- **Trained for 4 bits:** the device's weights are 4-bit, and some runs lost a lot when
  rounded. The last 600 training steps use the weights rounded as the device has them
  (quantisation-aware training), which keeps the scores on the device close to the
  full-precision model's.

### How good is it?

Checked as the device runs it: the computer version (`host/cocktail.c`, same 4-bit weights,
8-bit arithmetic and sampling) writes 10 drinks for each of the 38 spirit and style pairs
and the 65 spirit and Unusual pairs, and `training/score_drinks.py` checks them. Device
temperature 0.5.

| 1,029 drinks as the device writes them | Score | Real drinks |
|---|---|---|
| Layout right (ingredients, name, method) | 100% | |
| Main spirit is the one picked | 100% (style picks), 99% (Unusual picks) | |
| Unusual ingredient is in the list | 100% | |
| Style matches, by the converter's rules | 77% (weakest: fizzy) | |
| One standard serve of alcohol (20 to 120 ml) | 99% | |
| Lists an ingredient twice | 3% | 0% |
| Method names an ingredient the list lacks | 10% | 2.8% |
| A method step lists something twice | 1% | 0.2% |
| Named after a classic it is not | 4% | 0.6% |
| Exact copy of a training drink | 32 of 1,029 (3%) | |

What still goes wrong, as seen on the device:

- **Methods drift from the list.** About one drink in ten has a method that names something
  the list doesn't have, or a garnish the list doesn't mention.
- **Names.** About one drink in 25 is named after a classic it is not; more are names that
  sound like a real drink without being one.
- **Some drinks are copies.** About 3% are exactly a drink from the training data.
- **Styles are approximate.** The style labels come from rules (a sour has citrus and no
  long mixer; a highball has a long mixer), and the model's drinks match the style asked
  for about three times in four; fizzy is the weakest.
- **Measures are believable, not tested.** Most drinks hold one standard serve of alcohol
  (20 to 120 ml), but balance is the model's guess.

## Run it

### On a computer (no ESP32 needed)

`host/cocktail.c` loads the same model file and runs the same inference code as the device,
with the same 8-bit arithmetic and sampling. It only needs a C compiler. From the repo
root:

```bash
cc -O2 -o cocktail host/cocktail.c -lm
```

```bash
./cocktail gin sour
```

`./cocktail rye with Benedictine` uses an Unusual ingredient, `./cocktail none fizzy` has
no spirit, `-n 3` writes three, `-t 0.7` sets the temperature and `-s 7` the seed.
`./cocktail --list` shows which picks are on.

### On an M5Stack CoreS3 (screen and touch)

Needs [PlatformIO](https://platformio.org). From `firmware/`:

```bash
pio run -e m5stack-cores3 -t upload_model
```

```bash
pio run -e m5stack-cores3 -t upload
```

The model goes into flash at 0xA00000, in the `model` partition in `partitions.csv`.
Over serial (115200) you can also type a pick (`gin sour`,
`rye with Benedictine`, `no fizzy`), `again` or `new`; `tools/screenshot.py` saves the
screen.

### Recipe Maker and Cocktail Maker in one

The `recipe-and-cocktail` build is both apps in one, picked from a start screen. Both
models stay loaded (each with its own tokeniser; they use 4.3 MB of PSRAM together), so
switching is instant. Flash Recipe Maker's model from its repo first
(`pio run -e m5stack-cores3 -t upload_model` there), then from `firmware/` here:

```bash
pio run -e recipe-and-cocktail -t upload_model
```

```bash
pio run -e recipe-and-cocktail -t upload
```

A long press on any picker goes back to the start screen.

### On any ESP32-S3 board with PSRAM (no screen)

The `esp32s3-headless` build is for ESP32-S3 boards with 8 MB of flash and PSRAM, such as
an ESP32-S3-DevKitC-1 N8R8 (for quad PSRAM boards, set `memory_type` to `qio_qspi` in
`platformio.ini`).

```bash
pio run -e esp32s3-headless -t upload_model
```

```bash
pio run -e esp32s3-headless -t upload
```

Then type a pick over serial (`rum tiki`) and the drink comes back as it is written.

## Train it yourself

1. Clone [justinmclean/esp32-ai](https://github.com/justinmclean/esp32-ai), a fork of
   [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai) with the training options this
   needs (another data folder, the penalties above and quantisation-aware training), check
   out commit `4074dae`, the one this model was trained with, and set up its environment.
   The same changes are in `training/esp32-ai.patch`, for applying to slvDev's commit
   `52ebcbb` yourself.

   ```bash
   git clone https://github.com/justinmclean/esp32-ai.git ~/esp32-ai
   git -C ~/esp32-ai checkout 4074dae
   ```

2. Download `RecipeNLG_dataset.csv` (2.2 GB). The RecipeNLG project's own site is no longer
   reachable; this is the copy on Hugging Face it was trained from (the same file, byte for
   byte). RecipeNLG is for non-commercial research and educational use only, so it is not
   included here.

   ```bash
   hf download SandhyaKilari/RecipeNLG_dataset RecipeNLG_dataset.csv --repo-type dataset --local-dir data
   ```

   Point `ESP32AI` at your esp32-ai checkout (default `~/esp32-ai`), then build the
   training data (a few minutes):

   ```bash
   training/prepare_data.sh /path/to/RecipeNLG_dataset.csv
   ```

3. Train from scratch, export the model into `firmware/model` and score it as the device
   runs it (about 14 minutes on an M3 MacBook):

   ```bash
   training/train.sh
   ```

`prepare_data.sh` uses the tokeniser in `firmware/model/`, so the token ids match the
firmware; `TOKENIZER=new training/prepare_data.sh ...` learns a fresh one from the drinks.
Runs vary: two runs with the same settings can differ by several points (one of ours
listed an ingredient twice in 15% of drinks, another in 2%), so score each run with
`train.sh` before flashing it.

The conversion is `training/convert_drinks.py`, with a test case for every fix in
`training/test_converter.py` (run first by `prepare_data.sh`).
`training/audit_drinks.py` counts anything that still looks wrong, for review.

## Licences and credits

- **Code:** MIT (`LICENSE`). `firmware/src/llm.h`, `llm_s3.h` and `llm_s3_dot.S` are from
  [justinmclean/esp32-ai](https://github.com/justinmclean/esp32-ai), a fork of
  [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai), MIT (`LICENSE-esp32-ai`), with
  vector kernels from [msb-msb/esp32-ai](https://github.com/msb-msb/esp32-ai) (MIT).
  `training/australian.py` is from
  [Recipe Maker](https://github.com/justinmclean/esp32-recipe-maker).
- **Model:** CC BY-NC 4.0 (`MODEL_LICENSE`). It is trained on RecipeNLG
  ([Bień et al., 2020](https://aclanthology.org/2020.inlg-1.4/)), whose terms allow only
  non-commercial research and educational use, so the model is for non-commercial use.
