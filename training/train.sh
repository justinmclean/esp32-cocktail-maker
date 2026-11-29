#!/bin/bash
# Fine-tune Recipe Maker's model on the drinks and export it for the device
# (firmware/model/model.bin), then score it as the device runs it. About 8 minutes on an
# Apple M3 MacBook (GPU). Needs esp32-ai with esp32-ai.patch applied, the data from
# prepare_data.sh, and Recipe Maker's full-precision weights:
#
#   hf download jmclean/esp32-recipe-maker recipe-maker.safetensors --local-dir weights
#
# On top of next-token prediction (all in esp32-ai.patch):
#   ESP32AI_UL_LINES   penalise continuing an ingredient name into an earlier line's
#   ESP32AI_UL_SEQ     every 4 steps the model writes ingredient lists and titles itself;
#                      a line that repeats an earlier one is penalised...
#   ESP32AI_UL_NAMES   ...and so is a title naming a classic the drink is not (classics.json)
#   ESP32AI_UL_METHOD  penalise a method naming an ingredient the list lacks (method_words.txt)
#   ESP32AI_UL_LIST    penalise a method step listing the same thing twice
#   ESP32AI_QAT_STEPS  the last 600 steps train on the weights rounded to 4 bits, as the
#                      device has them, so the model keeps working after export
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$HERE/.."
ESP32AI=${ESP32AI:-$HOME/esp32-ai}
PY=$ESP32AI/.venv/bin/python
STEPS=${STEPS:-1200}
WEIGHTS=${RECIPE_WEIGHTS:-$ROOT/weights/recipe-maker.safetensors}
[ -f "$WEIGHTS" ] || { echo "Recipe Maker's weights not found at $WEIGHTS: see the comment at the top of $0"; exit 1; }
$PY "$HERE/weights.py" checkpoint "$WEIGHTS" "$ESP32AI/runs/recipe-maker-init.pt"
cd "$ESP32AI"
ESP32AI_DATA=data/cocktails ESP32AI_ALIGN_EOT=0 ESP32AI_INIT=runs/recipe-maker-init.pt \
    ESP32AI_UL_LINES=5 ESP32AI_UL_SEQ=4 ESP32AI_UL_SEQ_EVERY=4 ESP32AI_UL_NAMES=2 ESP32AI_CLASSICS="$HERE" \
    ESP32AI_UL_METHOD=3 ESP32AI_UL_LIST=1 ESP32AI_METHOD_WORDS="$HERE/method_words.txt" \
    ESP32AI_QAT_STEPS=600 PYTHONPATH=src \
    $PY research/tinystories/train.py --arm ple --vocab 8192 --d-model 96 --n-layers 6 \
    --ple-dim 128 --target-core 1100000 --batch-size 16 --seq-len 256 --steps "$STEPS" \
    --lr 3e-4 --warmup 100 --eval-every 200 --tag cocktails
PYTHONPATH=src $PY -m research.tinystories.export ple-cocktails-s0 \
    --tokenizer data/cocktails/vocab-8192/tokenizer.json
cp artifacts/tinystories/model.bin "$ROOT/firmware/model/model.bin"
echo "exported to firmware/model/model.bin"
# Score it as the device runs it: the computer version (4-bit weights, 8-bit arithmetic,
# temperature 0.5) writes 10 drinks for every pick, and score_drinks.py checks them.
cd "$ROOT"
cc -O3 -o cocktail host/cocktail.c -lm
./cocktail --score 10 -s 1 > data/scored.txt
cd "$ESP32AI"
PYTHONPATH=src $PY "$HERE/score_drinks.py" --from "$ROOT/data/scored.txt" data/cocktails/vocab-8192 \
    --save "$ROOT/data/scored-ok.txt"
