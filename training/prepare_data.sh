#!/bin/bash
# Build the training data from RecipeNLG. Download RecipeNLG_dataset.csv yourself first
# (2.2 GB; RecipeNLG is for non-commercial research and educational use only):
#   hf download SandhyaKilari/RecipeNLG_dataset RecipeNLG_dataset.csv --repo-type dataset --local-dir data
# and pass its path, or leave it at data/RecipeNLG_dataset.csv.
#
#   1. test_converter.py   every fix so far has a case here; stop if one regresses
#   2. extract.py          every row whose ingredients name alcohol (about 283,000)
#   3. convert_drinks.py   single drinks only, Australian measures and names, brands to what
#                          is in the bottle, spirit and style labels (data/drinks.txt)
#   4. audit_drinks.py     counts of anything the filters should have caught, for a look
#   5. prepare_drinks.py   tokenise into $ESP32AI/data/cocktails with Recipe Maker's
#                          tokeniser, adding the With: copies for the Unusual page
#   6. make_picks_h.py     the picker table, firmware/src/picks.h
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$HERE/.."
ESP32AI=${ESP32AI:-$HOME/esp32-ai}
PY=$ESP32AI/.venv/bin/python
CSV=${1:-$ROOT/data/RecipeNLG_dataset.csv}
OUT=$ESP32AI/data/cocktails
[ -f "$CSV" ] || { echo "RecipeNLG_dataset.csv not found: see the comment at the top of $0"; exit 1; }
mkdir -p "$ROOT/data"
cd "$ROOT"
python3 training/test_converter.py
python3 training/extract.py "$CSV" data/alcohol.jsonl
python3 training/convert_drinks.py data/alcohol.jsonl data/drinks.txt
python3 training/audit_drinks.py data/drinks.txt --examples 0 | head -24
rm -rf "$OUT"
$PY training/prepare_drinks.py data/drinks.txt firmware/model/tokenizer.json "$OUT"
$PY tools/make_picks_h.py firmware/model/tokenizer.json "$OUT/vocab-8192/train_drinks.txt"
