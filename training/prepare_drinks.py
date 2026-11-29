#!/usr/bin/env python3
"""Turn the converted drinks into the token bins esp32-ai's train.py reads, with Recipe
Maker's tokeniser (the model is fine-tuned from Recipe Maker, so the token ids must match).

    $ESP32AI/.venv/bin/python prepare_drinks.py drinks.txt tokenizer.json $ESP32AI/data/cocktails

Shuffled, then 3% of drinks held out for validation. A drink that uses one of the Unusual
ingredients (convert_drinks.UNUSUAL) is added again with "With: <ingredient>" in place of
its Style line and that ingredient listed first, once for each it uses (up to two), twice
over, so the model learns both kinds of prompt. The copies are made after the split, so no validation drink is trained on. Writes train.bin, val.bin and
tokenizer.json into <out>/vocab-8192, and val_drinks.txt / train_drinks.txt beside them
(the scorer checks the model's drinks against the training ones for copies).
"""
import argparse
import random
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_drinks import UNUSUAL_RES, unusual_in  # noqa: E402

EOT = "<|endoftext|>"
MAX_TOKENS = 200
WITH_REPEAT = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("drinks")
    ap.add_argument("tokenizer")
    ap.add_argument("out_root")
    ap.add_argument("--val", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out_root).expanduser() / "vocab-8192"
    out.mkdir(parents=True, exist_ok=True)
    docs = [d.strip() for d in open(a.drinks, encoding="ascii").read().split(EOT) if d.strip()]
    random.Random(a.seed).shuffle(docs)
    n_val = max(1, int(len(docs) * a.val))
    val, train = docs[:n_val], docs[n_val:]

    def with_copies(ds):
        """A With: copy lists the ingredient asked for first, so the model learns to start
        with it. Each copy appears WITH_REPEAT times."""
        out = []
        for d in ds:
            for label in unusual_in(d)[:2]:
                rx = next(r for l, r in UNUSUAL_RES if l == label)
                head, rest = d.split("Ingredients:\n", 1)
                ings, tail = rest.split("\nTitle:", 1)
                lines = ings.strip("\n").split("\n")
                lines.sort(key=lambda l: not rx.search(l))   # stable: the rest keep their order
                head = re.sub(r"^Style: \w+$", f"With: {label}", head, count=1, flags=re.M)
                out += [head + "Ingredients:\n" + "\n".join(lines) + "\nTitle:" + tail] * WITH_REPEAT
        return out

    extra_train, extra_val = with_copies(train), with_copies(val)
    train = train + extra_train
    val = val + extra_val
    random.Random(a.seed + 1).shuffle(train)
    if Path(a.tokenizer).resolve() != (out / "tokenizer.json").resolve():
        shutil.copy(a.tokenizer, out / "tokenizer.json")
    tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    eot = tok.token_to_id(EOT)
    # The device writes at most 220 tokens after a prompt of about 10: longer drinks would
    # be cut off, so they are left out.
    long_ = sum(len(tok.encode(d).ids) > MAX_TOKENS for d in train + val)
    train = [d for d in train if len(tok.encode(d).ids) <= MAX_TOKENS]
    val = [d for d in val if len(tok.encode(d).ids) <= MAX_TOKENS]
    print(f"{long_} drinks over {MAX_TOKENS} tokens left out")

    def encode(ds):
        ids = []
        for enc in tok.encode_batch(ds):
            ids.extend(enc.ids)
            ids.append(eot)
        return np.array(ids, dtype=np.uint16)

    tr, va = encode(train), encode(val)
    tr.tofile(out / "train.bin")
    va.tofile(out / "val.bin")
    (out / "train_drinks.txt").write_text("".join(d + "\n" + EOT + "\n" for d in train))
    (out / "val_drinks.txt").write_text("".join(d + "\n" + EOT + "\n" for d in val))
    print(f"{len(extra_train):,} With: copies in training, {len(extra_val):,} in validation")
    print(f"{len(docs):,} drinks: {len(train):,} training ({len(tr):,} tokens), "
          f"{len(val):,} validation ({len(va):,} tokens), {len(tr) / len(train):.0f} tokens a drink")


if __name__ == "__main__":
    main()
