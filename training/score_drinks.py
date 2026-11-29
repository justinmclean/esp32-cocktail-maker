#!/usr/bin/env python3
"""Check a trained cocktail model follows the Spirit: and Style: picks.

For each pick, write N drinks (top-k 40, as on the device) and count:
  layout  - has Title: and Method: after the ingredients, and ends within the token limit
  spirit  - the drink's main spirit, by volume, is the one picked ("other": no spirit)
  style   - the converter's own style rules put the drink in the style picked
  one     - the measured alcohol is one drink (20 to 120 ml)
  copies  - the ingredient list is exactly one from the training drinks
  repeats - (at the end) drinks that list the same ingredient twice, amounts aside
  strays  - (at the end) drinks whose method names an ingredient the list lacks, from
            method_words.txt (the same words as the method penalty in training)
  list repeats - (at the end) a method step that lists the same thing twice
  borrowed - (at the end) a title naming a classic the drink is not (classics.json)
Then, for each spirit with an Unusual ingredient it offers (picks.h), N drinks and:
  with    - the ingredient asked for is in the ingredient list

With --from, the drinks come from a file written by the computer version instead
(./cocktail --score N > drinks.txt): the device's 8-bit arithmetic, much faster, and the
same checks.

Run with the esp32-ai environment, from the esp32-ai checkout:
    cd $ESP32AI && PYTHONPATH=src .venv/bin/python <repo>/training/score_drinks.py \
        runs/ple-cocktails-s0.pt data/cocktails/vocab-2048 -n 20 --show 2
"""
import argparse
import re
import resource
import sys
from collections import Counter
from pathlib import Path

import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classics import borrowed, parts  # noqa: E402
from convert_drinks import ALC, EOT, NOT_ALC, UNUSUAL_RES, classify  # noqa: E402
from model import Config, TinyLM  # noqa: E402

SPIRITS = ["gin", "vodka", "rum", "tequila", "bourbon", "rye", "scotch", "whisky", "brandy", "other"]
PICKS_H = Path(__file__).resolve().parent.parent / "firmware" / "src" / "picks.h"


def enabled():
    """(spirit, style) and (spirit, ingredient) pairs the device offers, from picks.h."""
    h = PICKS_H.read_text()
    rows = lambda name: [[int(x) for x in re.findall(r"\d", r.split("//")[0])]
                         for r in re.search(name + r"\[N_SPIRITS\]\[\w+\] = \{(.*?)\n\};", h, re.S)[1].strip().splitlines()]
    return rows("PICK_ENABLED"), rows("WITH_ENABLED")
STYLES = ["sour", "stirred", "highball", "fizzy", "creamy", "tiki"]


def rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**30 if sys.platform == "darwin" else r / 2**20


@torch.no_grad()
def generate(model, idx, max_new, max_gb, eot, temperature, top_k=40):
    done = torch.zeros(idx.shape[0], dtype=torch.bool, device=idx.device)
    for _ in range(max_new):
        logits, _ = model(idx[:, -model.cfg.seq_len:])
        logits = logits[:, -1, :] / temperature
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(torch.softmax(logits, -1), 1)
        idx = torch.cat([idx, nxt], dim=1)
        done |= nxt[:, 0] == eot
        if done.all():
            break
        if rss_gb() > max_gb:
            raise SystemExit(f"stopped: memory use passed {max_gb} GB")
    return idx


def items_of(text):
    """'- 60 ml gin' lines -> (text, ml or None, name)."""
    out = []
    for line in text.split("Ingredients:")[1].split("\nTitle:")[0].strip().splitlines():
        line = line[2:].strip() if line.startswith("- ") else line.strip()
        m = re.match(r"^(\d+(?:\.\d+)?) ml (.*)$", line)
        if m:
            out.append((line, float(m[1]), m[2]))
        else:
            m = re.match(r"^[\d\s/]+(?:dash(?:es)?|tsp|tbsp|splash(?:es)?|drops?)\s+(.*)$", line)
            out.append((line, None, m[1] if m else line))
    return out


def repeats(text):
    """True if two ingredient lines name the same thing: "30 ml lemon juice", "15 ml lemon juice"."""
    names = [re.sub(r"^(?:[\d./ ]+)?(?:ml|tsp|tbsp|dash(?:es)?|splash(?:es)?|drops?)?\s*(?:of\s+)?", "", n).strip().lower()
             for n in (x for _, _, x in items_of(text))]
    return len(set(names)) < len(names)


METHOD_WORDS = {w for line in open(Path(__file__).resolve().parent / "method_words.txt")
                if not line.startswith("#") for w in line.split()}


def strays(text):
    """Ingredient words the method names that the ingredient list never mentions."""
    ings = text.split("Ingredients:")[1].split("\nTitle:")[0].lower()
    method = text.split("Method:")[1].lower() if "Method:" in text else ""
    out = set()
    for w in re.findall(r"[a-z]+", method):
        stem = w[:-1] if w.endswith("s") and w[:-1] in METHOD_WORDS else w
        if stem in METHOD_WORDS and stem not in ings:
            out.add(stem)
    return out


def list_repeat(text):
    method = text.split("Method:")[1].lower() if "Method:" in text else ""
    for sent in re.split(r"[.\n!?;:]", method):
        items = [re.sub(r"^(the|a|an|some|remaining|more)\s+", "", i.strip())
                 for i in re.split(r",|\band\b|\bor\b|&", sent)]
        items = [i for i in items if 1 <= len(i.split()) <= 3]
        if len(items) != len(set(items)):
            return True
    return False


def key(text):
    return re.sub(r"[^a-z]", "", text.split("Ingredients:")[1].split("\nTitle:")[0].lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", help="a training checkpoint (not needed with --from)")
    ap.add_argument("--from", dest="src", help="score drinks from ./cocktail --score instead of the checkpoint")
    ap.add_argument("data", help="data/cocktails/vocab-2048 (tokenizer.json, train_drinks.txt)")
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new", type=int, default=220)
    ap.add_argument("--max-gb", type=float, default=3)
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", help="write every drink the model wrote to this file")
    ap.add_argument("--device", default="cpu", help="cpu or mps (one GPU job at a time)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    data = Path(a.data)
    tok = Tokenizer.from_file(str(data / "tokenizer.json"))
    eot = tok.token_to_id(EOT)
    train = {key(d) for d in (data / "train_drinks.txt").read_text().split(EOT) if "Ingredients:" in d}
    if a.src:
        written = {}
        # Each drink in the file ends with <|endoftext|>, or <|cut|> if it hit the token limit.
        pieces = re.split(r"\n(<\|endoftext\|>|<\|cut\|>)\n", Path(a.src).read_text())
        for text, end in zip(pieces[0::2], pieces[1::2]):
            text = text.strip("\n")
            prompt = text.split("\nIngredients:")[0] + "\nIngredients:"
            written.setdefault(prompt, []).append(text if end == EOT else None)

        def write(prompt):
            return written.get(prompt, [])
    else:
        ck = torch.load(a.run, map_location="cpu", weights_only=False)
        model = TinyLM(Config(**ck["cfg"])).eval()
        model.load_state_dict(ck["state"])
        model.to(a.device)

        def write(prompt):
            ids = torch.tensor([tok.encode(prompt).ids] * a.n, device=a.device)
            out = generate(model, ids, a.max_new, a.max_gb, eot, a.temperature)
            texts = []
            for row in out.tolist():
                gen = row[ids.shape[1]:]
                texts.append(prompt + tok.decode(gen[:gen.index(eot)]) if eot in gen else None)
            return texts

    style_on, with_on = enabled()
    total = Counter()
    saved = open(a.save, "w") if a.save else None
    print(f"{'spirit':>7} {'style':>9} {'layout':>7} {'spirit':>7} {'style':>7} {'one':>5} {'copies':>7}")
    for si, sp in enumerate(SPIRITS):
        for ti, st in enumerate(STYLES):
            if not style_on[si][ti]:
                continue
            prompt = f"Spirit: {sp}\nStyle: {st}\nIngredients:"
            c = Counter()
            shown = 0
            for text in write(prompt):
                c["n"] += 1
                if text is None:
                    continue
                if "\nTitle:" not in text or "Method:" not in text:
                    continue
                c["layout"] += 1
                if saved:
                    saved.write(text + "\n" + EOT + "\n")
                items = items_of(text)
                got_sp, got_st = classify(items, text.split("Title:")[1].split("\n")[0])
                c["spirit"] += got_sp == sp
                c["style"] += got_st == st
                alc = sum(ml for _, ml, n in items if ml and ALC.search(n) and not NOT_ALC.search(n))
                c["one"] += 20 <= alc <= 120
                c["copies"] += key(text) in train
                if shown < a.show:
                    print("\n" + text + f"\n[spirit {got_sp}, style {got_st}, alcohol {alc:g} ml]\n")
                    shown += 1
            total += c
            pct = lambda k: f"{100 * c[k] / max(1, c['n']):.0f}%"
            print(f"{sp:>7} {st:>9} {pct('layout'):>7} {pct('spirit'):>7} {pct('style'):>7} "
                  f"{pct('one'):>5} {c['copies']:>7}", flush=True)
    pct = lambda k: f"{100 * total[k] / total['n']:.0f}%"
    print(f"{'all':>17} {pct('layout'):>7} {pct('spirit'):>7} {pct('style'):>7} {pct('one'):>5} "
          f"{total['copies']:>7}")

    print(f"\n{'spirit':>7} {'with':>15} {'layout':>7} {'with':>6} {'spirit':>7} {'copies':>7}")
    wt = Counter()
    for si, sp in enumerate(SPIRITS):
        for ui, (label, rx) in enumerate(UNUSUAL_RES):
            if not with_on[si][ui]:
                continue
            prompt = f"Spirit: {sp}\nWith: {label}\nIngredients:"
            c = Counter()
            for text in write(prompt):
                c["n"] += 1
                if text is None:
                    continue
                if "\nTitle:" not in text or "Method:" not in text:
                    continue
                c["layout"] += 1
                if saved:
                    saved.write(text + "\n" + EOT + "\n")
                ings = text.split("Ingredients:")[1].split("\nTitle:")[0]
                c["with"] += bool(rx.search(ings))
                got_sp, _ = classify(items_of(text), text.split("Title:")[1].split("\n")[0])
                c["spirit"] += got_sp == sp
                c["copies"] += key(text) in train
            wt += c
            pct = lambda k: f"{100 * c[k] / max(1, c['n']):.0f}%"
            print(f"{sp:>7} {label:>15} {pct('layout'):>7} {pct('with'):>6} {pct('spirit'):>7} {c['copies']:>7}", flush=True)
    pct = lambda k: f"{100 * wt[k] / wt['n']:.0f}%"
    print(f"{'all':>23} {pct('layout'):>7} {pct('with'):>6} {pct('spirit'):>7} {wt['copies']:>7}")
    if saved:
        saved.close()
        docs = [d for d in Path(a.save).read_text().split(EOT) if "Ingredients:" in d]
        r = sum(repeats(d) for d in docs)
        print(f"\nrepeats: {r} of {len(docs)} drinks ({100 * r / len(docs):.0f}%) list an ingredient twice")
        st = sum(bool(strays(d)) for d in docs)
        lr = sum(list_repeat(d) for d in docs)
        print(f"strays: {st} of {len(docs)} drinks ({100 * st / len(docs):.0f}%) have a method naming an ingredient the list lacks")
        print(f"list repeats: {lr} of {len(docs)} drinks ({100 * lr / len(docs):.0f}%) list something twice in a method step")
        bn = sum(bool(borrowed(*parts(d))) for d in docs)
        print(f"borrowed names: {bn} of {len(docs)} drinks ({100 * bn / len(docs):.0f}%) are titled a classic they are not")


if __name__ == "__main__":
    main()
