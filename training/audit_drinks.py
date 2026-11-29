#!/usr/bin/env python3
"""Look for problems left in the converted drinks: US words, brands, batch drinks, junk in
methods and titles, labels that look wrong. Prints a count and examples for each check.

    python3 audit_drinks.py drinks.txt [--examples 5]
"""
import argparse
import re
from collections import Counter

EOT = "<|endoftext|>"

CHECKS = {
    # name: (part, pattern)
    "amount with no number": ("ingredients", r"(?m)^- (?:ml|tsp|tbsp|dash|dashes)\b"),
    "US measures left": ("all", r"\b(cups?|ounces?|oz|quarts?|pints?|gallons?|jiggers?|fifths?|lbs?)\b"),
    "US words": ("all", r"\b(club soda|seltzer|simple syrup|superfine|powdered sugar|confectioners|"
                        r"heavy cream|half[- ]and[- ]half|light rum|sweet and sour|sour mix|liquor|"
                        r"flavor|color|favorite|cilantro|jell-?o|sherbet|candy|kool|7up|7-up|sprite|"
                        r"coke|pepsi|crushed ice cubes|maraschino cherry juice)\b"),
    "brand left": ("ingredients", r"\b(smirnoff|absolut|bacardi|captain morgan|malibu|kahlua|baileys|"
                                  r"cointreau|grand marnier|jose cuervo|patron|jack daniel|jim beam|"
                                  r"maker'?s mark|crown royal|jameson|hennessy|tanqueray|bombay|"
                                  r"grey goose|ketel|tito|stoli|skyy|svedka|pinnacle|three olives|"
                                  r"dekuyper|hiram walker|bols|monin|torani|rose'?s|ocean spray|"
                                  r"schweppes|canada dry|fever-tree|red bull|hpnotiq|alize|tuaca|"
                                  r"x-rated|99 bananas|rumchata|fireball|godiva|mozart|chambord|"
                                  r"frangelico|midori|disaronno|st-germain|tia maria|charbay|"
                                  r"hendrick|beefeater|plymouth|cruzan|mount gay|appleton|zaya|"
                                  r"don julio|sauza|herradura|cabo wabo|1800)\b"),
    "batch or serves many": ("all", r"\b(serves [2-9]|makes [2-9]|pitcher|punch bowl|jug|carafe|"
                                    r"for a crowd|party|(?:two|four|six|eight|2|4|6|8) (?:glasses|drinks|servings|cocktails)|"
                                    r"divide (?:between|among)|each glass)\b"),
    "hot drink": ("all", r"\b(hot water|hot coffee|hot tea|boiling|warm(?:ed)?|heat(?:ed)?|mug|"
                         r"heatproof|toddy|steaming)\b"),
    "food left": ("all", r"\b(cheese|cracker|crumbs|bake|oven|serve with (?:fruit|vegetables)|dip|"
                         r"spoon over|drizzle over|pour over (?:ice cream|cake|fruit))\b"),
    "method junk": ("method", r"(https?://|www\.|\.com\b|click|subscribe|copyright|courtesy|"
                              r"photo|recipe by|adapted|note:|tip:|variation|\bstar\b|rating|"
                              r"enjoy!|cheers!|yum)"),
    "method mentions other recipe": ("method", r"\b(see (?:recipe|below|above|note)|recipe (?:follows|below)|"
                                               r"page \d+)\b"),
    "ingredient refers elsewhere": ("ingredients", r"\b(see (?:recipe|below|note|directions)|recipe follows|"
                                                   r"homemade|recipe)\b"),
    "title junk": ("title", r"(\(|\)|\brecipe\b|\bmy\b|\bbest\b|\beasy\b|\bquick\b|\bmom'?s\b|"
                            r"\bgrandma|\bcopycat\b|\bi\b|\bii\b|\biii\b|\d{2,}|!|\"|#|:)"),
    "crude title": ("title", r"\b(fart|ass|sex|orgasm|screw|bitch|slut|hooker|pussy|dick|cock|"
                             r"blow ?job|nipple|balls|spreader|wet|panty|panties|booty|motherf|"
                             r"bastard|shag|hump|kinky|naughty|virgin|tit|tits|boob)\w*\b"),
    "brand-like liqueur kept": ("ingredients", r"\b(southern comfort|jagermeister|galliano|drambuie|"
                                               r"pimm'?s|lillet|aperol|campari|chartreuse|benedictine)\b"),
    "fruit brandy as spirit": ("special", None),
    "unmeasured main spirit": ("special", None),
    "spirit not in ingredients": ("special", None),
    "very long method": ("special", None),
}
SPIRIT_WORDS = {"gin": r"\bgin\b", "vodka": r"vodka", "rum": r"\brum\b|cacha", "tequila": r"tequila|mezcal",
                "bourbon": r"bourbon", "rye": r"\brye\b", "scotch": r"scotch|single malt|islay",
                "whisky": r"whisk", "brandy": r"brandy|cognac|pisco|calvados|applejack|armagnac"}


def parts(d):
    title = re.search(r"^Title: (.*)$", d, re.M)[1]
    ings = d.split("Ingredients:")[1].split("\nTitle:")[0]
    method = d.split("Method:")[1]
    return title, ings, method


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("drinks")
    ap.add_argument("--examples", type=int, default=4)
    a = ap.parse_args()
    docs = [d.strip() for d in open(a.drinks).read().split(EOT) if "Ingredients:" in d]
    hits = {k: [] for k in CHECKS}
    for d in docs:
        title, ings, method = parts(d)
        spirit = re.search(r"^Spirit: (\w+)$", d, re.M)[1]
        where = {"all": title + "\n" + ings + method, "ingredients": ings, "method": method, "title": title}
        for name, (part, pat) in CHECKS.items():
            if pat is None:
                continue
            m = re.search(pat, where[part], re.I)
            if m:
                hits[name].append((title, m[0]))
        if spirit == "brandy" and re.search(r"(apricot|cherry|blackberry|peach|apple|ginger|coffee) brandy", ings, re.I) \
                and not re.search(r"cognac|pisco|calvados|applejack|armagnac|^- [\d. ]+ml brandy", ings, re.I | re.M):
            hits["fruit brandy as spirit"].append((title, re.search(r"\w+ brandy", ings, re.I)[0]))
        if spirit in SPIRIT_WORDS:
            lines = [l for l in ings.splitlines() if re.search(SPIRIT_WORDS[spirit], l, re.I)]
            if not lines:
                hits["spirit not in ingredients"].append((title, spirit))
            elif not any(re.match(r"- \d", l) for l in lines):
                hits["unmeasured main spirit"].append((title, lines[0]))
        if len(method) > 450:
            hits["very long method"].append((title, f"{len(method)} chars"))
    print(f"{len(docs):,} drinks\n")
    for name, h in hits.items():
        words = Counter(w.lower() for _, w in h).most_common(6)
        print(f"{name:30} {len(h):5}  ({100 * len(h) / len(docs):.1f}%)  " + ", ".join(f"{w} {n}" for w, n in words))
        for t, w in h[:a.examples]:
            print(f"      {t}  [{w}]")
    # Rare words in ingredient names: brands and typos hide here.
    c = Counter()
    for d in docs:
        for line in parts(d)[1].splitlines():
            c.update(re.findall(r"[a-z][a-z'-]{3,}", line.lower()))
    rare = [w for w, n in c.items() if n == 1]
    print(f"\nwords used once in ingredient lists: {len(rare)}; a sample:")
    print("   " + ", ".join(sorted(rare)[::max(1, len(rare) // 80)]))


if __name__ == "__main__":
    main()
