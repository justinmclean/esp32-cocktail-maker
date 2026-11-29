#!/usr/bin/env python3
"""Regression cases for convert_drinks.py: every problem found and fixed so far.

prepare_data.sh runs this first and stops if any case fails, so a later change cannot
quietly undo an earlier fix. Add a case whenever a new problem is fixed.

    python3 training/test_converter.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_drinks as c  # noqa: E402

# (source ingredient line, the line it must become)
LINES = [
    ("1 1/2 oz. gin", "45 ml gin"),                                  # ounces to ml, 1 oz = 30 ml
    ("3/4 ounce lime juice", "20 ml lime juice"),                    # Australian measures: 22.5 -> 20
    ("1/4 oz sugar syrup", "10 ml sugar syrup"),                     # 7.5 -> 10 (small ties go up)
    ("1 1/4 oz vodka", "30 ml vodka"),                               # ties from 20 ml go down
    ("2 1/2 oz rum", "60 ml rum"),
    ("1 14 ounces tequila", "30 ml tequila"),                        # lost slash: 1 1/4
    ("34 ounce pineapple juice", "20 ml pineapple juice"),           # lost slash: 3/4
    ("12 teaspoon sugar", "1/2 tsp sugar"),                          # lost slash in a spoon
    (".5 ounce triple sec", "15 ml triple sec"),                     # decimal with no leading 0
    ("1 -ounce grenadine", "30 ml grenadine"),
    ("2 ounces, fluid Gin", "60 ml gin"),                            # one site's layout
    ("1/2 (1.5 fluid ounce) jigger vodka", "20 ml vodka"),           # half of a 1.5 oz jigger
    ("3 cl Smirnoff Green Apple Twist", "30 ml green apple vodka"),  # cl, and a brand
    ("1 1/2 ounces Bacardi rum", "45 ml white rum"),
    ("3/4 ounce Kahlua", "20 ml coffee liqueur"),
    ("1/2 ounce Cherry Heering", "15 ml cherry liqueur"),            # a brand with a plain name
    ("1 ounce carpano antica formula vermouth", "30 ml sweet vermouth"),
    ("2 ounces laird's bonded apple brandy", "60 ml apple brandy"),  # US "bonded", Laird's
    ("1 dash agostura bitters", "1 dash Angostura bitters"),         # typo table
    ("2 dashes Peychaud's bitters", "2 dashes Peychaud's bitters"),  # not "Peychaud's's"
    ("2 dashes peychauds bitters", "2 dashes Peychaud's bitters"),
    ("1/2 ounce maraschino liqueu", "15 ml maraschino liqueur"),
    ("2 ounces gin or vodka", "60 ml gin"),                          # either-or: the first
    ("4 ounces lemonade", "120 ml still lemonade"),                  # US lemonade is still
    ("4 ounces Sprite", "120 ml lemonade"),                          # Australian lemonade
    ("1 ounce simple syrup", "30 ml sugar syrup"),
    ("4 ounces club soda", "120 ml soda water"),
]

# Ingredient lines that must not become an ingredient (an alternative or a note).
SKIPPED = ["or 2 dashes Angostura bitters", "ice to fill cup", "alcohol content 0.60 fl. oz."]


def row(title, ingredients, directions, link="www.food.com/recipe/x", ner=None):
    return {"title": title, "ingredients": json.dumps(ingredients), "directions": json.dumps(directions),
            "link": link, "NER": json.dumps(ner if ner is not None else ["gin", "lemon juice", "sugar syrup"])}


GOOD = row("Gin Sour", ["2 ounces gin", "3/4 ounce lemon juice", "3/4 ounce simple syrup"],
           ["Shake with ice and strain into a chilled glass. Enjoy!"])

# (description, source row) for drinks the converter must drop.
DROPPED = [
    ("food: rum balls", row("Rum Balls", ["2 ounces rum", "1 cup vanilla wafer crumbs"], ["Roll into balls."],
                            ner=["rum", "vanilla wafer crumbs"])),
    ("cookbooks.com", row("Black Russian", ["1 1/2 oz Southern Comfort", "1/2 oz vodka"], ["Stir."],
                          link="www.cookbooks.com/Recipe-Details.aspx?id=1", ner=["vodka"])),
    ("fire", row("Flaming Shot", ["1 oz rum", "1 oz vodka"], ["Pour into a shot glass and light it on fire."],
                 ner=["rum", "vodka"])),
    ("crude title", row("Slippery Nipple", ["1 oz sambuca", "1/2 oz Irish cream"], ["Layer in a shot glass."],
                        ner=["sambuca", "irish cream"])),
    ("two drinks", row("Gin Sours", ["4 ounces gin", "1 1/2 ounces lemon juice"], ["Divide between two glasses."])),
    ("hot drink", row("Hot Toddy", ["2 ounces whisky", "1 cup hot water"], ["Heat the water."],
                      ner=["whisky", "water"])),
    ("borrowed classic name", row("Mai Tai", ["1 oz dark rum", "1 oz amaretto", "3 oz orange juice"], ["Shake."],
                                  ner=["dark rum", "amaretto", "orange juice"])),
    ("same ingredient twice", row("Bitter Gin", ["2 oz gin", "1 dash orange bitters", "2 dashes orange bitters"],
                                  ["Stir."], ner=["gin", "orange bitters"])),
]


def main():
    fails = 0
    for src, want in LINES:
        got = c.ingredient(src)
        got = got[0] if got else None
        if got != want:
            print(f"FAIL line: {src!r} -> {got!r}, want {want!r}")
            fails += 1
    for src in SKIPPED:
        got = c.ingredient(src)
        if got != ("", None, ""):
            print(f"FAIL skip: {src!r} -> {got!r}, want it skipped")
            fails += 1

    why = Counter()
    out = c.convert(GOOD, why)
    if out is None:
        print(f"FAIL: the plain gin sour was dropped: {dict(why)}")
        fails += 1
    else:
        text, spirit, style = out
        lines = text.split("\n")
        checks = {
            "spirit gin": spirit == "gin", "style sour": style == "sour",
            "title after the ingredients": lines.index("Title: Gin Sour") > lines.index("Ingredients:"),
            "Australian measures": "- 20 ml lemon juice" in lines,
            "no 'Enjoy!' in the method": "Enjoy" not in text,
        }
        for name, ok in checks.items():
            if not ok:
                print(f"FAIL gin sour: {name}\n{text}")
                fails += 1
    for desc, r in DROPPED:
        if c.convert(r, Counter()) is not None:
            print(f"FAIL: kept a drink that must be dropped ({desc})")
            fails += 1

    # A brand stripped by the word check must keep the amount ("45 ml casamigos blanco tequila").
    kept = [("Spirit: tequila\nStyle: sour\nIngredients:\n- 45 ml zzbrandx blanco tequila\n- 20 ml lime juice\n"
             "Title: T\nMethod:\n1. Shake.", "tequila", "sour")] + \
           [("Spirit: tequila\nStyle: sour\nIngredients:\n- 45 ml blanco tequila\nTitle: T\nMethod:\n1. Shake.",
             "tequila", "sour")] * 2
    after = c.allowlist(kept, Counter())
    if not after or "- 45 ml blanco tequila\n" not in after[0][0]:
        print(f"FAIL brand strip: {after[0][0] if after else 'dropped'!r}")
        fails += 1

    total = len(LINES) + len(SKIPPED) + 5 + len(DROPPED) + 1
    print(f"{total - fails} of {total} cases pass")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
