"""Parse a RecipeNLG drink ingredient line into (quantity, kind, rest).

kind is "vol" (quantity in ml), "part" (a ratio), "count" (2 limes), "none" or "broken".
"""
import re

FR = {"1/2": .5, "1/3": 1 / 3, "2/3": 2 / 3, "1/4": .25, "3/4": .75, "1/8": .125, "3/8": .375,
      "1/6": 1 / 6, "½": .5, "¼": .25, "¾": .75, "⅓": 1 / 3, "⅔": 2 / 3, "⅛": .125}
# The source lost the slash in some fractions: "1 14 ounces" is 1 1/4, "34 ounce" is 3/4.
LOST = {"12": .5, "14": .25, "34": .75, "13": 1 / 3, "23": 2 / 3, "18": .125}
UNIT = [  # (pattern, ml per unit); 1 oz is 30 ml, the Australian bar measure
    (r"fl(?:uid)?\.? ?(?:oz|ounces?)\.?|oz\.?|ounces?|ozs\.?", 30),
    (r"jiggers?", 45), (r"shots?", 30), (r"ponys?|ponies", 30), (r"parts?", None),
    (r"cl", 10), (r"ml|milliliters?|millilitres?", 1), (r"dl", 100),
    (r"tbsps?\.?|tablespoons?|tbs\.?|T\.?", 15), (r"tsps?\.?|teaspoons?|t\.", 5),
    (r"c\.|cups?", 250), (r"pints?|pts?\.?", 500), (r"quarts?|qts?\.?", 1000),
    (r"gal(?:lons?)?\.?", 4000), (r"liters?|litres?|l", 1000), (r"fifths?", 750),
    (r"dash(?:es)?", 1), (r"splash(?:es)?", 10), (r"drops?", 0.1),
]
NUM = r"(\.\d+|\d+\s+\d/\d|\d+/\d+|\d+(?:\.\d+)?\s*[½¼¾⅓⅔⅛]|[½¼¾⅓⅔⅛]|\d+(?:\.\d+)?)"
RX = re.compile(r"^\s*" + NUM + r"(?:\s+(\d\d))?\s*(?:(?:-|to)\s*" + NUM + r")?\s*(" +
                "|".join(u for u, _ in UNIT) + r")(?=[\s.,)]|$)\s*(.*)$", re.I)
COUNT = re.compile(r"^\s*" + NUM + r"\s+(.*)$")


def num(s):
    s = s.strip()
    m = re.match(r"^(\d+)\s+(\d/\d)$", s)
    if m:
        return int(m[1]) + FR.get(m[2], 0)
    m = re.match(r"^(\d+(?:\.\d+)?)\s*([½¼¾⅓⅔⅛])$", s)
    if m:
        return float(m[1]) + FR[m[2]]
    if s in FR:
        return FR[s]
    if "/" in s:
        a, b = s.split("/")
        return int(a) / int(b) if int(b) else None
    return float(s)


def parse(line):
    line = re.sub(r"\s+", " ", line.replace(" ", " ")).strip()
    m = RX.match(line)
    if m:
        n, lost, unit, rest = m[1], m[2], m[4], m[5]
        q = num(n)
        if q is None:
            return None, "broken", line
        if lost:
            if lost not in LOST or q != int(q):
                return None, "broken", line
            q += LOST[lost]
        elif n in ("34", "14", "13", "23", "18") and re.match(r"oz|ounce|fl", unit, re.I):
            q = LOST[n]    # "34 ounce pineapple juice" is never 34 oz in one drink
        elif n in ("12", "14", "34", "13", "23", "18") and re.match(r"t|c\\.|cup", unit, re.I):
            q = LOST[n]    # "12 teaspoon sugar", "14 cup cream": no drink has 12 teaspoons
        for pat, ml in UNIT:
            if re.fullmatch(pat, unit, re.I):
                return (q, "part", rest) if ml is None else (q * ml, "vol", rest)
    m = COUNT.match(line)
    if m:
        try:
            return num(m[1]), "count", m[2]
        except (ValueError, ZeroDivisionError):
            pass
    return None, "none", line


if __name__ == "__main__":
    for t in ["1 14 ounces tequila", "34 ounce pineapple juice", "3 cl Smirnoff Green Apple Twist",
              "1/2 c. Campari", "2 dashes Angostura bitters", "1 1/2 oz. gin", "1 part apple juice",
              "Sprite", "2 12-ounce cans club soda", "1½ ounces rum", "1 lime, cut", "1-2 oz vodka"]:
        print(t, "->", parse(t))
