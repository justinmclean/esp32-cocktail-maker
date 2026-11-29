"""Borrowed names: a drink titled exactly a classic ("Negroni") that lacks the classic's
ingredients. The list is classics.json; see its "_about".

    borrowed("Negroni", "- 30 ml Campari\n- 30 ml gin\n- 15 ml lime juice")  -> "negroni"
"""
import json
import re
from pathlib import Path

_DATA = json.loads((Path(__file__).resolve().parent / "classics.json").read_text())
CLASSICS = {name: [[re.compile(p) for p in group] for group in groups]
            for name, groups in _DATA["classics"].items()}
ALIASES = _DATA["aliases"]


def classic_name(title):
    """The classic a title names exactly, or None. "Tequila Negroni" names none."""
    t = title.lower().strip()
    t = re.sub(r"[’`]", "'", t)
    t = ALIASES.get(t, t)
    t = re.sub(r"^(?:the|a|classic|my|perfect|original|traditional|real)\s+", "", t)
    t = re.sub(r"\s+(?:cocktail|drink|recipe)s?$", "", t)
    t = ALIASES.get(t, t)
    t = re.sub(r"[^a-z0-9 ]", " ", t.replace("'", ""))
    t = re.sub(r"\s+", " ", t).strip()
    t = ALIASES.get(t, t)
    return t if t in CLASSICS else None


def borrowed(title, ingredients):
    """The classic named by title if the ingredients are not that drink, else None."""
    name = classic_name(title)
    if not name:
        return None
    ings = ingredients.lower()
    for group in CLASSICS[name]:
        if not any(rx.search(ings) for rx in group):
            return name
    return None


def parts(text):
    """(title, ingredient lines) of a drink in the training layout."""
    m = re.search(r"^Title: (.*)$", text, re.M)
    ings = text.split("Ingredients:")[1].split("\nTitle:")[0] if "Ingredients:" in text else ""
    return (m[1] if m else ""), ings
