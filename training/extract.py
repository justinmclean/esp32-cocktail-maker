#!/usr/bin/env python3
"""Pull every RecipeNLG row whose ingredients name alcohol into a JSONL file, for
convert_drinks.py. Standard library only.

    python3 extract.py RecipeNLG_dataset.csv alcohol.jsonl
"""
import csv, json, re, sys
csv.field_size_limit(10**9)
ALC = re.compile(r"\b(vodka|gin|rum|tequila|mezcal|whiske?y|bourbon|scotch|rye|brandy|cognac|"
                 r"vermouth|liqueur|triple sec|cointreau|curacao|campari|aperol|schnapps|amaretto|"
                 r"kahlua|baileys|grand marnier|bitters|prosecco|champagne|sparkling wine|wine|"
                 r"sherry|port|beer|ale|cider|sake|absinthe|chartreuse|benedictine|frangelico|"
                 r"midori|galliano|sambuca|ouzo|pisco|cachaca|bacardi|smirnoff|jack daniel|"
                 r"jagermeister|drambuie|chambord|malibu|southern comfort|creme de \w+|everclear|alcohol)\b", re.I)
out = open(sys.argv[2], "w")
n = 0
for row in csv.DictReader(open(sys.argv[1], encoding="utf-8")):
    if ALC.search(row["ingredients"]):
        out.write(json.dumps({k: row[k] for k in ("title", "ingredients", "directions", "link", "NER")}) + "\n")
        n += 1
print(n)
