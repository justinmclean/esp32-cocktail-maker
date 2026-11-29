#!/usr/bin/env python3
"""Turn RecipeNLG drinks (from extract.py) into Cocktail Maker training text.

Each kept drink becomes:

    Spirit: gin
    Style: sour
    Ingredients:
    - 60 ml gin
    - 20 ml lemon juice
    - 20 ml sugar syrup
    Title: Gin Sour
    Method:
    1. Shake with ice and strain into a chilled glass.
    <|endoftext|>

    python3 extract.py RecipeNLG_dataset.csv alcohol.jsonl
    python3 convert_drinks.py alcohol.jsonl drinks.txt [--show 10]

Kept: one or two drinks with measured alcohol, no food (bakes, jellies, slushes, fruit
salads), no homemade liqueurs, no hot drinks, no ready-made mixes. Measures become ml
(1 oz = 30 ml), brands become what is in the bottle, and US names become Australian.
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure import parse  # noqa: E402

from australian import australian  # noqa: E402
from classics import borrowed  # noqa: E402

EOT = "<|endoftext|>"

# Typos and run-together words in the source, found by the word review (a word that is not
# English and is in only one or two drinks). Checked by hand: an automatic nearest-word fix
# got a third wrong ("Lea & Perrins" -> "berries"). Applied before the brand names.
TYPOS = {
    "agostura": "Angostura", "agnostura": "Angostura", "angorstura": "Angostura", "krangostura": "Angostura",
    "paychauds": "Peychaud's", "pechaud": "Peychaud's", "peychauds": "Peychaud's", "peychaud": "Peychaud's",
    "liqeuer": "liqueur", "liqueor": "liqueur", "liqueu": "liqueur", "liquer": "liqueur", "liqueuor": "liqueur",
    "likor": "liqueur", "liquore": "liqueur", "ammaretto": "amaretto", "kahluha": "Kahlua", "kuhlua": "Kahlua",
    "contreau": "Cointreau", "mailbu": "Malibu", "sambuco": "sambuca", "goldshlager": "goldschlager",
    "dubbonet": "Dubonnet", "cacoa": "cacao", "cocao": "cacao", "marachino": "maraschino",
    "marashino": "maraschino", "marashchino": "maraschino", "marchino": "maraschino", "oregeat": "orgeat",
    "grapefuit": "grapefruit", "graprefruit": "grapefruit", "pinapple": "pineapple", "pomagranate": "pomegranate",
    "pomegranite": "pomegranate", "rasberries": "raspberries", "rasberry": "raspberry", "stawberry": "strawberry",
    "strawbery": "strawberry", "cucmber": "cucumber", "agava": "agave", "alapeno": "jalapeno",
    "demarara": "demerara", "grenedine": "grenadine", "jamacian": "Jamaican", "myer": "Meyer",
    "rosemery": "rosemary", "rosemsry": "rosemary", "sprg": "sprig", "sweetner": "sweetener",
    "teaspoom": "teaspoon", "teapoon": "teaspoon", "froen": "frozen", "flovored": "flavoured",
    "decoraton": "decoration", "blaco": "blanco", "apertivo": "aperitivo", "tequilla": "tequila",
    "reposada": "reposado", "juce": "juice", "sqeeze": "squeeze", "oumce": "ounce", "schapps": "schnapps",
    "saphire": "sapphire", "barcardi": "Bacardi", "sherbert": "sherbet", "belverdere": "Belvedere",
    "incluing": "including", "pimms": "Pimm's",
    # run together in the source
    "choppedplus": "chopped plus", "cucumberpeeled": "cucumber peeled", "mangopeeled": "mango peeled",
    "gingerale": "ginger ale", "soymilk": "soy milk", "wildberries": "wild berries", "mintgreen": "mint green",
    "goldflakes": "gold flakes", "bushinfused": "bush infused", "fruitinfused": "fruit infused",
    "teainfused": "tea infused",
}
# (?!') so "Peychaud's" is not read as the typo "peychaud" and made "Peychaud's's".
TYPO_RX = re.compile(r"\b(" + "|".join(sorted(map(re.escape, TYPOS), key=len, reverse=True)) + r")\b(?!')", re.I)


def fix_typos(t):
    return TYPO_RX.sub(lambda m: TYPOS[m[0].lower()], t)

# Brand -> what is in the bottle. Earlier entries win. Names that are the drink itself and
# have no generic (Campari, Aperol, Chartreuse, Benedictine, Lillet, Pimm's, Drambuie,
# Galliano, Jagermeister, Fernet, Angostura) are kept: a Negroni needs Campari.
BRANDS = [
    # US lemonade is still (lemon juice, sugar, water); Australian lemonade is the lemon-lime
    # soft drink, which Sprite and 7 Up become below. This must come before them.
    (r"(?<!still )(?<!cloudy )(pink )?lemonade", r"still \1lemonade"),
    (r"bacardi (?:gold|oro|dark)", "golden rum"), (r"bacardi(?: (?:light|silver|superior|white))?(?: rum)?", "white rum"),
    (r"captain morgan'?s?(?: original)?(?: spiced)?(?: rum)?", "spiced rum"),
    (r"malibu(?: coconut)?(?: rum)?", "coconut rum"), (r"myers'?s?(?: dark)?(?: rum)?", "dark rum"),
    (r"(?:goslings?|gosling's)(?: black seal)?(?: rum)?", "dark rum"), (r"mount gay(?: rum)?", "golden rum"),
    (r"bundaberg(?: rum)?", "dark rum"), (r"sailor jerry(?: rum)?", "spiced rum"),
    (r"absolut citron", "lemon vodka"), (r"absolut mandrin", "mandarin vodka"),
    (r"absolut kurant", "blackcurrant vodka"), (r"absolut peppar", "pepper vodka"),
    (r"(?:smirnoff|absolut|grey goose|ketel one|stolichnaya|stoli|tito'?s|skyy|finlandia|belvedere|"
     r"ciroc|svedka|three olives|pinnacle|van gogh)(?: vodka)?", "vodka"),
    (r"(?:tanqueray(?: no\.? ten)?|beefeater|bombay sapphire|bombay|hendrick'?s|gordon'?s|"
     r"plymouth|seagram'?s gin)(?: (?:london )?dry)?(?: gin)?", "gin"),
    (r"jack daniel'?s?(?: tennessee)?(?: whiske?y)?", "Tennessee whiskey"),
    (r"(?:jim beam|maker'?s mark|wild turkey|woodford reserve|knob creek|bulleit|evan williams|"
     r"buffalo trace|four roses)(?: bourbon)?(?: whiske?y)?", "bourbon"),
    (r"(?:crown royal|canadian club|seagram'?s 7(?: crown)?|seagrams 7|seven crown|black velvet)"
     r"(?: canadian)?(?: whiske?y)?", "Canadian whisky"),
    (r"(?:jameson|bushmills|tullamore dew)(?: irish)?(?: whiske?y)?", "Irish whiskey"),
    (r"(?:johnnie walker|dewar'?s|chivas regal|j ?& ?b|cutty sark|famous grouse|glenlivet|"
     r"glenfiddich|laphroaig)(?: (?:red|black) label)?(?: scotch)?(?: whisky)?", "Scotch whisky"),
    (r"(?:jose cuervo|cuervo|patron|sauza|don julio|herradura|1800)(?: (?:gold|silver|blanco|"
     r"reposado|especial))?(?: tequila)?", "tequila"),
    (r"(?:hennessy|courvoisier|remy martin|martell)(?: cognac)?", "cognac"),
    (r"(?:e ?& ?j|christian brothers)(?: brandy)?", "brandy"),
    (r"kahlua|kahl[uú]a|tia maria", "coffee liqueur"), (r"bailey'?s(?: original)?(?: irish cream)?(?: liqueur)?", "Irish cream"),
    (r"cointreau|grand marnier|triple sec", "triple sec"), (r"(?:blue )?curacao", lambda m: m[0].lower()),
    (r"frangelico", "hazelnut liqueur"), (r"midori", "melon liqueur"), (r"chambord", "raspberry liqueur"),
    (r"st[.-]? ?germain(?: elderflower)?(?: liqueur)?", "elderflower liqueur"),
    (r"disaronno(?: originale)?|amaretto di saronno", "amaretto"),
    (r"goldschlager", "cinnamon schnapps"), (r"(?:de ?kuyper|dekuyper|hiram walker)\s*", ""),
    (r"godiva(?: chocolate)?(?: liqueur)?", "chocolate liqueur"), (r"tuaca(?: liqueur)?", "vanilla liqueur"),
    (r"(?:bailey'?s|bayleys|carolans?)(?: irish cream)?(?: liqueur)?", "Irish cream"),
    (r"disaronna", "amaretto"), (r"99 bananas", "banana schnapps"), (r"fireball(?: whisky)?", "cinnamon whisky liqueur"),
    (r"(?:monin|torani|da vinci|bols|cruzan|appleton(?: estate)?|zaya|sailor jerry|kraken|"
     r"pinnacle|three olives|svedka|skyy|ciroc|stoli|ketel one|absolut|smirnoff|x-rated|"
     r"hpnotiq|fee brothers|regans'?|bittermens)\s+", ""),
    # US "bottled-in-bond" (one distillery and season, 4 years, 50%): a US label only.
    (r"(?:bottled[- ]in[- ]bond|bonded)\s+", ""), (r"lairds?'?s?\s+(?:\d+(?: 1/2|\.5)?[- ]year[- ]old\s+)?", ""),
    (r"(?:cherry\s+)?heering(?:\s+cherry)?(?:\s+liqueur)?", "cherry liqueur"),
    # From the word review: brands to what is in the bottle.
    (r"(?:averna|nonino|montenegro|nardini|ramazzotti|meletti|braulio(?: alpino)?|ciociaro|zucca|abano)"
     r"(?: amaro)?(?: liqueur)?", "amaro"),
    (r"peachtree(?: schnapps)?", "peach schnapps"), (r"(?:st[.-]? ?germaine?|saint[- ]germain)(?: elderflower)?(?: liqueur)?",
     "elderflower liqueur"), (r"vodka razberi|razberi(?: vodka)?", "raspberry vodka"),
    (r"buttershots", "butterscotch schnapps"), (r"(?:vya|hayman'?s|monin)\s+", ""),
    (r"luxardo\s+(?=maraschino)", ""), (r"luxardo(?: cherry)?(?: liqueur)?", "maraschino liqueur"),
    (r"carpano(?: antica)?(?: formula)?(?: sweet)?(?: vermouth)?|antica formula(?: vermouth)?|"
     r"martini (?:&|&amp;|and) rossi(?: rosso)?(?: sweet)?(?: vermouth)?|cinzano(?: rosso)?(?: \d+)?(?: vermouth)?|"
     r"punt e mes", lambda m: "Punt e Mes" if "punt" in m[0].lower() else "sweet vermouth"),
    (r"(?:noilly prat|dolin)(?: (?:dry|extra dry))?(?: vermouth)?", "dry vermouth"),
    (r"dolin blanc(?: vermouth)?", "bianco vermouth"),
    (r"cocchi americano(?: bianco)?|lillet(?= blanc)", lambda m: "aperitif wine" if "cocchi" in m[0].lower() else m[0]),
    (r"cocchi(?: barolo)? chinato", "chinato"), (r"cocchi", ""),
    (r"licor 43(?: liqueur)?", "vanilla liqueur"), (r"navan(?: vanilla)?(?: liqueur)?", "vanilla liqueur"),
    (r"domaine de canton(?: ginger)?(?: liqueur)?", "ginger liqueur"), (r"pama(?: pomegranate)?(?: liqueur)?", "pomegranate liqueur"),
    (r"passoa(?: passion ?fruit)?(?: liqueur)?", "passionfruit liqueur"), (r"solerno(?: blood orange)?(?: liqueur)?", "blood orange liqueur"),
    (r"(?:combier|citronge|gran gala)(?: triple orange)?(?: liqueur)?(?: d'orange)?", "orange liqueur"),
    (r"pierre ferrand(?: dry)? curacao", "dry curacao"), (r"pierre ferrand(?: ambre)?(?: cognac)?", "cognac"),
    (r"ancho reyes(?: liqueur)?", "chilli liqueur"), (r"select aperitivo|gran classico", "bitter aperitif"),
    (r"amarula(?: cream)?(?: liqueur)?", "cream liqueur"), (r"voyant chai cream(?: liqueur)?", "chai cream liqueur"),
    (r"kringle cream", "cream liqueur"), (r"marie brizard\s+", ""), (r"tempus fugit\s+", ""),
    (r"(?:old )?overholt(?: rye)?|rittenhouse(?: rye)?|templeton(?: rye)?|whistlepig(?: rye)?|sazerac rye|"
     r"hudson manhattan rye", "rye"),
    (r"balcones[a-z ]*corn whisky", "corn whisky"),
    (r"leblon(?: cachaca)?", "cachaca"), (r"(?:espolon|roca|partida|corazon|sombra)\s+", ""),
    (r"barsol(?: pisco)?", "pisco"), (r"(?:matusalem|castillo|flor de ca[nñ]a|barbancourt(?: 3-star)?|pusser'?s)\s+", ""),
    (r"metaxa(?: brandy)?", "brandy"), (r"(?:lustau|tio pepe)\s+", ""), (r"pedro ximenez", "PX"),
    (r"(?:veuve clicquot|chandon|yellowglen(?: pink)?|mark west)\s*", ""), (r"manischewitz", "sweet red wine"),
    (r"(?:gekkeikan|momokawa)(?: silver)?\s+", ""), (r"coco lopez(?: coconut cream)?", "coconut cream"),
    (r"(?:fee bros\.?|fee brothers|regan'?s|hella)\s+", ""),
    (r"(?:zubrowka|bison grass)(?: bison grass)?(?: vodka)?", "bison grass vodka"), (r"blavod(?: black)?(?: vodka)?", "black vodka"),
    (r"(?:pravda|new amsterdam|square one(?: organic)?)\s+", ""),
    (r"(?:splenda|truvia|sweet'?n'? ?low)(?: caster)?(?: sugar)?(?: substitute)?", "sweetener"),
    (r"san pellegrino|pellegrino", "sparkling mineral water"), (r"fresca(?: soda)?", "grapefruit soda"),
    (r"orangina|aranciata|fanta orange(?: soda)?|fanta", "orange soda"), (r"sunkist\s+", ""),
    (r"guinness(?: stout)?", "stout"), (r"xocolatl mole bitters", "mole bitters"),
    (r"liqu?e?u?o?r\b(?<=liquer)|liqueuor", "liqueur"), (r"tequilla|reposada", lambda m: "tequila" if "tequilla" in m[0].lower() else "reposado"),
    (r"angorstura", "Angostura"), (r"\bjuce\b", "juice"), (r"sqeeze", "squeeze"), (r"teapoon", "teaspoon"),
    (r"oumce", "ounce"), (r"schapps", "schnapps"), (r"rasberry", "raspberry"), (r"saphire", "sapphire"),
    (r"barcardi", "white rum"), (r"sherbert", "sherbet"), (r"\bslc\b", "slice"), (r"\bdsh\b", "dash"),
    (r"\blt\b", "light"), (r",? eg\b.*$", ""),
    (r"red bull", "energy drink"), (r"(?:charbay|fever[- ]tree|q tonic|cabo wabo)\s*", ""),
    (r"mozart(?: chocolate)?(?: liqueur)?", "chocolate liqueur"), (r"rose'?s lime(?: juice)?", "lime cordial"),
    (r"vermuth", "vermouth"), (r"selzer", "soda water"), (r"reposato", "reposado"),
    (r"superfine", "caster"),
    (r"southern comfort", "Southern Comfort"), (r"rumple ?minze", "peppermint schnapps"),
    (r"(?:martini|martini & rossi|cinzano|noilly prat|dolin)(?= (?:dry|sweet|rosso|bianco|extra dry))", ""),
    (r"(?:coca[- ]cola|coke|pepsi)", "cola"), (r"(?:sprite|7[- ]?up|seven[- ]up|sierra mist)", "lemonade"),
    (r"(?:canada dry|schweppes)\s*", ""), (r"(?:rose'?s|roses) (?:sweetened )?lime juice", "lime cordial"),
    (r"(?:ocean spray)\s*", ""), (r"(?:simply|tropicana|minute maid)\s*", ""),
]
BRAND_RES = [(re.compile(r"\b" + p + r"\b", re.I), r) for p, r in BRANDS]
# Bar names, after the food names in Recipe Maker's australian().
BAR = [
    (r"simple syrup|sugar syrup|gomme syrup|bar syrup", "sugar syrup"),
    (r"club soda|soda water|seltzer(?: water)?|sparkling water|carbonated water|mineral water", "soda water"),
    (r"lemon[- ]lime (?:soda|beverage|carbonated beverage)", "lemonade"),
    (r"superfine sugar|bar sugar", "caster sugar"), (r"maraschino cherr(y|ies)", r"maraschino cherr\1"),
    (r"heavy whipping cream|heavy cream|whipping cream", "cream"), (r"light cream", "cream"),
    (r"whiskey", "whisky"), (r"liquor", "liqueur"), (r"light rum|silver rum", "white rum"),
    (r"flavored", "flavoured"), (r"flavor", "flavour"), (r"meyer'?s rum", "dark rum"),
    (r"frangelica", "hazelnut liqueur"), (r"vodka ([a-z ]+?) twist", r"\1 vodka"), (r"gran marnier", "triple sec"), (r"\b(Irish|Tennessee) whisky", r"\1 whiskey"),
    (r"(?:fresh(?:ly)?(?:[- ]squeezed)?[- ]|fresh-squeezed )(lemon|lime|orange|grapefruit|blood orange|pineapple) juice", r"\1 juice"),
    (r"juice of (?:1|one) lime|1 lime, juiced|juice of 1/2 lime", "lime juice"),
]
BAR_RES = [(re.compile(r"\b" + p + r"\b", re.I), r) for p, r in BAR]

ALC = re.compile(r"\b(vodka|gin|rum|tequila|mezcal|whiske?y|bourbon|scotch|rye|brandy|cognac|vermouth|"
                 r"liqueur|triple sec|curacao|campari|aperol|schnapps|amaretto|irish cream|prosecco|"
                 r"champagne|sparkling wine|cava|wine|sherry|port|sake|absinthe|chartreuse|benedictine|"
                 r"galliano|sambuca|ouzo|pisco|cachaca|cachaça|jagermeister|drambuie|southern comfort|"
                 r"creme de|lillet|cynar|fernet|amaro|pimm'?s|kirsch|calvados|applejack|armagnac|"
                 r"limoncello|pernod|beer|lager|stout|cider|everclear)\b", re.I)
NOT_ALC = re.compile(r"non-?alcoholic|juice|vinegar|extract|flavou?ring|ginger beer|root beer|"
                     r"cream soda|cider vinegar|apple cider\b(?! \()|syrup", re.I)
SPIRITS = [  # base spirit buttons, matched on the ingredient name; the first match wins
    ("gin", r"\bgin\b|sloe gin"), ("vodka", r"vodka"),
    ("rum", r"\brum\b|cacha[cç]a"), ("tequila", r"tequila|mezcal"),
    # Bourbon, rye and Scotch have buttons of their own; "whisky" is the rest (Irish,
    # Canadian, Tennessee, Japanese, or unnamed).
    ("bourbon", r"bourbon"), ("rye", r"\brye\b"), ("scotch", r"scotch|single malt|islay"),
    ("whisky", r"whisk(?:e)?y"),
    # Apricot, cherry, blackberry, peach and coffee "brandy" are sweet liqueurs, not brandy.
    ("brandy", r"(?<!apricot )(?<!cherry )(?<!blackberry )(?<!peach )(?<!coffee )(?<!ginger )brandy|"
               r"cognac|pisco|calvados|applejack|armagnac"),
]
# The Unusual page: ingredients that make a drink different, each with at least 30 training
# drinks. A drink that uses one is also trained as "Spirit: <spirit>\nWith: <label>", so the
# model can be asked for it (prepare_drinks.py adds those copies).
UNUSUAL = [
    ("Absinthe", r"absinthe|pernod|pastis|\banise|ouzo|sambuca"), ("Campari", r"campari"),
    ("Elderflower", r"elderflower"), ("Chartreuse", r"chartreuse"), ("Sherry", r"sherry"),
    ("Maraschino", r"maraschino liqueur"), ("Cherry liqueur", r"(?<!maraschino )cherry liqueur|cherry brandy"),
    ("Benedictine", r"benedictine"), ("Aperol", r"aperol"), ("Cassis", r"cassis"),
    ("Lillet", r"lillet"), ("Orgeat", r"orgeat"), ("Galliano", r"galliano"), ("Port", r"\bport\b"),
    ("Amaro", r"\bamaro"), ("Cynar", r"cynar"), ("Pimm's", r"pimm"), ("Sloe gin", r"sloe gin"),
    ("Fernet", r"fernet"), ("Drambuie", r"drambuie"), ("Falernum", r"falernum"),
    ("Allspice dram", r"allspice dram|pimento dram"),
]
UNUSUAL_RES = [(label, re.compile(p, re.I)) for label, p in UNUSUAL]


def unusual_in(text):
    """Labels of the Unusual ingredients a drink's ingredient list uses."""
    ings = text.split("Ingredients:")[1].split("\nTitle:")[0]
    return [label for label, rx in UNUSUAL_RES if rx.search(ings)]


CREAMY = re.compile(r"\b(cream|milk|ice cream|eggnog|irish cream|coconut cream|cream of coconut|"
                    r"half and half|yoghurt)\b", re.I)
TROPICAL = re.compile(r"\b(pineapple|orgeat|falernum|passionfruit|passion fruit|coconut|guava|mango|"
                      r"pomegranate molasses)\b", re.I)
SPARKLING = re.compile(r"\b(champagne|prosecco|sparkling wine|cava|sparkling ros[eé])\b", re.I)
MIXER = re.compile(r"\b(soda water|tonic|lemonade|ginger ale|ginger beer|cola|beer|lager|cider|"
                   r"bitter lemon|cream soda|soda)\b", re.I)
CITRUS = re.compile(r"\b(?:lemon|lime) cordial\b|\b(lemon|lime|grapefruit|yuzu)\b.*\bjuice\b|\bjuice of\b|\b(lemon|lime)s?\b(?!.*(?:twist|peel|zest|wheel|wedge|slice|rind|soda|vodka|lemonade|cordial))", re.I)
JUICE = re.compile(r"juice|nectar", re.I)
VERMOUTHY = re.compile(r"vermouth|bitters|liqueur|campari|aperol|chartreuse|benedictine|sherry|"
                       r"amaro|lillet|absinthe|drambuie|cynar|fernet|syrup|sugar|triple sec", re.I)

DROP_TITLE = re.compile(r"\b(cake|cupcakes?|pie|cookies?|brownies?|fudge|jell[oy]|shots? jell|"
                        r"popsicles?|ice pops?|sorbet|granita|slush(?:y|ie)?|salad|truffles?|"
                        r"sauce|glaze|mousse|tiramisu|pudding|trifle|cheesecake|icing|frosting|"
                        r"punch|pitcher|for a crowd|party bowl|bowl|mulled|hot toddy|toddy|"
                        r"wassail|hot buttered|hot chocolate|cocoa|coffee|tea|cider|infused|"
                        r"homemade .*liqueur|liqueur$|limoncello$|bitters$|syrup$|"
                        r"non-?alcoholic|virgin|mocktail|nog|marinade|dressing|vinaigrette|brine|rub|soup|stew|chicken|beef|pork|shrimp|prawns?|fish|salmon|dip|spread|cheese|fondue|toast|steak|kabobs?|kebabs?|sundae|salsa|bites|squares|bars|candy|(?:rum|bourbon|whisky|whiskey|brandy|liqueur|kahlua|amaretto|chocolate|cheese|cherry) balls?|(?:anniversary|holiday|christmas) (?:\w+ )?balls?)\b", re.I)
DROP_DIRECTIONS = re.compile(r"\b(bake|oven|saute|skillet|simmer|boil|heat (?:until|over|in)|"
                             r"microwave|saucepan|freeze|freezer|refrigerate (?:for|overnight|until)|"
                             r"gelatin|jell|steep|let stand for (?:\d+ )?(?:days|weeks)|weeks|"
                             r"months|age |cheesecloth|mason jar|bottle it|punch bowl|pitcher|"
                             r"crock|warm|hot\b|kettle|mugs?\b|serves (?:[3-9]|\d\d)|"
                             r"makes (?:[2-9]|\d\d)|serves 2|servings|guests|(?:two|2|four|4|six|6) (?:\w+ )?(?:glasses|drinks|cocktails|shots)|"
                             r"in each|into each|between the glasses|"
                             # Fire: flaming shots are a burn risk, and the model should never suggest one.
                             r"fire|ignite\w*|alight|flam(?:e|es|ed|ing|b[eé]e?)|burn\w*|lighter|match(?:es)?\b|"
                             r"divide (?:between|among)|each glass|hot water|hot coffee|hot tea|heatproof|"
                             r"boiling|heat(?:ed)?\b|steaming)\b", re.I)
DROP_ING = re.compile(r"\b(mix|concentrate|kool-aid|crystal light|jell-?o|gelatin|sherbet|"
                      r"pudding|cake|whipped topping|cool whip|powdered drink|tang|hawaiian punch|"
                      r"fruit punch|root beer|sweet and sour|kool aid|koolaid|sweet & sour|frozen lemonade|frozen limeade|limeade|"
                      r"grams?|kg|lbs?|pounds?|\d+ g\b|everclear|grain alcohol|vinegar|soy sauce|garlic|oil|mustard|mayonnaise|onions?|butter|flour|dr\.? pepper|mountain dew|vanilla extract|almond extract|extract|cheese|crumbs|wafers?|crackers?|pecans?|walnuts?|almonds|chopped nuts|peanuts?|raisins|dates|cereal|marshmallows?|corn syrup|glucose syrup|vegetables|hpnotiq|hypnotiq|lichido|faretti|lemoncocco|alize|numi)\b", re.I)
SERVES = re.compile(r"^(?:makes|serves|yield|for) \d.*$|^(?:enjoy|cheers)!?$", re.I)


# Australian bar measures: a 30 ml nip is the standard spirit pour, and cocktail recipes
# are written in 5, 10, 15, 20, 30, 45 and 60 ml. Every amount up to 90 ml is snapped to
# one of these (a tie between two pours goes to the smaller), longer pours
# to the nearest 30 ml, and amounts under 5 ml become a dash or 1/2 tsp.
BAR_ML = [5, 10, 15, 20, 30, 45, 60, 90]


def standard_ml(ml):
    """-> the standard measure as text: 22.5 -> '20 ml', 7.5 -> '10 ml', 140 -> '150 ml'."""
    if ml < 1.5:
        return "1 dash"
    if ml < 3.75:
        return "1/2 tsp"
    if ml <= 105:
        # A tie goes to the smaller pour from 20 ml up (1 1/4 oz -> 30 ml, never more alcohol),
        # and to the larger below it (1/4 oz -> 10 ml, as Australian recipes write it).
        best = min(BAR_ML, key=lambda b: (abs(b - ml), b if ml >= 20 else -b))
        return f"{best:g} ml"
    return f"{int(round(ml / 30 - 1e-9) * 30)} ml"


def fmt_ml(ml, unit_word):
    """60 -> '60 ml'. Dashes, drops and spoons keep the source's words."""
    if unit_word and re.match(r"dash|splash|drop", unit_word, re.I):
        return None
    if ml < 10 and unit_word and re.match(r"t(?:sp|easpoon|\.)", unit_word, re.I):
        return None
    if ml >= 1000:
        return None
    return standard_ml(ml)


OZ_IN_TEXT = re.compile(r"(\d+(?:\s+\d/\d)?|\d/\d|\d+\.\d+)\s*(?:-\s*)?(?:fl(?:uid)?\.? ?)?(?:ounces?|oz\.?)(?=[\s,.)-]|$)", re.I)


def text_units(t):
    """Ounces and cups in method text: '2 ounces' -> '60 ml', '12-ounce glass' -> '350 ml glass'."""
    def oz(m):
        from measure import num
        q = num(m[1]) * 30
        if q >= 150:   # a glass size: "12-ounce glass" -> "350 ml glass"
            return f"{int(round(q / 50) * 50)} ml"
        return standard_ml(q)
    t = OZ_IN_TEXT.sub(oz, t)
    t = re.sub(r"(\d+) ml-glass", r"\1 ml glass", t)
    t = re.sub(r"\b(\d+(?:\.\d+)?)\s*cl\b", lambda m: f"{int(float(m[1]) * 10)} ml", t)
    return t


def name_fix(t):
    t = fix_typos(t)
    for rx, r in BRAND_RES:
        t = rx.sub(r, t)
    t = australian(t)
    for rx, r in BAR_RES:   # keep a capital: "Canadian Whiskey Sour" -> "Canadian Whisky Sour"
        t = rx.sub(lambda m, r=r: (lambda x: x[0].upper() + x[1:] if m[0][:1].isupper() and x else x)(m.expand(r)), t)
    t = re.sub(r"\(R\)|®|™|\bTM\b|(?<=[a-z])TM\b", "", t)
    t = re.sub(r"\s+", " ", t).strip(" ,;")
    return t


PROPER = ["Campari", "Aperol", "Chartreuse", "Benedictine", "Lillet", "Pimm's", "Drambuie", "Galliano",
          "Jagermeister", "Fernet-Branca", "Fernet", "Angostura", "Peychaud's", "Cynar", "Pernod", "Irish",
          "Scotch", "Tennessee", "Canadian", "Champagne", "Southern Comfort", "Cointreau", "Aperol",
          "Earl Grey", "Meyer", "Seville", "Islay", "London", "Old Tom", "Jamaican", "Cuban", "Mexican",
          "Bloody Mary", "Tabasco", "Worcestershire"]
PROPER_RES = [(re.compile(r"\b" + re.escape(w.lower()) + r"\b"), w) for w in PROPER]


def cased(t):
    t = t.lower()
    for rx, w in PROPER_RES:
        t = rx.sub(w, t)
    return re.sub(r"\b(prosecco|cava|amaretto|sambuca|limoncello|champagne)\b", lambda m: m[1].lower(), t, flags=re.I) \
        if False else t


SMALL = {"a", "an", "and", "the", "of", "in", "on", "or", "with", "for", "to", "de", "la", "le", "el"}


def title_fix(title):
    """name_fix for a title, keeping its capitals: "Crown Royal Sour" -> "Canadian Whisky Sour"."""
    t = name_fix(title)
    words = title.split()
    if sum(w[:1].isupper() for w in words) * 2 >= len(words):   # a title-case title
        t = " ".join(w if w.lower() in SMALL and i else w[:1].upper() + w[1:]
                     for i, w in enumerate(t.split()))
    return t


def ingredient(line):
    """-> (text, ml or None, name) or None to drop the drink."""
    line = re.sub(r"^\s*[-*\u2022]+\s*", "", line)   # "-1 tsp sugar": a bullet left in the source
    if re.match(r"\s*or\b", line, re.I):         # "or 2 dashes Angostura": an alternative
        return "", None, ""
    line = re.sub(r"^\s*(?:optional:?|scant|generous|about|approx\.?|heaping)\s+", "", line, flags=re.I)
    if re.match(r"\s*alcohol content|.*\bice\b.*\bto fill\b", line, re.I):
        return "", None, ""
    from measure import NUM, num
    m = re.match(r"^\s*" + NUM + r"\s*\(\s*" + NUM + r"[\s-]*(?:fl(?:uid)?\.? )?(?:ounces?|oz)\.?\s*\)\s*"
                 r"(?:jiggers?|shots?|measures?|glass(?:es)?)?\s*(.*)$", line, re.I)
    if m:   # "1/2 (1 ounce) jigger rum": half of a 1 oz jigger
        line = f"{num(m[1]) * num(m[2])} oz {m[3]}"
    line = re.sub(r"(\d)\s*-\s*(ounces?|oz)\b", r"\1 \2", line, flags=re.I)
    q, kind, rest = parse(line)
    if kind == "broken" or (kind == "vol" and not q):
        return None
    rest = re.sub(r"^(?:jiggers?|shots?|measures?)\s+(?:of\s+)?", "", rest, flags=re.I)
    # "2 ounces, fluid Gin" (one site's layout) and "1 None lemon wedge" (an empty unit).
    rest = re.sub(r"^,?\s*(?:fluid|none)\b,?\s*", "", rest, flags=re.I)
    rest = re.sub(r",?\s+or\s+(?:\d.*|any.*|other.*|an? .*|your .*|more.*)$", "", rest, flags=re.I)
    rest = re.sub(r"\s+or\s+(?:\w+ )?(?:gin|vodka|rum|tequila|whisky|whiskey|bourbon|brandy|rye|scotch|cognac)\b.*$",
                  "", rest, flags=re.I)
    rest = cased(name_fix(re.sub(r"\(.*?\)", "", rest)))
    rest = re.sub(r"^[*\s]*(?:(?:of|a|an)\s+)?", "", rest)
    rest = re.sub(r"\b((?:[a-z']+ ){0,3}[a-z']+) \1\b", r"\1", rest)
    rest = re.sub(r"\b(triple sec|amaretto|sambuca|limoncello|schnapps) liqueur\b", r"\1", rest)
    rest = re.sub(r",?\s*(?:or (?:more|less|to taste)|plus more.*|such as.*|preferably.*|"
                  r"see (?:note|directions|recipe).*|divided|optional|chilled|cold|well chilled)$", "", rest,
                  flags=re.I).strip(" ,")
    if not rest:
        return None
    if kind == "vol":
        unit_word = re.match(r"\s*[\d\s/.½¼¾⅓⅔⅛-]+(?:to\s*[\d/.]+)?\s*(\S+)", line)
        unit_word = unit_word[1] if unit_word else ""
        f = fmt_ml(q, unit_word)
        if f is None:   # a dash, splash or spoon: keep the source words
            lead = re.match(r"\s*([\d\s/.½¼¾⅓⅔⅛-]+\s*\S+)", line)[1].strip().lower()
            lead = re.sub(r"\bdash\b(?=.*\d)|(?<=^1 )dashes", "dash", lead)
            lead = re.sub(r"\b(?:tsps?\.?|teaspoons?|t\.)(?=\s|$)", "tsp", lead)
            lead = re.sub(r"\b(?:tbsps?\.?|tablespoons?|tbs\.?|T)(?=\s|$)", "tbsp", lead)
            # Spoons are written from the parsed amount, so "12 teaspoon" (1/2 with the slash
            # lost) becomes "1/2 tsp". Dashes, splashes and drops keep the source's number.
            if lead.endswith(" tsp"):
                lead = f"{fmt_count(q / 5)} tsp"
            elif lead.endswith(" tbsp"):
                lead = f"{fmt_count(q / 15)} tbsp"
            return f"{lead} {rest}", q, rest
        return f"{f} {rest}", q, rest
    if kind == "count":
        return f"{fmt_count(q)} {rest}", None, rest
    return rest, None, rest


def fmt_count(q):
    if q == int(q):
        return str(int(q))
    w, f = int(q), q - int(q)
    frac = min({.5: "1/2", .25: "1/4", .75: "3/4", 1 / 3: "1/3", 2 / 3: "2/3"}.items(),
               key=lambda kv: abs(kv[0] - f))[1]
    return f"{w} {frac}" if w else frac


def method(directions):
    out = []
    for step in directions:
        step = text_units(name_fix(step)).strip()
        step = re.sub(r"(?:^|(?<=[.!?]))\s*(?:enjoy|cheers|yum+|salud|bottoms up|drink up|serve and enjoy)\b[^.!?]*[.!?]*", "",
                      step, flags=re.I).strip()
        # Personal notes and serving chat: "I add more vodka", "Great with spicy food".
        step = " ".join(x for x in re.split(r"(?<=[.!?])\s+", step)
                        if not re.search(r"\b(?:I|I'm|I've|I'd|we|We|my|My|our|Our)\b|^(?:great|perfect|this is|this drink|"
                                         r"you can|you could|if you|feel free|makes a great|delicious|wonderful)", x, re.I if False else 0)
                        and not re.match(r"(?:great|perfect|this is|this drink|you can|you could|if you|feel free|"
                                         r"makes a great|delicious|wonderful|tastes|it's)", x, re.I))
        step = re.sub(r",?\s+and enjoy\b[^.!?]*[.!?]*$", ".", step, flags=re.I).strip()
        if re.match(r"(?:note|tip|variation|optional|for a\b)", step, re.I):
            continue
        if re.search(r"photograph|photo by|courtesy of|adapted from|recipe (?:by|from)|\bcopyright\b|reprinted", step, re.I):
            continue
        if not step or SERVES.match(step) or re.match(r"^[A-Z][\w &]{1,40}:\s", step) and not step.startswith("Garnish"):
            continue
        step = re.sub(r"\s*(?:Makes|Serves|Yield)[: ]+\d+[^.]*\.?$", "", step, flags=re.I).strip()
        if step:
            out.append(step[0].upper() + step[1:])
    return out


def classify(items, title):
    """items: (text, ml, name). -> (spirit, style) or a reason to drop."""
    vol = Counter()
    for _, ml, name in items:
        for sp, pat in SPIRITS:
            if re.search(pat, name, re.I) and not NOT_ALC.search(name) and not re.search(r"liqueur|schnapps|cream", name, re.I):
                vol[sp] += ml if ml else 1
                break
    spirit = vol.most_common(1)[0][0] if vol else "other"
    names = " ".join(n for _, _, n in items)
    # Long juices are mixers; lemon and lime are the sour part, and so is grapefruit up to 45 ml.
    mixer_ml = sum(ml or 0 for _, ml, n in items if MIXER.search(n) or (JUICE.search(n) and (
        not CITRUS.search(n) or (re.search(r"grapefruit", n, re.I) and (ml or 0) >= 60))))
    has_mixer_unmeasured = any(ml is None and MIXER.search(n) for _, ml, n in items)
    if re.search(r"\btiki|mai tai|pi[nñ]a colada|zombie|painkiller|hurricane|navy grog|scorpion", title, re.I):
        return spirit, "tiki"
    if CREAMY.search(names):
        return spirit, "creamy"
    if spirit == "rum" and TROPICAL.search(names):
        return spirit, "tiki"
    if SPARKLING.search(names) or re.search(r"\bfizz|spritz|royale\b", title, re.I):
        return spirit, "fizzy"
    if mixer_ml >= 60 or has_mixer_unmeasured:
        return spirit, "highball"
    if any(CITRUS.search(n) for _, _, n in items):
        return spirit, "sour"
    if not any(JUICE.search(n) for _, _, n in items):
        return spirit, "stirred"
    return spirit, None


# Every ingredient name in RecipeNLG's NER column must be something that goes in a drink
# (spirits, mixers, fruit, garnishes). This keeps out food that uses alcohol.
DRINK_ALLOW = re.compile(r"^(?:.*\b(?:vodka|gin|rum|tequila|mezcal|whiske?y|bourbon|scotch|rye|brandy|cognac|vermouth|liqueur|triple sec|triple|sec|cointreau|curacao|campari|aperol|schnapps|amaretto|kahlua|baileys|irish cream|grand marnier|bitters|prosecco|champagne|sparkling|wine|sherry|port|beer|ale|lager|stout|cider|sake|absinthe|chartreuse|benedictine|frangelico|midori|galliano|sambuca|ouzo|pisco|cachaca|bacardi|smirnoff|jagermeister|drambuie|chambord|malibu|southern comfort|creme|creme de \w+|everclear|alcohol|juice|nectar|soda|water|seltzer|tonic|cola|coke|sprite|7[- ]?up|ginger|lemonade|limeade|syrup|grenadine|sugar|honey|agave|lemon|lime|orange|grapefruit|pineapple|cranberr\w*|cherr\w*|strawberr\w*|raspberr\w*|blackberr\w*|blueberr\w*|berries|peach\w*|mango\w*|banana\w*|watermelon|melon|passion ?fruit|pomegranate|apple|pear|grapes?|kiwi|coconut|cucumber|mint|basil|rosemary|thyme|ice|cubes?|cream|milk|half and half|half-and-half|eggs?|egg whites?|egg yolks?|nutmeg|cinnamon|cloves?|allspice|vanilla|coffee|espresso|tea|cocoa|chocolate|salt|pepper|tabasco|hot sauce|worcestershire|horseradish|celery|olives?|onions?|twist|peel|zest|rind|wedges?|slices?|sprigs?|mix|sour mix|margarita mix|daiquiri mix|bloody mary mix|concentrate|sherbet|sorbet|ice cream|whipped cream|orgeat|falernum|elderflower|st-germain|maraschino|angostura|peychaud'?s|club soda|ginger ale|ginger beer|cream of coconut|eggnog|lillet|cynar|fernet|amaro|pimm'?s|kirsch|calvados|applejack|armagnac|slivovitz|grappa|limoncello|ouzo|anisette|pernod|punt e mes|dubonnet|cassis|tabasco sauce|bottles?|cans?|liters?|fluid|glass(?:es)?|cocktail|jiggers?|shots?|milliliters?|ml|oz|ounces?|liquor|tia maria|daniel'?s|beefeater|goldschlager|hawaiian punch|fruit punch|fresh fruit|fruit|aged|amber|drink|anise|apricots?|rhubarb|cacao|butterscotch|sweet|st|bitter|banane|formula|advocaat|sage|dashe|hpnotiq|puree|romana|dill|cura[cç]ao|serving|cane|mixer|t|tarragon|aquavit|akvavit|blanco|branca|red|white|drop|noyaux|martini|orchid|herbsaint|brother|wheel|handful|e mes|reposado|anejo|choice|thin|percent|almond|lea(?:f|ve)|maker|if|packet|kirschwasser|fill|dekuyper|lavender|hibiscus|chamomile|jalape[nñ]o|chil(?:l)?i|serrano|habanero|ginger|lemongrass|cardamom|star anise|anise|fig|plum|quince|persimmon|lychee|guava|papaya|tamarind|yuzu|kumquat|blood orange|tangerine|mandarin|clementine|honeydew|agave nectar|demerara|turbinado|muscovado|molasses|maple|rose|violet|matcha|beet|carrot|tomato juice|clamato|kombucha|cold brew|amarena|luxardo|velvet falernum|allspice dram|pimento|frozen|fresh|large|small|ripe|seedless|whole|juiced|squeezed|chilled)s?\b.*|[^a-z]*)$", re.I)


# cookbooks.com is an old US community cookbook site; Recipe Maker drops it too (errors like
# a Black Russian made with Southern Comfort).
DROP_SITES = ["cookbooks.com", "kraftrecipes.com"]
# Titles the device should not show.
CRUDE = re.compile(r"\b(fart|ass|arse|sex|sexy|orgasm\w*|screw(?!driver)\w*|bitch\w*|slut\w*|hooker|pussy|dick|"
                   r"cock(?!tail)\w*|blow ?jobs?|nipples?|spreader|panty|panties|booty|motherf\w*|bastard|shag|"
                   r"hump\w*|kinky|tits?|boobs?|horny|wet dream|porn\w*|stripper|strip and|naked|"
                   r"bong|stoner|hash|naughty|booby|boobies|shaggy|knockers|redneck|retard\w*|squaw|negro|mammy)\b", re.I)


def convert(r, why):
    title = re.sub(r"\s+", " ", r["title"]).strip()
    title = re.sub(r"\s*\((?:alcoholic )?(?:beverage|drink|cocktail)\)|\s+recipe\b.*$", "", title, flags=re.I)
    title = re.sub(r"(?<=[a-z])'S\b", "'s", title)
    title = re.sub(r"\s*\([^)]*\)\s*", " ", title)                     # "(Sheraton-Biloxi)"
    title = re.sub(r"[\"#*]|!+$|:.*$", "", title)
    title = re.sub(r"\s+(?:i{1,3}|iv|\d)$", "", title, flags=re.I)   # quotes, "!!!", "II", ": subtitle"
    title = re.sub(r"^(?:my|the best|best|easy|quick|simple|homemade|mom'?s|grandma'?s)\s+", "", title, flags=re.I)
    title = re.sub(r"\s+", " ", title).strip(" -!,.")
    if not title or CRUDE.search(title):
        why["title"] += 1
        return None
    if any(site in r.get("link", "") for site in DROP_SITES):
        why["site"] += 1
        return None
    if DROP_TITLE.search(title):
        why["title"] += 1
        return None
    ings = json.loads(r["ingredients"])
    dirs = json.loads(r["directions"])
    if not all(DRINK_ALLOW.match(x) for x in json.loads(r["NER"])):
        why["not a drink ingredient"] += 1
        return None
    if DROP_DIRECTIONS.search(" ".join(dirs)):
        why["directions"] += 1
        return None
    if any(DROP_ING.search(l) for l in ings) or not 2 <= len(ings) <= 9:
        why["ingredients"] += 1
        return None
    items = []
    alc = tot = 0
    for line in ings:
        if re.fullmatch(r"[\W\d\s/]*(?:or [\d\s]+)?(?:cups? )?(?:of )?(?:crushed |cracked |cubed |shaved |large )?ice(?: cubes?)?\W*|.*\bcups? (?:of )?(?:crushed )?ice\b.*", line, re.I):
            continue   # ice goes in the method
        it = ingredient(line)
        if it == ("", None, ""):
            continue
        if it is not None and re.search(r"\b(?:ounces?|oz|jiggers?|cups?|pints?)\b", it[0].replace("no. 1 cup", ""), re.I):
            it = None
        if it is None:
            why["broken"] += 1
            return None
        items.append(it)
        if it[1]:
            tot += it[1]
            if ALC.search(it[2]) and not NOT_ALC.search(it[2]):
                alc += it[1]
    if alc < 20:
        why["no measured alcohol"] += 1
        return None
    if alc > 120 or tot > 450:
        why["more than a drink"] += 1
        return None
    # The same ingredient twice, amounts aside: "1 dash orange bitters", "2 dashes orange bitters".
    names = [re.sub(r",.*$", "", it[2].lower()).strip() for it in items]
    if len(set(names)) < len(names):
        why["repeat"] += 1
        return None
    spirit, style = classify(items, title)
    if style is None:
        why["no style"] += 1
        return None
    steps = method(dirs)
    if any(re.search(r"\b\d+/\d+ x\b|\bx\b", t) for t, _, _ in items):
        why["ingredients"] += 1
        return None
    if not steps or not 25 <= sum(len(s) for s in steps) <= 600:
        why["method"] += 1
        return None
    # The title comes after the ingredients, so the name the model writes can follow what is
    # in the glass rather than come first and borrow a famous drink's name.
    text = "\n".join([f"Spirit: {spirit}", f"Style: {style}", "Ingredients:"]
                     + [f"- {t}" for t, _, _ in items] + [f"Title: {title_fix(title)}", "Method:"]
                     + [f"{i + 1}. {s}" for i, s in enumerate(steps)])
    try:
        text.encode("ascii")
    except UnicodeEncodeError:
        text = (text.replace("’", "'").replace("‘", "'").replace("“", '"')
                .replace("”", '"').replace("–", "-").replace("—", ", ").replace("°", " degrees")
                .replace("é", "e").replace("ç", "c").replace("à", "a").replace("ñ", "n"))
        try:
            text.encode("ascii")
        except UnicodeEncodeError:
            why["not ascii"] += 1
            return None
    return text, spirit, style


WORDS = Path("/usr/share/dict/words")


def allowlist(kept, why):
    """Drop drinks whose ingredient list has a word that is neither English nor in at least
    two drinks: almost all are one-off brands ("el tesoro", "snapple") or source junk, left
    after the typo and brand maps. Needs a word list (macOS and most Linux have
    /usr/share/dict/words); without one, the check is skipped."""
    if not WORDS.exists():
        print(f"warning: {WORDS} not found, word check skipped")
        return kept
    eng = {w.strip().lower() for w in WORDS.open()}
    eng |= {w for line in (Path(__file__).resolve().parent / "drink_words.txt").open()
            if not line.startswith("#") for w in line.split()}

    def english(w):
        def one(p):
            return any(x and x in eng for x in (p, p[:-1] if p.endswith("s") else "", p[:-2] if p.endswith("es") else "",
                       p[:-3] + "y" if p.endswith("ies") else "", p[:-2] if p.endswith("ed") else "",
                       p[:-1] if p.endswith("ed") else "", p.replace("our", "or"), p.replace("is", "iz"),
                       p[:-2] if p.endswith("'s") else ""))
        return all(one(p) for p in w.split("-") if p)

    def words(t):
        ings = t.split("Ingredients:")[1].split("\nTitle:")[0]
        return set(re.findall(r"[a-z][a-z'&-]*[a-z]", ings.lower()))

    seen = Counter(w for t, _, _ in kept for w in words(t))
    unknown = lambda w: seen[w] < 2 and not english(w)
    out = []
    for text, spirit, style in kept:
        head, rest = text.split("Ingredients:\n", 1)
        ings, tail = rest.split("\nTitle:", 1)
        lines, ok = [], True
        for line in ings.split("\n"):
            bad = [w for w in re.findall(r"[a-z][a-z'&-]*[a-z]", line.lower()) if unknown(w)]
            if bad:
                # A brand in front of what is in the bottle ("brugal rum", "citadelle gin"):
                # drop the brand words if a known ingredient word is left.
                kept_words = [w for w in line[2:].split()
                              if not (re.search(r"[a-z]", w.lower()) and unknown(w.lower().strip(",.()'")))]
                left = " ".join(kept_words)
                if re.search(r"\b(?:rum|gin|vodka|tequila|mezcal|whisky|whiskey|bourbon|rye|brandy|cognac|"
                             r"pisco|liqueur|schnapps|bitters|vermouth|sherry|port|wine|prosecco|champagne|"
                             r"beer|ale|cider|sake|tonic|soda|juice|syrup|cream|absinthe|amaro|grappa|cachaca|"
                             r"lemonade|tea|nectar)\b", left, re.I) and not re.search(r"\b(?:recipe|hug|meetings|online|"
                             r"stores|if you can find|like it|ya)\b", line, re.I):
                    line = "- " + re.sub(r"\s+", " ", left).strip(" ,")
                else:
                    ok = False
                    break
            lines.append(line)
        if ok:
            out.append((head + "Ingredients:\n" + "\n".join(lines) + "\nTitle:" + tail, spirit, style))
        else:
            why["unknown word"] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args()
    why = Counter()
    seen = set()
    kept = []
    for l in open(a.src):
        r = json.loads(l)
        c = convert(r, why)
        if c is None:
            continue
        text, spirit, style = c
        key = re.sub(r"[^a-z]", "", text.split("Ingredients:")[1].split("\nTitle:")[0].lower())
        if key in seen:
            why["duplicate"] += 1
            continue
        seen.add(key)
        kept.append(c)
    kept = allowlist(kept, why)
    # A drink titled exactly a classic that lacks the classic's ingredients ("Mai Tai" with
    # no lime or orgeat) is mislabelled in the source; it would teach the model to borrow names.
    n = len(kept)
    kept = [k for k in kept if not borrowed(*__import__("classics").parts(k[0]))]
    why["borrowed classic name"] += n - len(kept)
    # A word doubled by the source or a rewrite ("vodka vodka", "dash dash").
    kept = [(re.sub(r"(?m)^(- .*)$", lambda m: re.sub(r"\b([A-Za-z']{3,}) \1\b", r"\1", m[1]), t), sp, st)
            for t, sp, st in kept]
    # "a dash of bitters" comes through as "- dash bitters": write it as "1 dash".
    kept = [(re.sub(r"(?m)^- (?:a )?dash(?:es)?\b", "- 1 dash", t), sp, st) for t, sp, st in kept]
    # A guard: an ingredient line with a unit but no number is a bug in the converter, not
    # in the source ("- ml tequila" when a brand strip took the amount with it).
    lost = [t for t, _, _ in kept if re.search(r"^- (?:ml|tsp|tbsp|dash|dashes)\b|'s's\b", t, re.M)]
    if lost:
        raise SystemExit(f"{len(lost)} drinks have an amount with no number or a doubled 's, e.g.:\n{lost[0]}")
    Path(a.out).write_text("".join(t + "\n" + EOT + "\n" for t, _, _ in kept))
    print(f"kept {len(kept)}; dropped {dict(why.most_common())}")
    grid = Counter((s, st) for _, s, st in kept)
    styles = ["sour", "stirred", "highball", "fizzy", "creamy", "tiki"]
    print(f"{'':>8}" + "".join(f"{s:>9}" for s in styles))
    for sp in ["gin", "vodka", "rum", "tequila", "bourbon", "rye", "scotch", "whisky", "brandy", "other"]:
        print(f"{sp:>8}" + "".join(f"{grid[(sp, s)]:>9}" for s in styles))
    random.seed(0)
    for t, _, _ in random.sample(kept, min(a.show, len(kept))):
        print("\n" + t)


if __name__ == "__main__":
    main()
