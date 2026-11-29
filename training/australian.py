"""Australian names and spellings for US recipe text, from Recipe Maker
(github.com/justinmclean/esp32-recipe-maker, training/convert_recipenlg.py).

    australian("1/2 cup powdered sugar, flavored") -> "1/2 cup icing sugar, flavoured"
"""
import re

NAMES = [
    # Earlier entries win: "biscuit" (a US scone) must change before "cookie" becomes "biscuit".
    ("biscuit mix", "scone mix"), ("biscuits", "scones"), ("biscuit", "scone"),
    ("cookie sheets", "baking trays"), ("cookie sheet", "baking tray"),
    ("waxed paper", "baking paper"), ("wax paper", "baking paper"), ("plastic wrap", "cling wrap"),
    ("frosting", "icing"), ("self rising flour", "self-raising flour"),
    ("red pepper flakes", "chilli flakes"), ("crushed red pepper", "chilli flakes"),
    ("center", "centre"), ("centers", "centres"), ("coloring", "colouring"), ("color", "colour"),
    ("flavoring", "flavouring"), ("flavor", "flavour"), ("flavors", "flavours"),
    ("favorite", "favourite"), ("grnd", "ground"),
    # US "mincemeat" is the Christmas fruit filling, which Australians call fruit mince.
    ("mock mincemeat", "fruit mince"), ("mincemeat", "fruit mince"),
    # US "squash" covers what Australians call pumpkin (the big winter kinds) and squash
    # (the small yellow and green summer kinds). Spaghetti squash keeps its name.
    ("butternut squash", "butternut pumpkin"), ("butternut squashes", "butternut pumpkins"),
    ("winter squash", "pumpkin"), ("hubbard squash", "pumpkin"),
    ("kabocha squash", "Japanese pumpkin"), ("kabocha", "Japanese pumpkin"),
    ("acorn squashes", "golden nugget pumpkins"), ("acorn squash", "golden nugget pumpkin"),
    ("yellow summer squash", "yellow squash"), ("summer squash", "yellow squash"),
    ("cilantro", "coriander"), ("bell peppers", "capsicums"), ("bell pepper", "capsicum"),
    ("green peppers", "green capsicums"), ("green pepper", "green capsicum"),
    ("red peppers", "red capsicums"), ("red pepper", "red capsicum"),
    ("zucchini", "zucchini"), ("eggplant", "eggplant"),
    ("shrimp", "prawns"), ("scallions", "spring onions"), ("scallion", "spring onion"),
    ("green onions", "spring onions"), ("green onion", "spring onion"),
    ("ground beef", "beef mince"), ("ground pork", "pork mince"), ("ground turkey", "turkey mince"),
    ("hamburger meat", "beef mince"), ("all-purpose flour", "plain flour"), ("all purpose flour", "plain flour"),
    ("self-rising flour", "self-raising flour"), ("powdered sugar", "icing sugar"),
    ("confectioners' sugar", "icing sugar"), ("confectioners sugar", "icing sugar"),
    ("granulated sugar", "caster sugar"), ("heavy cream", "thickened cream"),
    ("whipping cream", "thickened cream"), ("half-and-half", "light cream"),
    ("cornstarch", "cornflour"), ("baking soda", "bicarbonate of soda"),
    ("arugula", "rocket"), ("romaine", "cos lettuce"), ("snow peas", "snow peas"),
    # US "tomato sauce" is passata. This must come before ketchup becomes tomato sauce.
    ("tomato sauce", "tomato passata"),
    # "Tomato ketchup" first, or it would become "tomato tomato sauce".
    ("tomato ketchup", "tomato sauce"), ("tomato catsup", "tomato sauce"),
    ("garbanzo beans", "chickpeas"), ("catsup", "tomato sauce"), ("ketchup", "tomato sauce"),
    ("broil", "grill"), ("broiler", "grill"), ("skillet", "frying pan"),
    ("liters", "litres"), ("liter", "litre"),
    ("chilies", "chillies"), ("chilis", "chillies"), ("chiles", "chillies"), ("chili", "chilli"),
    # A crock pot is a slow cooker; Australians say slow cooker.
    ("crock pots", "slow cookers"), ("crockpots", "slow cookers"), ("crock-pots", "slow cookers"),
    ("crock pot", "slow cooker"), ("crockpot", "slow cooker"), ("crock-pot", "slow cooker"),
    ("crockery cooker", "slow cooker"), ("crockery pot", "slow cooker"), ("crock", "slow cooker"),
    ("canola oil", "canola oil"), ("cookies", "biscuits"), ("cookie", "biscuit"),
    ("oleo", "margarine"), ("oleomargarine", "margarine"), ("jello", "jelly"), ("jell-o", "jelly"),
    # Found by audit_data.py: US terms still common in the data.
    ("broths", "stocks"), ("broth", "stock"),
    ("bouillon cubes", "stock cubes"), ("bouillon cube", "stock cube"),
    ("bouillon granules", "stock powder"), ("bouillon powder", "stock powder"), ("bouillon", "stock"),
    ("yogurt", "yoghurt"), ("yogurts", "yoghurts"), ("whole wheat", "wholemeal"),
    ("whole-wheat", "wholemeal"), ("aluminum", "aluminium"), ("parchment paper", "baking paper"),
    ("parchment", "baking paper"),
    ("pie crusts", "pastry cases"), ("pie crust", "pastry case"), ("pie shells", "pastry cases"),
    ("pie shell", "pastry case"),
    ("graham cracker crumbs", "digestive biscuit crumbs"), ("graham crackers", "digestive biscuits"),
    ("graham cracker", "digestive biscuit"), ("light corn syrup", "glucose syrup"),
    ("dark corn syrup", "golden syrup"), ("corn syrup", "glucose syrup"),
    ("superfine sugar", "caster sugar"), ("cornmeal", "polenta"), ("corn meal", "polenta"),
    ("hamburger buns", "burger buns"), ("hamburger bun", "burger bun"),
    ("hamburger patties", "burger patties"), ("hamburgers", "burgers"), ("hamburger", "beef mince"),
    ("canadian bacon", "shortcut bacon"), ("navy beans", "cannellini beans"),
    ("great northern beans", "cannellini beans"), ("pinto beans", "borlotti beans"),
    ("lima beans", "butter beans"), ("fava beans", "broad beans"), ("beets", "beetroot"),
    ("beet", "beetroot"), ("cantaloupe", "rockmelon"), ("swiss chard", "silverbeet"),
    ("rutabaga", "swede"), ("popsicles", "icy poles"), ("popsicle", "icy pole"),
    ("frankfurters", "frankfurts"), ("frankfurter", "frankfurt"),
    ("french fries", "chips"), ("steak fries", "chips"), ("shoestring fries", "chips"),
    ("saltine crackers", "water crackers"), ("saltines", "water crackers"),
    ("saltine", "water cracker"), ("grape jelly", "grape jam"),
    ("candy thermometer", "sugar thermometer"), ("hard candies", "boiled lollies"),
    ("hard candy", "boiled lollies"), ("candies", "lollies"),
    ("monterey jack cheese", "colby cheese"), ("monterey jack", "colby"),
    ("vegetable shortening", "Copha"), ("shortening", "Copha"),
    ("cheesecloth", "muslin"), ("jelly roll pan", "Swiss roll tin"), ("loaf pan", "loaf tin"),
    ("loaf pans", "loaf tins"), ("sheet pan", "baking tray"), ("tube pan", "ring tin"),
    ("springform pan", "springform tin"), ("bundt pan", "bundt tin"), ("muffin pan", "muffin tin"),
    ("muffin pans", "muffin tins"), ("cake pan", "cake tin"), ("cake pans", "cake tins"),
    ("pie plate", "pie dish"),
    ("vegetable oil cooking spray", "vegetable oil spray"), ("olive oil cooking spray", "olive oil spray"),
    ("canola oil cooking spray", "canola oil spray"),
    ("nonstick cooking spray", "cooking oil spray"), ("non-stick cooking spray", "cooking oil spray"),
    ("cooking spray", "cooking oil spray"), ("nonstick spray", "cooking oil spray"),
    ("old bay seasoning", "seafood seasoning"),
    ("old bay", "seafood seasoning"), ("mrs. dash", "salt-free seasoning"),
    ("savory", "savoury"), ("omelets", "omelettes"), ("omelet", "omelette"),
    ("molds", "moulds"), ("mold", "mould"), ("fiber", "fibre"), ("gray", "grey"),
    ("donuts", "doughnuts"), ("donut", "doughnut"), ("colors", "colours"),
    ("appetizers", "starters"), ("appetizer", "starter"),
    ("chile peppers", "chillies"), ("chile pepper", "chilli"), ("chile", "chilli"),
    ("whole milk", "full-cream milk"), ("sharp cheddar", "vintage cheddar"),
    ("gingerroot", "fresh ginger"), ("ginger root", "fresh ginger"),
    ("purple onions", "red onions"), ("purple onion", "red onion"),
    ("ground chuck", "beef mince"), ("ground round", "beef mince"), ("ground sirloin", "beef mince"),
    ("fries", "chips"), ("a stick of butter", "125 g butter"), ("one stick of butter", "125 g butter"),
    ("candy bars", "chocolate bars"), ("candy bar", "chocolate bar"),
]
NAME_RES = [(re.compile(r"\b" + re.escape(us) + r"\b", re.I), au) for us, au in NAMES if us != au]
# US brand names in front of a plain ingredient: "Hellmann's mayonnaise" -> "mayonnaise".
BRANDS = re.compile(r"\b(?:hershey'?s?|nestle'?s?|land o'? ?lakes|heinz|hellmann'?s?|best foods|"
                    r"mccormick'?s?|lawry'?s?|smucker'?s?)\s*", re.I)
# American -ize spellings: caramelized -> caramelised. Not size, prize, seize, maize.
IZE = re.compile(r"\b(?!(?:si|pri|sei|mai|capsi|downsi|oversi|bitesi|resi)z)([a-z]+i)z(e|es|ed|ing|er|ers)\b", re.I)
MISSPELT_CARAMEL = re.compile(r"\bcar(?:a?mel|mal)i[sz](e|es|ed|ing)\b", re.I)


NAME_RES = [(re.compile(r"\b" + re.escape(us) + r"\b", re.I), au) for us, au in NAMES if us != au]
# US brand names in front of a plain ingredient: "Hellmann's mayonnaise" -> "mayonnaise".
BRANDS = re.compile(r"\b(?:hershey'?s?|nestle'?s?|land o'? ?lakes|heinz|hellmann'?s?|best foods|"
                    r"mccormick'?s?|lawry'?s?|smucker'?s?)\s*", re.I)
# American -ize spellings: caramelized -> caramelised. Not size, prize, seize, maize.
IZE = re.compile(r"\b(?!(?:si|pri|sei|mai|capsi|downsi|oversi|bitesi|resi)z)([a-z]+i)z(e|es|ed|ing|er|ers)\b", re.I)
MISSPELT_CARAMEL = re.compile(r"\bcar(?:a?mel|mal)i[sz](e|es|ed|ing)\b", re.I)


BRANDS = re.compile(r"\b(?:hershey'?s?|nestle'?s?|land o'? ?lakes|heinz|hellmann'?s?|best foods|"
                    r"mccormick'?s?|lawry'?s?|smucker'?s?)\s*", re.I)
# American -ize spellings: caramelized -> caramelised. Not size, prize, seize, maize.
IZE = re.compile(r"\b(?!(?:si|pri|sei|mai|capsi|downsi|oversi|bitesi|resi)z)([a-z]+i)z(e|es|ed|ing|er|ers)\b", re.I)
MISSPELT_CARAMEL = re.compile(r"\bcar(?:a?mel|mal)i[sz](e|es|ed|ing)\b", re.I)


IZE = re.compile(r"\b(?!(?:si|pri|sei|mai|capsi|downsi|oversi|bitesi|resi)z)([a-z]+i)z(e|es|ed|ing|er|ers)\b", re.I)
MISSPELT_CARAMEL = re.compile(r"\bcar(?:a?mel|mal)i[sz](e|es|ed|ing)\b", re.I)


MISSPELT_CARAMEL = re.compile(r"\bcar(?:a?mel|mal)i[sz](e|es|ed|ing)\b", re.I)


CROCK_FIXES = [
    (re.compile(r"\bcan\s?crock-?\s?pots?\b", re.I), "slow cooker"),     # "Cancrockpot Chicken"
    (re.compile(r"\bcrock-?\s?pot(?:t?ing)\b|\bcrocking\b", re.I), "slow cooking"),
    (re.compile(r"\bcrocked\b", re.I), "slow-cooked"),
    (re.compile(r"\bcrockettes?\b|\bcrocket\s?pots?\b", re.I), "slow cooker"),
    (re.compile(r"\bcrocketts?\b|\bcroquets\b", re.I), "croquettes"),   # misspelt croquettes
    (re.compile(r"\bpam\b(?:\s+(?:non-?stick\s+)?(?:cooking\s+)?spray)?", re.I),
     "cooking oil spray"),                                                # the PAM brand
    (re.compile(r"crock-?\s?(?:pot|pt|port)s?(?=[a-z])", re.I), "slow cooker "),
    (re.compile(r"(?<=[a-z])crock-?\s?(?:pot|pt|port)s?", re.I), " slow cooker"),
    (re.compile(r"\bcrock-?\s?(?:pt|port)s?\b", re.I), "slow cooker"),
]


def australian(text):
    for rx, au in CROCK_FIXES:
        def repl(m, au=au):
            # Capitals only in a title ("Crockette Macaroni" -> "Slow Cooker Macaroni") or at
            # the start of a sentence, not for a brand name mid-sentence ("in Crockette.").
            w = m.group(0).strip()
            before = m.string[:m.start()].rstrip()
            prev = before.split()[-1] if before.split() else ""
            if not w[:1].isupper():
                return au
            after = m.string[m.end():].split()
            nxt = after[0] if after else ""
            if not before or before.endswith((".", "!", "?")):
                # A title when the next word is capitalised too ("Crockette Macaroni").
                return au.title() if nxt[:1].isupper() else au[0].upper() + au[1:]
            return au.title() if prev[:1].isupper() else au
        text = rx.sub(repl, text)
    text = BRANDS.sub("", text)
    text = MISSPELT_CARAMEL.sub(lambda m: "caramelis" + m.group(1), text)
    text = IZE.sub(lambda m: m.group(1) + "s" + m.group(2), text)
    for rx, au in NAME_RES:
        def repl(m, au=au):
            w = m.group(0)
            if w.istitle():
                return au.title()        # "Skillet Cakes" -> "Frying Pan Cakes"
            return au[0].upper() + au[1:] if w[0].isupper() else au
        text = rx.sub(repl, text)
    text = re.sub(r"\b(\d+)-\1C\b", r"\1C", text)   # "55-55C" after rounding
    # US "half and half" (half milk, half cream) is light cream. Not "cut in half and half again".
    text = re.sub(r"\bhalf (?:and|&) half\b(?! again)", "light cream", text, flags=re.I)
    return text


