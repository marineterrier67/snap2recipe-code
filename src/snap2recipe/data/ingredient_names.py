"""Rules to clean ingredient names, e.g. '2 Tbsp. chopped fresh parsley' -> 'parsley'."""
import re

UNITS = {
    "cup", "cups", "c", "tablespoon", "tablespoons", "tbsp", "tbs", "teaspoon", "teaspoons", "tsp",
    "pound", "pounds", "lb", "lbs", "ounce", "ounces", "oz", "gram", "grams", "g", "kg", "kilogram",
    "ml", "milliliter", "milliliters", "l", "liter", "liters", "quart", "quarts", "qt", "pint", "pints",
    "gallon", "inch", "inches", "pinch", "pinches", "dash", "dashes", "clove", "cloves", "can", "cans",
    "jar", "jars", "package", "packages", "pkg", "bunch", "bunches", "sprig", "sprigs", "slice", "slices",
    "stick", "sticks", "head", "heads", "stalk", "stalks", "piece", "pieces", "handful", "bag", "box",
    "bottle", "container", "envelope", "sheet", "sheets", "drop", "drops", "fl", "large", "medium",
    "small", "whole", "half", "halves", "x", "wedge", "wedges", "strip", "strips", "fillet", "fillets", "leaf", "leaves", "sprinkle",
}
DESCRIPTORS = {
    "fresh", "freshly", "chopped", "finely", "coarsely", "roughly", "thinly", "thickly", "sliced", "diced",
    "minced", "grated", "shredded", "ground", "crushed", "peeled", "seeded", "pitted", "trimmed", "cut",
    "into", "about", "plus", "more", "for", "serving", "to", "taste", "divided", "optional", "softened",
    "melted", "room", "temperature", "cold", "warm", "hot", "packed", "lightly", "firmly", "loosely",
    "toasted", "cooked", "uncooked", "raw", "dried", "frozen", "thawed", "drained", "rinsed", "halved",
    "quartered", "cubed", "julienned", "beaten", "sifted", "well", "shaken", "very", "extra", "good",
    "quality", "of", "and", "or", "a", "an", "the", "such", "as", "each", "other", "few", "some",
    "boneless", "skinless", "skin-on", "bone-in", "unsalted", "salted", "kosher", "store-bought",
    "homemade", "organic", "low-sodium", "reduced-sodium", "lukewarm", "chilled", "sliced", "torn",
    "picked", "stemmed", "removed", "reserved", "at", "in", "on", "with", "from", "lengthwise", "crosswise",
    "virgin", "fine", "coarse", "flaky", "granulated", "pure", "plain", "regular", "light", "dark",
}
_FRACTIONS = "¼½¾⅓⅔⅛⅜⅝⅞"


def singularize(word):
    if len(word) <= 3 or word.endswith(("ss", "us", "is")):
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith("oes"):
        return word[:-2]
    if word.endswith("s"):
        return word[:-1]
    return word


def normalize_ingredient(line: str) -> str:
    """'2 Tbsp. finely chopped fresh parsley, divided' -> 'parsley'."""
    s = re.sub(r"\(.*?\)", " ", line.lower())  # remove text in parentheses
    # the name is usually before the first comma
    for part in re.split(r"[,;]", s):
        part = re.sub(rf"[\d{_FRACTIONS}/.\-–]+", " ", part)
        part = re.sub(r"[^a-z\s']", " ", part)
        words = [w.strip("'") for w in part.split()]
        words = [w for w in words if w and w not in UNITS and w not in DESCRIPTORS]
        if words:
            return " ".join(singularize(w) for w in words[-3:])  # the main word is at the end
    return ""


# Meat and fish types, used to merge cuts ('chicken thigh' -> 'chicken')
PROTEIN_TYPES = {
    "chicken": ["chicken", "hen", "poussin"],
    "turkey": ["turkey"],
    "duck": ["duck"],
    "beef": ["beef", "steak", "brisket", "sirloin", "ribeye", "tenderloin", "veal", "oxtail"],
    "pork": ["pork", "bacon", "ham", "pancetta", "prosciutto", "guanciale", "chorizo", "sausage", "salami"],
    "lamb": ["lamb", "mutton", "goat"],
    "fish": ["fish", "salmon", "tuna", "cod", "halibut", "trout", "anchovy", "sardine", "mackerel", "snapper",
             "bass", "tilapia", "swordfish", "haddock", "sole", "branzino", "catfish"],
    "seafood": ["shrimp", "prawn", "crab", "lobster", "scallop", "mussel", "clam", "oyster", "squid",
                "calamari", "octopus"],
}
# not meat: chicken broth, fish sauce...
NOT_MEAT = {"broth", "stock", "bouillon", "fat", "sauce", "paste", "dripping", "gelatin", "powder", "base",
            "seasoning", "skin", "bone", "liver"}
MERGE_CUTS = {"chicken", "turkey", "duck", "beef", "pork", "lamb", "veal"}


def protein_type(name):
    """'chicken thigh' -> 'chicken', 'fish sauce' -> None, 'salmon' -> 'fish'."""
    words = name.split()
    if any(w in NOT_MEAT for w in words):
        return None
    for family, keywords in PROTEIN_TYPES.items():
        if any(k in words for k in keywords):
            return family
    return None


def merge_meat_cuts(name):
    """'chicken thigh' -> 'chicken', 'ground beef' -> 'beef', 'chicken broth' stays the same."""
    words = name.split()
    if any(w in NOT_MEAT for w in words):
        return name
    for w in words:
        if w in MERGE_CUTS:
            return "beef" if w == "veal" else w
    return name


def map_to_vocab(name, vocab_set):
    """Find the ingredient in the vocabulary, e.g. 'baby spinach' -> 'spinach'."""
    words = name.split()
    for k in range(len(words), 0, -1):
        cand = " ".join(words[-k:])
        if cand in vocab_set:
            return cand
    return None
