"""Find a recipe online (Allrecipes, then TheMealDB) when the dish is not in our database, and save it."""
import html
import json
import re
import urllib.request
from pathlib import Path
from urllib.parse import quote_plus

SEARCH = "https://www.allrecipes.com/search?q="
MEALDB = "https://www.themealdb.com/api/json/v1/1/search.php?s="
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
           "Accept-Language": "en-US,en"}
TIMEOUT = 10


def search_url(name):
    return SEARCH + quote_plus(name.strip())


def get_page(url):
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return response.read().decode("utf-8", "replace")


def recipe_links(page):
    """Recipe pages listed in a search page, in order."""
    links = re.findall(r"https://www\.allrecipes\.com/recipe/\d+/[a-z0-9-]+/?", page)
    return list(dict.fromkeys(links))


def _clean(text):
    return re.sub(r"\s+", " ", html.unescape(str(text))).strip()


def _find_recipe(data):
    """The first JSON-LD object of type Recipe."""
    if isinstance(data, list):
        for item in data:
            found = _find_recipe(item)
            if found:
                return found
    elif isinstance(data, dict):
        kind = data.get("@type", [])
        if "Recipe" in (kind if isinstance(kind, list) else [kind]):
            return data
        if "@graph" in data:
            return _find_recipe(data["@graph"])
    return None


def _steps(item):
    """Instructions can be a text, a list of steps or a list of sections."""
    if isinstance(item, str):
        return [_clean(item)]
    if isinstance(item, list):
        return [s for x in item for s in _steps(x)]
    if isinstance(item, dict):
        if "itemListElement" in item:
            return _steps(item["itemListElement"])
        return [_clean(item.get("text", ""))]
    return []


def parse_recipe(page):
    """Title, ingredient lines and instructions of a recipe page, or None."""
    for block in re.findall(r'<script[^>]*application/ld\+json[^>]*>(.*?)</script>', page, re.S):
        try:
            recipe = _find_recipe(json.loads(block))
        except ValueError:
            continue
        if recipe and recipe.get("recipeIngredient"):
            steps = [s for s in _steps(recipe.get("recipeInstructions", [])) if s]
            return {"source_title": _clean(recipe.get("name", "")),
                    "raw_ingredients": [_clean(x) for x in recipe["recipeIngredient"] if _clean(x)],
                    "instructions": "\n".join(steps)}
    return None


def fetch(name, get=get_page, max_pages=3):
    """Search Allrecipes and return the first recipe found, or None."""
    for url in recipe_links(get(search_url(name)))[:max_pages]:
        recipe = parse_recipe(get(url))
        if recipe and recipe["instructions"]:
            recipe.update(source=url, source_name="Allrecipes")
            return recipe
    return None


def fetch_mealdb(name, get=get_page):
    """Search TheMealDB (free recipe API) and return the first recipe found, or None."""
    meals = json.loads(get(MEALDB + quote_plus(name.strip()))).get("meals") or []
    for meal in meals:
        lines = [f"{(meal.get(f'strMeasure{i}') or '').strip()} {(meal.get(f'strIngredient{i}') or '').strip()}"
                 for i in range(1, 21)]
        lines = [_clean(line) for line in lines if (line or "").strip()]
        steps = [_clean(x) for x in (meal.get("strInstructions") or "").splitlines() if _clean(x)]
        if lines and steps:
            return {"source_title": meal["strMeal"], "raw_ingredients": lines, "instructions": "\n".join(steps),
                    "source": f"https://www.themealdb.com/meal/{meal['idMeal']}", "source_name": "TheMealDB"}
    return None


class OnlineRecipes:
    """Recipes found on Allrecipes, saved in one JSON file."""

    def __init__(self, path, get=get_page, on_save=None):
        self.path = Path(path)
        self.get = get
        self.on_save = on_save
        self.recipes = {}
        if self.path.exists():
            for r in json.loads(self.path.read_text(encoding="utf-8")):
                self.recipes[r["title"].lower()] = r

    def records(self):
        return list(self.recipes.values())

    def find(self, name, to_vocab=None):
        """Saved recipe of this dish, or a new one from Allrecipes. None if nothing is found."""
        name = (name or "").strip()
        if not name:
            return None
        if name.lower() in self.recipes:
            return self.recipes[name.lower()]
        found = None
        for site, search in [("Allrecipes", fetch), ("TheMealDB", fetch_mealdb)]:
            try:
                found = search(name, self.get)
            except Exception as err:
                print(f"{site}: {err}")
                continue
            if found:
                break
            print(f"{site}: no recipe for {name}")
        if found is None:
            return None
        known = [to_vocab(line) for line in found["raw_ingredients"]] if to_vocab else []
        record = {"title": name, "ingredients": list(dict.fromkeys(k for k in known if k)), **found}
        self.recipes[name.lower()] = record
        self.save()
        return record

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.records(), ensure_ascii=False, indent=1), encoding="utf-8")
        if self.on_save:
            self.on_save()
