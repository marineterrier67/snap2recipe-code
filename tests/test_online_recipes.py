"""Recipes from Allrecipes (fake pages, no internet)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snap2recipe.demo import is_unsure, online_message  # noqa: E402
from snap2recipe.online_recipes import OnlineRecipes, fetch, parse_recipe  # noqa: E402

URL = "https://www.allrecipes.com/recipe/123/banh-xeo/"
SEARCH_PAGE = f'<a href="{URL}">Banh Xeo</a><a href="{URL}">again</a>'
LD = [{"@context": "http://schema.org", "@type": ["Recipe", "NewsArticle"], "name": "Banh Xeo &amp; Herbs",
       "recipeIngredient": ["1 cup rice flour", "200 g pork belly", " "],
       "recipeInstructions": [{"@type": "HowToSection", "itemListElement": [
           {"@type": "HowToStep", "text": "Mix the batter."}, {"@type": "HowToStep", "text": "Fry  it."}]}]}]
RECIPE_PAGE = f'<html><script type="application/ld+json">{json.dumps(LD)}</script></html>'


def fake_get(calls):
    def get(url):
        calls.append(url)
        return RECIPE_PAGE if url == URL else SEARCH_PAGE
    return get


def test_parse_recipe():
    r = parse_recipe(RECIPE_PAGE)
    assert r["source_title"] == "Banh Xeo & Herbs"
    assert r["raw_ingredients"] == ["1 cup rice flour", "200 g pork belly"]
    assert r["instructions"] == "Mix the batter.\nFry it."
    assert parse_recipe("<html>no recipe</html>") is None


def test_fetch():
    calls = []
    r = fetch("banh xeo", fake_get(calls))
    assert r["source"] == URL and calls[0].endswith("search?q=banh+xeo")


def test_saved_and_reused(tmp_path):
    calls = []
    online = OnlineRecipes(tmp_path / "online_recipes.json", get=fake_get(calls))
    r = online.find("Banh xeo", to_vocab=lambda line: line.split()[-1])
    assert r["title"] == "Banh xeo" and "flour" in r["ingredients"]
    online.find("banh xeo")
    assert len(calls) == 2  # the second time comes from the saved file
    again = OnlineRecipes(tmp_path / "online_recipes.json", get=fake_get([]))
    assert again.find("BANH XEO")["source"] == URL


def test_no_internet(tmp_path):
    def broken(url):
        raise OSError("no internet")
    assert OnlineRecipes(tmp_path / "r.json", get=broken).find("Pho") is None


def test_messages():
    assert is_unsure({"Pho": 0.4, "Ramen": 0.3}) and is_unsure({"Pho": 0.6, "Ramen": 0.5})
    assert not is_unsure({"Pho": 0.9, "Ramen": 0.05})
    web = {"source": URL, "source_title": "Banh Xeo"}
    assert URL in online_message("Banh xeo", web)
    assert "search?q=Club+sandwich" in online_message("Club sandwich", None)
    assert "TheMealDB" in online_message("Pho", {"source": "u", "source_title": "Pho", "source_name": "TheMealDB"})
    assert "Not sure" in online_message("Pho", {"title": "Pho"}, unsure=True)
    assert online_message("Pho", {"title": "Pho"}) == ""


def test_merge_folders(tmp_path):
    from snap2recipe.cloud_sync import merge_folders
    remote, local = tmp_path / "remote", tmp_path / "local"
    (remote / "pho").mkdir(parents=True)
    (remote / "pho" / "recipe.json").write_text("{}")
    (remote / "online_recipes.json").write_text(json.dumps([{"title": "Pho"}, {"title": "Ramen"}]))
    local.mkdir()
    (local / "online_recipes.json").write_text(json.dumps([{"title": "ramen", "mine": True}]))
    merge_folders(remote, local)
    saved = json.loads((local / "online_recipes.json").read_text())
    assert (local / "pho" / "recipe.json").exists()
    assert sorted(r["title"] for r in saved) == ["Pho", "ramen"] and saved[0]["mine"]


def test_sync_needs_token(tmp_path, monkeypatch):
    from snap2recipe.cloud_sync import CloudSync
    monkeypatch.delenv("HF_TOKEN", raising=False)
    (tmp_path / "hf_repo.txt").write_text("user/snap2recipe-app")
    assert CloudSync.from_env(tmp_path / "custom_dishes", tmp_path) is None
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    sync = CloudSync.from_env(tmp_path / "custom_dishes", tmp_path)
    assert sync.repo_id == "user/snap2recipe-app"


def test_save_calls_back(tmp_path):
    calls = []
    online = OnlineRecipes(tmp_path / "r.json", get=fake_get([]), on_save=lambda: calls.append(1))
    online.find("Banh xeo")
    assert calls == [1]


MEAL = {"meals": [{"idMeal": "52", "strMeal": "Pad Thai", "strInstructions": "Soak the noodles.\r\nFry them.",
                   "strIngredient1": "Rice noodles", "strMeasure1": "200g", "strIngredient2": "", "strMeasure2": " "}]}


def test_mealdb_when_allrecipes_is_blocked(tmp_path):
    def get(url):
        if "allrecipes" in url:
            raise OSError("HTTP Error 403: Forbidden")
        return json.dumps(MEAL)
    r = OnlineRecipes(tmp_path / "r.json", get=get).find("Pad thai")
    assert r["source_name"] == "TheMealDB" and r["source"].endswith("/meal/52")
    assert r["raw_ingredients"] == ["200g Rice noodles"] and r["instructions"] == "Soak the noodles.\nFry them."


def test_nothing_found(tmp_path):
    def get(url):
        return json.dumps({"meals": None}) if "mealdb" in url else "<html></html>"
    assert OnlineRecipes(tmp_path / "r.json", get=get).find("Unknown dish") is None
