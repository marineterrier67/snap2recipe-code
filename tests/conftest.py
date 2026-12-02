"""Small fake copy of the Epicurious dataset for the tests."""
import random

import pandas as pd
import pytest
from PIL import Image

# photo colour -> ingredients, so the models can learn something
FAKE_DISHES = {
    (200, 30, 30): ["3 medium tomatoes, chopped", "2 garlic cloves, finely grated", "Fresh basil leaves",
                    "3 Tbsp. extra-virgin olive oil"],
    (240, 220, 60): ["4 large eggs", "1 cup unsalted butter (2 sticks)", "2 cups all-purpose flour",
                     "½ cup (packed) light brown sugar"],
    (60, 160, 60): ["1 lb. boneless, skinless chicken thighs", "2 Tbsp. soy sauce", "2 garlic cloves",
                    "1 cup cooked rice"],
}

FAKE_INSTRUCTIONS = {
    (200, 30, 30): "Chop the tomatoes and the garlic. Cook them in olive oil for 10 minutes, then add the basil.",
    (240, 220, 60): "Preheat oven to 350°F. Whisk the eggs with the sugar, add the butter and flour. Bake 25 minutes.",
    (60, 160, 60): "Cut the chicken into pieces. Stir-fry with garlic and soy sauce. Serve over rice.",
}


@pytest.fixture(scope="session")
def fake_kaggle(tmp_path_factory):
    root = tmp_path_factory.mktemp("kaggle")
    images = root / "Food Images"
    images.mkdir()
    rng = random.Random(0)
    rows = []
    for i in range(60):
        colour, lines = rng.choice(list(FAKE_DISHES.items()))
        noisy = tuple(min(255, max(0, c + rng.randint(-20, 20))) for c in colour)
        Image.new("RGB", (80, 80), noisy).save(images / f"dish-{i}.jpg")
        rows.append({"Title": f"Dish {i}", "Ingredients": str(lines), "Instructions": FAKE_INSTRUCTIONS[colour],
                     "Image_Name": f"dish-{i}", "Cleaned_Ingredients": str(lines)})
    pd.DataFrame(rows).to_csv(root / "recipes.csv")
    return root
