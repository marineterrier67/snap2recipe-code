# Snap2Recipe: Generating Recipes from Food Images

**Try the app: https://snap2recipe.onrender.com**

Snap2Recipe turns a photo of a dish into a full recipe. Upload a picture and the app recognizes the dish, predicts its ingredients and writes the cooking instructions. You can remove or add ingredients before generating the recipe. The app also shows where the model looked in the photo and the closest real recipe from the dataset.

This is our capstone project for the Deep Learning course (20261).

## How it works

The system has three deep learning stages that share the same image encoder.

| Stage | Task | Models |
|---|---|---|
| 1 | Dish recognition (130 dishes) | CNN from scratch, ResNet-18/50, EfficientNet-B0 (transfer learning) |
| 2 | Ingredient prediction (multi-label) | stage 1 CNN + linear head or word2vec head |
| 3 | Recipe generation from the photo and the ingredients | LSTM, LSTM + attention, Transformer decoder |

1. **Dish recognition:** a ResNet-50 fine-tuned on Food-101 classifies the photo. We then added the 30 Vietnamese dishes of the 30VNFoods dataset by training only the last layer, so the model knows 130 dishes (pho is in both datasets) and stages 2 and 3 stay unchanged.
2. **Ingredient prediction:** a multi-label model built on the same CNN predicts the ingredients and the main protein (chicken, beef, pork, fish...). Ingredient embeddings learned with word2vec help the model share information between ingredients that often appear together.
3. **Recipe generation:** the photo is split into 7x7 image regions. The decoder reads these regions and the ingredient list and writes the instructions word by word. We compare an LSTM, an LSTM with attention and a Transformer. The Transformer is used in the app.

When our database has no recipe for the predicted dish, the app looks for one online (**Allrecipes**, then **TheMealDB**) and saves it in the Hugging Face repo of the app, so the recipe database grows each time the app is used and nothing is lost when the server restarts. If the model is not sure, or if the user thinks the dish name is wrong, they can type the right name and the app finds its recipe.

Users can also add their own dishes in the **Add a dish** tab (a name, a few photos and a recipe). The new dish is recognized right away, without retraining.

## Results (dish recognition)

| Test set | Accuracy |
|---|---|
| All 130 dishes | 83.2% |
| Food-101 dishes | 85.7% |
| Vietnamese dishes | 80.7% |

## Datasets

- **Food-101:** 101 dishes, 101,000 photos (Bossard et al., 2014).
- **30VNFoods:** 30 Vietnamese dishes, about 25,000 photos (Kaggle: `quandang/vietnamese-foods`).
- **Epicurious recipes with images:** ingredients and instructions for stages 2 and 3 (Kaggle).

## Project structure

```
src/snap2recipe/   models, data loading, training loops, predictors and the Gradio app
scripts/           training, evaluation and deployment scripts
notebooks/         Google Colab notebooks (training, Vietnamese dishes, demo, deployment)
app/app.py         starts the Gradio demo
tests/             small tests on fake data (CPU)
Dockerfile         Docker image for training and for the demo
```

## Run it

**On Google Colab:** `notebooks/colab_train.ipynb` trains the three stages, `notebooks/colab_vietnamese.ipynb` adds the Vietnamese dishes and `notebooks/colab_demo.ipynb` starts the demo. The trained models are saved in Google Drive.

**On your computer:**
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
python app/app.py
```

**With Docker:**
```bash
docker build -t snap2recipe .
docker run -p 7860:7860 -v $(pwd)/checkpoints:/app/checkpoints snap2recipe
```
Then open http://localhost:7860.

**Training commands:**
```bash
python scripts/train_classifier.py --model resnet50 --epochs 10 --freeze-epochs 2 --amp --run-name resnet50
python scripts/add_vietnamese.py --download --classifier checkpoints/resnet50/best.pt --run-name resnet50_vn
python scripts/prepare_recipes.py --download
python scripts/train_word2vec.py --corpus ingredients --run-name w2v_ingredients
python scripts/train_ingredients.py --init-from checkpoints/resnet50/best.pt \
    --word2vec checkpoints/w2v_ingredients/embeddings.pt --run-name ingr_w2v
python scripts/train_recipes.py --decoder transformer --init-from checkpoints/resnet50/best.pt \
    --word2vec checkpoints/w2v_ingredients/embeddings.pt --run-name recipe_transformer
```
Each run saves its model and its metrics in `checkpoints/<run-name>/`.

## References

Salvador et al., *Inverse Cooking: Recipe Generation from Food Images*, CVPR 2019 · Bossard et al., *Food-101*, ECCV 2014 · He et al., *ResNet*, CVPR 2016 · Mikolov et al., *word2vec*, 2013 · Xu et al., *Show, Attend and Tell*, ICML 2015 · Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.
