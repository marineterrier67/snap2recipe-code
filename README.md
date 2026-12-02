# Snap2Recipe: Generating Recipes from Food Images

**Live Gradio demo: https://snap2recipe.onrender.com**

DL course 20261 capstone. Take a photo of a dish and get its name, its ingredients and the cooking instructions.

| Stage | Task | Models | Status |
|---|---|---|---|
| 1 | Dish recognition (Food-101, 101 classes) | CNN from scratch vs ResNet-18/50, EfficientNet-B0 (transfer learning) | ✅ code ready |
| 2 | Ingredient prediction (multi-label) + word2vec ingredient embeddings | stage 1 CNN + linear or word2vec head | ✅ code ready |
| 3 | Recipe generation from photo + (editable) ingredients | LSTM, LSTM + attention, Transformer decoder | ✅ code ready |

## Vietnamese dishes (30VNFoods)

`notebooks/colab_vietnamese.ipynb` runs `scripts/add_vietnamese.py`: it downloads the Kaggle dataset 30VNFoods (`quandang/vietnamese-foods`, 30 dishes, about 25,000 photos) and adds the dishes to the stage 1 model (101 + 29 = 130 dishes, pho is in both). The CNN does not change: its features are computed once and only the last layer is trained (old rows copied, new rows learned, balanced loss). So stages 2 and 3 stay valid without retraining. Saved as `checkpoints/resnet50_vn/best.pt`, with test accuracy for all dishes, Food-101 dishes (before / after) and each Vietnamese dish in `results.json`. The demo and the deploy scripts use it automatically.

`src/snap2recipe/data/vietnamese_recipes.json` holds one recipe per Vietnamese dish: it is shown as the real recipe and its ingredients are proposed when the dish is recognized.

## Add your own dishes (no retraining)

Open the **Add a dish** tab of the Gradio demo: a name, 3 to 10 photos, the ingredients and the recipe. The dish is recognized right away and its recipe is shown when a photo matches.

How it works (`src/snap2recipe/custom_dishes.py`): each photo is described by its Food-101 scores from stage 1 (log-probabilities, centered). The dish is the mean of its photos (a prototype). A new photo is the custom dish when it is closer to the prototype than to any Food-101 dish (cosine similarity). Dishes are saved in `custom_dishes/<dish>/` (in Colab: `Mon Drive/snap2recipe/custom_dishes/`). `scripts/deploy_web.py` and `scripts/deploy_render.py` put them online too.

The demo shows the top 3 dishes.

## v6: the Gradio demo online for free (Render)

v5 runs in the browser; v6 brings back the **Gradio** interface (same as v4) on a free server. Hugging Face asks for PRO to host Gradio, so the app runs on **Render**'s free plan. Its 512 MB of RAM is too small for torch + ResNet-50, so the Gradio app uses the v5 **ONNX int8 models with onnxruntime** (no torch): ~350 MB peak RAM, same results as PyTorch (`tests/test_v6_onnx_app.py`).

- **Put it online:** `notebooks/colab_deploy_render.ipynb`. It runs `scripts/deploy_render.py --upload`, which stores the app in a free public Hugging Face *model* repo (`<user>/snap2recipe-app`) and prints a 6-line Dockerfile. Put that Dockerfile in a GitHub repo and create a free Render *Web Service* from it.
- **Locally without torch:** `python scripts/deploy_render.py --out render_app`, then `pip install -r render_app/requirements.txt` and `python render_app/app.py` (or `docker build -t snap2recipe render_app`).
- `python app/app.py --onnx web_space` also starts the ONNX version from the repo.
- On the free plan the app sleeps when nobody uses it. UptimeRobot (free) keeps it awake.

## v5: free, always-online web demo (runs in the browser)

Hugging Face now asks for a PRO subscription to host Gradio Spaces, so v5 publishes a **static Space** (free for everyone, never sleeps). The three trained models are exported to ONNX with int8 weights and run **in the visitor's browser** with onnxruntime-web: no Python server.

| | v4 (Gradio Space) | v5 (static Space) |
|---|---|---|
| Cost on Hugging Face | PRO subscription | free |
| Where the models run | server CPU | visitor's browser (WebAssembly) |
| Download | ~110 MB float16 | ~50 MB int8 (ResNet-50), cached by the browser after the first visit |
| Sleeps when unused | yes | never |

- **Put it online:** `notebooks/colab_deploy.ipynb` runs `scripts/deploy_web.py --upload`.
- **Try locally:** `python scripts/deploy_web.py --out web_space` then `python -m http.server -d web_space 8000` and open http://localhost:8000.
- Same features as the Gradio demo: top-3 dishes, main protein, editable ingredient list, Transformer recipe, attention map, closest real recipe.
- Files: `src/snap2recipe/web_export.py` (ONNX export + int8), `src/snap2recipe/web/` (page), `tests/test_v5_web.py` (ONNX outputs = PyTorch outputs).

## v4: use the app right away (no training at start-up)

Training happens once (`notebooks/colab_train.ipynb`). After that, the three trained models are packed into **one optimized file** and the demo runs from it:

| | v3 (checkpoints) | v4 (bundle) |
|---|---|---|
| Model files | 3 checkpoints, ~300 MB | 1 file, ~110 MB (float16, stage 1 CNN stored once and shared with stage 3) |
| CNN passes per photo | 3 | 2 (stage 3 reuses the stage 1 feature map) |
| Start-up | Colab + Drive + checkpoints | a few seconds, no dataset, no GPU |
| Where | Colab session (stops with it) | Hugging Face Space: fixed web address, always online (free CPU) |

- **Put it online:** `notebooks/colab_deploy.ipynb` runs `scripts/export_bundle.py` and `scripts/deploy_space.py --upload`.
- **On your PC:** copy `snap2recipe_v4.pt` and `recipes_index.json.gz` (saved by the notebook in `Mon Drive/snap2recipe/v4/`) into `models/`, then `python app/app.py` (the bundle is used automatically). Works on CPU.
- **By hand:**
  ```bash
  python scripts/export_bundle.py --out models/snap2recipe_v4.pt    # uses checkpoints/resnet50, ingr_w2v, recipe_transformer
  python scripts/deploy_space.py --out space --upload --space-id <user>/snap2recipe --token hf_...
  ```

## Project layout

```
src/snap2recipe/
  data/food101.py        Food-101 loaders, train/val split, augmentation levels (none/basic/strong)
  data/recipes.py        Epicurious recipes: ingredient-line cleaning, label vocabulary, image dataset
  models/classifier.py   SimpleCNN, ResNet, EfficientNet behind one FoodClassifier class
  models/ingredients.py  multi-label ingredient model (linear head or word2vec head)
  models/word2vec.py     skip-gram with negative sampling, in PyTorch
  engine.py              training/eval loops: top-1/top-5 (stage 1), precision/recall/F1 (stage 2)
  data/text.py           word tokenizer for the instructions
  models/recipe.py       stage 3 encoder (image regions + ingredients) and the 3 decoders
  metrics.py             corpus BLEU
  retrieval.py           closest real recipe (IDF-weighted ingredient overlap + dish name)
  inference.py           DishPredictor, IngredientPredictor, RecipePredictor used by the demo
  utils.py               seed, device, EarlyStopping
scripts/
  train_classifier.py    stage 1 training (all options on the command line)
  plot_history.py        loss/accuracy curves for the report
  prepare_recipes.py     stage 2 data: download + clean the Epicurious dataset
  train_word2vec.py      stage 2 ingredient embeddings (+ nearest neighbours, PCA plot)
  train_ingredients.py   stage 2 training
  train_recipes.py       stage 3 training (perplexity, BLEU, generated samples)
notebooks/colab_train.ipynb   all training steps on a free Colab GPU (run once, models saved to Drive)
notebooks/colab_demo.ipynb    starts the demo from the saved models
notebooks/colab_deploy.ipynb  v5: builds the browser demo and publishes the free static Hugging Face Space
scripts/export_bundle.py      v4: one optimized file with the three models
scripts/deploy_space.py       v4: builds (and uploads) the Hugging Face Space folder
src/snap2recipe/bundle.py     v4 bundle export / loading
scripts/deploy_web.py         v5: builds (and uploads) the free static browser Space
src/snap2recipe/web_export.py v5 ONNX export (int8) for the browser
src/snap2recipe/web/          v5 web page (index.html, app.js, style.css)
notebooks/colab_deploy_render.ipynb  v6: Gradio app on Render (free)
scripts/deploy_render.py      v6: builds the light Gradio app folder (ONNX, no torch) and uploads it
src/snap2recipe/onnx_predictors.py  v6 predictors on onnxruntime (same interface as inference.py)
src/snap2recipe/data/ingredient_names.py  ingredient name rules (pure Python)
scripts/add_vietnamese.py     adds the 30 Vietnamese dishes to the stage 1 model
notebooks/colab_vietnamese.ipynb  runs it on Colab
src/snap2recipe/data/vietnamese.py  30VNFoods loader + recipes
src/snap2recipe/custom_dishes.py  your own dishes (photos + recipe), recognized without retraining
src/snap2recipe/demo.py       the Gradio app (shared by app/app.py and the Space)
app/app.py               Gradio demo
tests/                   CPU smoke tests (no download needed)
Dockerfile
```

Every classifier exposes `forward_features(x)` returning the spatial feature map `(B, C, 7, 7)`. Stages 2 and 3 will reuse the trained backbone through it as the image encoder, and the attention decoder will attend over those 7x7 regions.

## Setup

Linux / macOS:
```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q          # checks the code on fake data (CPU)
```

Windows PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

Training needs a GPU, so it runs on Colab with `notebooks/colab_train.ipynb`. The models are saved to Google Drive, and `notebooks/colab_demo.ipynb` starts the demo from them.

## Stage 1: training

Food-101 (~5 GB) is downloaded to `data/` automatically on the first run. 10% of the official train split is held out for validation; the official test split is only used once, on the best checkpoint.

```bash
# 1. baseline CNN from scratch
python scripts/train_classifier.py --model simplecnn --epochs 30 --lr 1e-3 --run-name scratch

# 2. transfer learning: 2 epochs with the backbone frozen, then fine-tune all layers
python scripts/train_classifier.py --model resnet50 --epochs 10 --freeze-epochs 2 --amp --run-name resnet50
python scripts/train_classifier.py --model efficientnet_b0 --epochs 10 --freeze-epochs 2 --amp --run-name effnet_b0

# small experiment on a subset
python scripts/train_classifier.py --model resnet18 --max-train-samples 10000 --epochs 5 --run-name quick

# curves for the report
python scripts/plot_history.py checkpoints/scratch checkpoints/resnet50 checkpoints/effnet_b0 --out reports/stage1.png
```

Each run writes `checkpoints/<run-name>/best.pt`, `history.json` (per-epoch metrics) and `results.json` (test top-1/top-5).

Options worth comparing in the report (one flag each): `--augment none|basic|strong`, `--optimizer sgd|adam|adamw`, `--scheduler none|step|cosine|onecycle`, `--dropout`, `--label-smoothing`, `--patience` (early stopping), `--freeze-epochs`, `--no-pretrained`. Run `python scripts/train_classifier.py -h` for the full list.

## Stage 2: ingredients

```bash
# 1. data: downloads the Kaggle dataset (~250 MB), cleans ingredient lines ("2 Tbsp. finely chopped
#    fresh parsley" -> "parsley"), keeps the 300 most frequent ingredients, splits 80/10/10
python scripts/prepare_recipes.py --download

# 2. word2vec ingredient embeddings: prints nearest neighbours and saves a PCA plot for the report
python scripts/train_word2vec.py --corpus ingredients --run-name w2v_ingredients
python scripts/train_word2vec.py --corpus instructions --run-name w2v_instructions

# 3. ingredient model, starting from the stage 1 classifier; compare the two heads in the report
python scripts/train_ingredients.py --init-from checkpoints/resnet50/best.pt --run-name ingr_linear
python scripts/train_ingredients.py --init-from checkpoints/resnet50/best.pt \
    --word2vec checkpoints/w2v_ingredients/embeddings.pt --run-name ingr_w2v
```

Meat cuts are merged into one label per meat ("chicken thigh", "whole chicken" -> "chicken"; "ground beef" -> "beef"; "chicken broth" stays separate), which makes the meat type much easier to learn; use `--keep-cuts` to compare. The demo also shows the **main protein** (chicken, turkey, duck, beef, pork, lamb, fish, seafood, or none), scored as the most likely ingredient of each family.

The word2vec head projects the image features into the embedding space and scores each ingredient by its (normalised) embedding, so ingredients that appear together in recipes share information. The decision threshold is tuned on the validation set for the best micro F1, saved in the checkpoint and reused for the test set and the demo. `results.json` holds test precision, recall, micro F1 and per-recipe F1.

## Stage 3: recipe generation

```bash
python scripts/train_recipes.py --decoder transformer --init-from checkpoints/resnet50/best.pt \
    --word2vec checkpoints/w2v_ingredients/embeddings.pt --run-name recipe_transformer
python scripts/train_recipes.py --decoder lstm_attn --init-from checkpoints/resnet50/best.pt --run-name recipe_lstm_attn
python scripts/train_recipes.py --decoder lstm --init-from checkpoints/resnet50/best.pt --run-name recipe_lstm
```

The encoder turns the photo into 7x7 = 49 region vectors (frozen stage 1 CNN) and each ingredient into an embedding (optionally initialised from word2vec); the decoder reads both. `lstm` only gets their mean as its initial state (Show and Tell), `lstm_attn` attends over them at each word (Show, Attend and Tell), `transformer` uses cross-attention. Training uses the true ingredients (teacher forcing on the ingredients, as in Inverse Cooking); the demo uses the predicted ingredients after the user's edits. Decoding is greedy with repeated-trigram blocking, or sampling with the demo's "more creative" box. Each run writes test perplexity and BLEU-1..4 to `results.json`, and 20 generated vs. real recipes to `samples.json`.

## Demo

```bash
python app/app.py          # newest checkpoints/*/best.pt, */ingredients.pt and */recipe.pt
python app/app.py --classifier checkpoints/resnet50/best.pt --ingredients checkpoints/ingr_w2v/ingredients.pt \
    --recipe checkpoints/recipe_transformer/recipe.pt --share
```

Then open http://localhost:7860. Upload a photo: you get the dish, the main protein and an editable ingredient list (click x to remove, type to add). The recipe is generated from the photo and that list, with the attention map and the closest real recipe from the dataset (with quantities). Photos in `app/examples/` are shown as clickable examples.

## Docker

```bash
docker build -t snap2recipe .
docker run -p 7860:7860 -v $(pwd)/checkpoints:/app/checkpoints snap2recipe

# training inside the container (GPU build)
docker build -t snap2recipe --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu121 .
docker run --gpus all -v $(pwd)/data:/app/data -v $(pwd)/checkpoints:/app/checkpoints \
  snap2recipe python scripts/train_classifier.py --model resnet50 --amp
```

## References

Salvador et al., *Inverse Cooking: Recipe Generation from Food Images*, CVPR 2019 · Bossard et al., *Food-101*, ECCV 2014 · He et al., *ResNet*, CVPR 2016 · Xu et al., *Show, Attend and Tell*, ICML 2015 · Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.
