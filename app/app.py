"""Start the Gradio demo.

  python app/app.py                                 # newest checkpoints
  python app/app.py --bundle models/snap2recipe_v4.pt
  python app/app.py --onnx web_space
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from snap2recipe.demo import main  # noqa: E402

if __name__ == "__main__":
    main(root=ROOT)
