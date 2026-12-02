"""Keep the added dishes and recipes in the Hugging Face repo of the app, so they are never lost."""
import json
import os
import shutil
import tempfile
import threading
from pathlib import Path

FOLDER = "custom_dishes"


def repo_from_env(root="."):
    """Repo id from SNAP2RECIPE_REPO or from the hf_repo.txt file written by deploy_render.py."""
    repo = os.environ.get("SNAP2RECIPE_REPO")
    path = Path(root) / "hf_repo.txt"
    if not repo and path.exists():
        repo = path.read_text().strip()
    return repo or None


def merge_folders(src, dst):
    """Copy the dishes of src into dst; the recipes found online are merged."""
    src, dst = Path(src), Path(dst)
    if not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.name == "online_recipes.json" and target.exists():
            mine = {r["title"].lower(): r for r in json.loads(target.read_text(encoding="utf-8"))}
            for r in json.loads(item.read_text(encoding="utf-8")):
                mine.setdefault(r["title"].lower(), r)
            target.write_text(json.dumps(list(mine.values()), ensure_ascii=False, indent=1), encoding="utf-8")
        elif item.is_dir() and not target.exists():
            shutil.copytree(item, target)
        elif item.is_file() and not target.exists():
            shutil.copy(item, target)


def pull(repo_id, folder, token=None):
    """Download the saved dishes and recipes and merge them into the local folder."""
    from huggingface_hub import snapshot_download
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_download(repo_id, local_dir=tmp, allow_patterns=[f"{FOLDER}/**"], token=token)
        merge_folders(Path(tmp) / FOLDER, folder)


class CloudSync:
    def __init__(self, repo_id, folder, token):
        self.repo_id, self.folder, self.token = repo_id, Path(folder), token
        self.lock = threading.Lock()

    @classmethod
    def from_env(cls, folder, root="."):
        """Only active when the app has a repo id and a token (HF_TOKEN) with write access."""
        repo, token = repo_from_env(root), os.environ.get("HF_TOKEN")
        return cls(repo, folder, token) if repo and token else None

    def pull(self):
        try:
            pull(self.repo_id, self.folder, self.token)
            print(f"loaded saved dishes from {self.repo_id}")
        except Exception as err:
            print(f"could not load saved dishes: {err}")

    def push(self):
        """Upload the folder in the background, so the page stays fast."""
        threading.Thread(target=self._push, daemon=True).start()

    def _push(self):
        from huggingface_hub import HfApi
        with self.lock:
            try:
                HfApi(token=self.token).upload_folder(
                    folder_path=str(self.folder), path_in_repo=FOLDER, repo_id=self.repo_id,
                    commit_message="Save added dishes and recipes", delete_patterns=["**"])
            except Exception as err:
                print(f"could not save to {self.repo_id}: {err}")
