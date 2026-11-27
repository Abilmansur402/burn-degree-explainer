"""Download the trained ensemble weights from the GitHub release into models/ensemble/.

  python scripts/download_weights.py
"""
import sys
import urllib.request
from pathlib import Path

REPO = "Abilmansur402/burn-degree-explainer"
TAG = "v1.0"
FILES = ["m0.pt", "m1.pt", "m2.pt", "reference.npz"]
OUT = Path(__file__).resolve().parent.parent / "models" / "ensemble"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dst = OUT / name
        if dst.exists():
            print("already there:", dst)
            continue
        url = f"https://github.com/{REPO}/releases/download/{TAG}/{name}"
        print("downloading", url, flush=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dst)
    print("done:", OUT)


if __name__ == "__main__":
    sys.exit(main())
