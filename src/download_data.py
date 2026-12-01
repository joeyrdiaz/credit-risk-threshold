"""Download the Lending Club accepted loans file.

Default source: a public, no auth Hugging Face mirror (CC0 1.0) of the Kaggle dataset
"All Lending Club loan data" (wordsforthewise/lending-club). The SHA256 is checked.
Optional source: Kaggle itself, which needs KAGGLE_USERNAME and KAGGLE_KEY in the environment.
"""
import argparse
import hashlib
import os
import subprocess
import sys
import urllib.request

from src import config as C


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def from_hf():
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not C.RAW_FILE.exists():
        print(f"downloading {C.HF_URL} (about 1.7 GB)")
        urllib.request.urlretrieve(C.HF_URL, C.RAW_FILE)
    digest = sha256(C.RAW_FILE)
    if digest != C.HF_SHA256:
        sys.exit(f"checksum mismatch: {digest}")
    print(f"ok {C.RAW_FILE} sha256={digest}")


def from_kaggle():
    if not (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")):
        sys.exit("Set KAGGLE_USERNAME and KAGGLE_KEY (see .env.example) or use --source hf")
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", "-d", C.KAGGLE_DATASET, "-p", str(C.RAW_DIR), "--unzip"], check=True)
    gz = C.RAW_DIR / "accepted_2007_to_2018Q4.csv.gz"
    if gz.exists() and not C.RAW_FILE.exists():
        import gzip
        import shutil
        with gzip.open(gz, "rb") as f_in, open(C.RAW_FILE, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
    print("ok", C.RAW_FILE)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["hf", "kaggle"], default="hf")
    a = ap.parse_args()
    from_hf() if a.source == "hf" else from_kaggle()
