"""Download the Bank Account Fraud dataset (Base variant), check it and split it by month.

Licence: CC BY-NC-SA 4.0, by Jesus et al. (NeurIPS 2022). It is not included in this repository.
"""
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fraudops.data import RAW, prepare

URL = "https://www.kaggle.com/api/v1/datasets/download/sgpjesus/bank-account-fraud-dataset-neurips-2022/Base.csv"
SHA256 = "7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809"

if __name__ == "__main__":
    if not RAW.exists():
        print("downloading about 86 MB")
        with urllib.request.urlopen(URL, timeout=60) as r:
            data = zipfile.ZipFile(io.BytesIO(r.read())).read("Base.csv")
        RAW.parent.mkdir(parents=True, exist_ok=True)
        RAW.write_bytes(data)
    if hashlib.sha256(RAW.read_bytes()).hexdigest() != SHA256:
        sys.exit(f"{RAW} is not the expected file; delete it and try again")
    prepare()
    print("ready: data/monthly/0.parquet to 7.parquet")
