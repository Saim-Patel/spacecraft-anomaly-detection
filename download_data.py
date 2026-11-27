import os
import urllib.request
import zipfile

DATA_URL = "https://www.kaggle.com/api/v1/datasets/download/patrickfleith/nasa-anomaly-detection-dataset-smap-msl"
LABELS_URL = "https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv"
DEST_ZIP = "data.zip"
EXTRACT_DIR = "data"


def download_and_extract():
    if not os.path.exists(DEST_ZIP):
        print(f"Downloading {DATA_URL} ...")
        req = urllib.request.Request(DATA_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(DEST_ZIP, "wb") as out:
            out.write(resp.read())
        print("Download complete.")
    else:
        print("Zip file already exists, skipping download.")

    train_dir = os.path.join(EXTRACT_DIR, "train")
    test_dir = os.path.join(EXTRACT_DIR, "test")

    if not (os.path.isdir(train_dir) and os.path.isdir(test_dir) and os.listdir(train_dir)):
        print(f"Extracting {DEST_ZIP} ...")
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
        with zipfile.ZipFile(DEST_ZIP, "r") as zip_ref:
            for name in zip_ref.namelist():
                if not name.endswith(".npy"):
                    continue
                base = os.path.basename(name)
                if not base:
                    continue
                if "/train/" in name or name.startswith("train/"):
                    with open(os.path.join(train_dir, base), "wb") as f:
                        f.write(zip_ref.read(name))
                elif "/test/" in name or name.startswith("test/"):
                    with open(os.path.join(test_dir, base), "wb") as f:
                        f.write(zip_ref.read(name))
        print(f"Extraction complete: {len(os.listdir(train_dir))} train, {len(os.listdir(test_dir))} test files.")
    else:
        print("Telemetry train/test directories already exist.")

    labels_path = os.path.join(EXTRACT_DIR, "labeled_anomalies.csv")
    if not os.path.exists(labels_path):
        print(f"Downloading {LABELS_URL} ...")
        os.makedirs(EXTRACT_DIR, exist_ok=True)
        urllib.request.urlretrieve(LABELS_URL, labels_path)
        print(f"Saved labels to {labels_path}.")
    else:
        print("labeled_anomalies.csv already exists.")


if __name__ == "__main__":
    download_and_extract()
