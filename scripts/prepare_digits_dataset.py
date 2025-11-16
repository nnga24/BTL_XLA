
import os, shutil, random
from pathlib import Path
import numpy as np
from tensorflow.keras.datasets import mnist
from PIL import Image

random.seed(42)

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "datasets" / "digits"
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = [str(i) for i in range(10)]
for p in ["train","val","test"]:
    for c in CLASSES:
        (OUT / p / c).mkdir(parents=True, exist_ok=True)

# Config
JC_DIR = PROJECT / "data" / "jcprogjava_digits"
USE_MNIST = True
USE_JC = True
USE_KAGGLE = False

# helper
def copy_images_from_folder(src_folder, dest_root, max_per_class=None):
    src = Path(src_folder)
    if not src.exists():
        print("Missing:", src); return
    for cls in CLASSES:
        cls_src = src / cls
        if not cls_src.exists():
            files = list(src.glob(f"*{cls}*.png"))
        else:
            files = list(cls_src.glob("*.png")) + list(cls_src.glob("*.jpg")) + list(cls_src.glob("*.jpeg"))
        random.shuffle(files)
        n = len(files)
        if n==0: continue
        n_train = int(n*0.7); n_val = int(n*0.15)
        train = files[:n_train]; val = files[n_train:n_train+n_val]; test = files[n_train+n_val:]
        for f in train:
            shutil.copy(f, dest_root/"train"/cls/f.name)
        for f in val:
            shutil.copy(f, dest_root/"val"/cls/f.name)
        for f in test:
            shutil.copy(f, dest_root/"test"/cls/f.name)
        print(f"Copied {cls}: train={len(train)} val={len(val)} test={len(test)} from {src}")

# add MNIST built-in
if USE_MNIST:
    print("Adding MNIST built-in ...")
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    # combine train+test then split to train/val/test
    X = np.concatenate([x_train, x_test], axis=0)
    Y = np.concatenate([y_train, y_test], axis=0)
    # create small randomized split (70/15/15)
    N = len(X)
    idx = list(range(N))
    random.shuffle(idx)
    n_train = int(N*0.7); n_val = int(N*0.15)
    tr_idx = idx[:n_train]; v_idx = idx[n_train:n_train+n_val]; te_idx = idx[n_train+n_val:]
    def save_subset(indices, part):
        for i in indices:
            img = Image.fromarray(X[i])
            lab = str(int(Y[i]))
            fname = f"mnist_{i}.png"
            img.convert("L").save(OUT/part/lab/fname)
    save_subset(tr_idx, "train"); save_subset(v_idx, "val"); save_subset(te_idx, "test")
    print("MNIST saved.")

# 2) add JC-ProgJava folder
if USE_JC and JC_DIR.exists():
    print("Copying JC-ProgJava dataset ...")
    copy_images_from_folder(JC_DIR, OUT)

# 3) add Kaggle folder
if USE_KAGGLE and KAGGLE_DIR.exists():
    print("Copying Kaggle dataset ...")
    copy_images_from_folder(KAGGLE_DIR, OUT)

print("Done prepare dataset. Check folder:", OUT)
