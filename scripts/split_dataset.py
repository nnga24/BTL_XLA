import os
import shutil
import random

# đường dẫn dataset four-shapes sau khi giải nén
SOURCE_DIR = "../shapes"
TARGET_DIR = "../datasets/shapes"

CLASSES = ["circle", "square"]   # chỉ lấy 2 lớp này

train_ratio = 0.7
val_ratio = 0.15

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def split_class(class_name):
    src = os.path.join(SOURCE_DIR, class_name)
    files = [f for f in os.listdir(src) if f.lower().endswith(('.jpg','.png','.jpeg'))]
    random.shuffle(files)

    n = len(files)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_files = files[:n_train]
    val_files = files[n_train:n_train+n_val]
    test_files = files[n_train+n_val:]

    print(f"{class_name}: total={n}, train={len(train_files)}, val={len(val_files)}, test={len(test_files)}")

    for part, filelist in zip(["train","val","test"], [train_files, val_files, test_files]):
        out_path = os.path.join(TARGET_DIR, part, class_name)
        ensure_dir(out_path)
        for fname in filelist:
            shutil.copy(os.path.join(src, fname), os.path.join(out_path, fname))

def main():
    for cls in CLASSES:
        split_class(cls)

if __name__ == "__main__":
    main()
