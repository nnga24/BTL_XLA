# scripts/check_duplicates.py
import os, hashlib
from pathlib import Path
base = Path("datasets/digits")
hash_map = {}
dups = []
for p in base.rglob("*.*"):
    if p.suffix.lower() not in [".png",".jpg",".jpeg"]: continue
    h = hashlib.sha1(p.read_bytes()).hexdigest()
    if h in hash_map:
        dups.append((p, hash_map[h]))
    else:
        hash_map[h] = p
print("Found duplicates:", len(dups))
for a,b in dups[:20]:
    print(a,b)
