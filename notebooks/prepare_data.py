import os, random, shutil

RAW = "data/raw/PlantVillage"
OUT = "data"
KEEP = ("Tomato", "Potato")
random.seed(42)

def copy_files(files, src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for f in files:
        shutil.copy2(os.path.join(src_dir, f), os.path.join(dst_dir, f))

# Training photos: copy only tomato and potato classes
for c in os.listdir(os.path.join(RAW, "train")):
    if c.startswith(KEEP):
        src = os.path.join(RAW, "train", c)
        copy_files(os.listdir(src), src, os.path.join(OUT, "train", c))
        print("train:", c)

# Original val folder: half becomes val, half becomes test
for c in os.listdir(os.path.join(RAW, "val")):
    if c.startswith(KEEP):
        src = os.path.join(RAW, "val", c)
        files = os.listdir(src)
        random.shuffle(files)
        half = len(files) // 2
        copy_files(files[:half], src, os.path.join(OUT, "val", c))
        copy_files(files[half:], src, os.path.join(OUT, "test", c))
        print("val/test:", c)

print("Done!")