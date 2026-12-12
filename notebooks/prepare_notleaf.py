import os, random, shutil
from PIL import Image

RAW = "data/raw/PlantVillage"
OUT = "data"
KEEP = ("Tomato", "Potato")
OWN = "data/own_notleaf"
random.seed(42)

def dst_dir(part):
    d = os.path.join(OUT, part, "Not_a_leaf")
    os.makedirs(d, exist_ok=True)
    return d

# 1) Other crops and the "background" folder from PlantVillage
for c in os.listdir(os.path.join(RAW, "train")):
    if c.startswith(KEEP):
        continue
    src = os.path.join(RAW, "train", c)
    files = os.listdir(src)
    random.shuffle(files)
    for f in files[:40]:
        shutil.copy2(os.path.join(src, f), os.path.join(dst_dir("train"), c + "_" + f))

for c in os.listdir(os.path.join(RAW, "val")):
    if c.startswith(KEEP):
        continue
    src = os.path.join(RAW, "val", c)
    files = os.listdir(src)
    random.shuffle(files)
    for f in files[:6]:
        shutil.copy2(os.path.join(src, f), os.path.join(dst_dir("val"), c + "_" + f))
    for f in files[6:12]:
        shutil.copy2(os.path.join(src, f), os.path.join(dst_dir("test"), c + "_" + f))

# 2) Our own phone photos (resized so the zip stays small)
if os.path.isdir(OWN):
    files = [f for f in os.listdir(OWN) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    random.shuffle(files)
    n = len(files)
    a, b = int(n * 0.7), int(n * 0.85)
    for part, subset in (("train", files[:a]), ("val", files[a:b]), ("test", files[b:])):
        for f in subset:
            img = Image.open(os.path.join(OWN, f)).convert("RGB")
            img.thumbnail((640, 640))
            img.save(os.path.join(dst_dir(part), "own_" + os.path.splitext(f)[0] + ".jpg"))
    print("Own photos used:", n)
else:
    print("No data/own_notleaf folder found, only dataset images were used.")

print("Done!")