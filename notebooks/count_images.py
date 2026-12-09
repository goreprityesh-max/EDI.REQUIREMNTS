import os

for split in ["train", "val", "test"]:
    print("\n=== " + split.upper() + " ===")
    total = 0
    for c in sorted(os.listdir("data/" + split)):
        n = len(os.listdir("data/" + split + "/" + c))
        total += n
        print(c + ": " + str(n))
    print("TOTAL " + split + ": " + str(total))