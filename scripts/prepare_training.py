from pathlib import Path
import random
import shutil

source = Path("data/raw/caltech/101_ObjectCategories")
target = Path("data/raw/training")

target.mkdir(parents=True, exist_ok=True)
rng = random.Random(42)
count = 0

for folder in sorted(source.iterdir()):
    if not folder.is_dir() or folder.name == "BACKGROUND_Google":
        continue

    images = sorted(folder.glob("*.jpg"))

    for image in rng.sample(images, min(20, len(images))):
        count += 1
        shutil.copy2(image, target / f"{count:06d}.jpg")

print("Training images:", count)