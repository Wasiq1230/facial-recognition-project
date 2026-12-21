from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path("data/lfw_home/lfw_funneled")
OUT = Path("results")
OUT.mkdir(exist_ok=True)

# person name -> number of images
counts = {p.name: len(list(p.glob("*.jpg"))) for p in ROOT.iterdir() if p.is_dir()}
sizes = Counter(Image.open(f).size for f in ROOT.glob("*/*.jpg"))

print("People:", len(counts))
print("Images:", sum(counts.values()))
print("People with 1 image:", sum(c == 1 for c in counts.values()))
print("People with 2+ images:", sum(c >= 2 for c in counts.values()))
print("Image sizes:", dict(sizes))

# Plot 1: class imbalance
plt.figure(figsize=(8, 4))
plt.hist(list(counts.values()), bins=50)
plt.yscale("log")
plt.xlabel("Images per person")
plt.ylabel("Number of people (log)")
plt.title("LFW class imbalance")
plt.tight_layout()
plt.savefig(OUT / "images_per_person.png")
plt.close()

# Plot 2: top 20 people
top = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:20]
names, values = zip(*top)
plt.figure(figsize=(8, 6))
plt.barh(names, values)
plt.gca().invert_yaxis()
plt.xlabel("Images")
plt.title("Top 20 identities")
plt.tight_layout()
plt.savefig(OUT / "top20.png")
plt.close()
