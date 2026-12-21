import json
import random
from pathlib import Path

ROOT = Path("data/lfw_home/lfw_funneled")
random.seed(42)  # same split every run

people = sorted(p.name for p in ROOT.iterdir() if p.is_dir())
multi = [n for n in people if len(list((ROOT / n).glob("*.jpg"))) >= 2]
single = sorted(set(people) - set(multi))

split = {"train": [], "val": [], "test": []}
# split each group 70/15/15, so every split has people with 2+ images
for group in (multi, single):
    random.shuffle(group)
    a, b = int(0.70 * len(group)), int(0.85 * len(group))
    split["train"] += group[:a]
    split["val"] += group[a:b]
    split["test"] += group[b:]

# no person may appear in two splits
assert not set(split["train"]) & set(split["val"])
assert not set(split["train"]) & set(split["test"])
assert not set(split["val"]) & set(split["test"])

Path("results").mkdir(exist_ok=True)
Path("results/split.json").write_text(json.dumps(split, indent=2))
for k, v in split.items():
    print(k, len(v), "people")
