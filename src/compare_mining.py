import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path("results")
MODES = [("easy", "Easy"), ("semi", "Semi-hard"), ("hard", "Hard")]

histories = {k: json.loads((OUT / f"history_{k}.json").read_text()) for k, _ in MODES}
tests = {k: json.loads((OUT / f"test_{k}.json").read_text()) for k, _ in MODES}

fig, ax = plt.subplots(1, 3, figsize=(14, 4))

for k, label in MODES:
    ax[0].plot(histories[k]["val"], label=label)
    ax[1].plot(histories[k]["acc"], label=label)

ax[0].set_title("Validation triplet loss")
ax[0].set_xlabel("Epoch")
ax[0].legend()

ax[1].set_title("Validation verification accuracy")
ax[1].set_xlabel("Epoch")
ax[1].legend()

labels = [label for _, label in MODES]
x = np.arange(len(labels))
w = 0.25
ax[2].bar(x - w, [tests[k]["verification_acc"] for k, _ in MODES], w, label="Verif acc")
ax[2].bar(x, [tests[k]["auc"] for k, _ in MODES], w, label="ROC AUC")
ax[2].bar(x + w, [tests[k]["rank1"] for k, _ in MODES], w, label="Rank-1 ID")
ax[2].set_xticks(x, labels)
ax[2].set_ylim(0, 1.05)
ax[2].set_title("Test metrics (--gallery 2)")
ax[2].legend()

plt.tight_layout()
plt.savefig(OUT / "mining_comparison.png", dpi=150)
print("Saved results/mining_comparison.png")