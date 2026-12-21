import argparse
import json
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, roc_curve

from common import to_tensor
from model import EmbeddingNet

FACES = Path("data/faces")
OUT = Path("results")
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(path):
    ck = torch.load(path, map_location=device)
    model = EmbeddingNet(ck["dim"]).to(device)
    model.load_state_dict(ck["weights"])
    model.eval()
    return model, ck


@torch.no_grad()
def embed(model, files):
    out = []
    for i in range(0, len(files), 128):
        batch = [to_tensor(cv2.imread(str(f))) for f in files[i:i + 128]]
        out.append(model(torch.stack(batch).to(device)).cpu())
    return torch.cat(out).numpy()


def show_pairs(pairs, title, path):
    # pairs: list of (file_a, file_b, distance)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (a, b, d) in zip(axes.flat, pairs):
        img = np.hstack([cv2.imread(str(a)), cv2.imread(str(b))])
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"d = {d:.2f}", fontsize=10)
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/semi.pt")
    ap.add_argument("--pairs", type=int, default=3000)
    ap.add_argument("--gallery", type=int, default=1, help="enrolled images per person")
    args = ap.parse_args()

    model, ck = load_model(args.model)
    tag = Path(args.model).stem
    th = ck["threshold"]  # chosen on the validation set, not on test
    print(f"Model: {args.model} | threshold (from val): {th:.3f}")

    split = json.loads(Path("results/split.json").read_text())
    people, val_people = split["test"], split["val"]
    files = {n: sorted((FACES / n).glob("*.jpg")) for n in people + val_people}
    multi = [n for n in people if len(files[n]) >= 2]

    all_files = [f for n in people + val_people for f in files[n]]
    emb = dict(zip(all_files, embed(model, all_files)))
    dist = lambda a, b: float(np.linalg.norm(emb[a] - emb[b]))

    # ---------- 1. Verification: same person or not ----------
    rng = random.Random(0)
    pairs = []  # (file_a, file_b, label)
    for _ in range(args.pairs):
        a, b = rng.sample(files[rng.choice(multi)], 2)
        pairs.append((a, b, 1))
        p, q = rng.sample(people, 2)
        pairs.append((rng.choice(files[p]), rng.choice(files[q]), 0))
    d = np.array([dist(a, b) for a, b, _ in pairs])
    y = np.array([l for _, _, l in pairs])

    auc = roc_auc_score(y, -d)
    fpr, tpr, _ = roc_curve(y, -d)
    acc = ((d < th) == (y == 1)).mean()
    print(f"[Verification] accuracy {acc:.3f} | AUC {auc:.3f}")

    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curve (test identities)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f"roc_{tag}.png")
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.hist(d[y == 1], bins=50, alpha=0.6, label="same person")
    plt.hist(d[y == 0], bins=50, alpha=0.6, label="different people")
    plt.axvline(th, color="k", linestyle="--", label=f"threshold {th:.2f}")
    plt.xlabel("Embedding distance")
    plt.legend()
    plt.title("Distance histogram")
    plt.tight_layout()
    plt.savefig(OUT / f"hist_{tag}.png")
    plt.close()

    # correct / wrong examples
    items = [(a, b, dd, l) for (a, b, l), dd in zip(pairs, d)]
    ok_same = [(a, b, dd) for a, b, dd, l in items if l == 1 and dd < th][:4]
    ok_diff = [(a, b, dd) for a, b, dd, l in items if l == 0 and dd >= th][:4]
    bad_same = [(a, b, dd) for a, b, dd, l in items if l == 1 and dd >= th][:4]
    bad_diff = [(a, b, dd) for a, b, dd, l in items if l == 0 and dd < th][:4]
    show_pairs(ok_same + ok_diff, "Correct: top = same person, bottom = different", OUT / f"correct_{tag}.png")
    show_pairs(bad_same + bad_diff, "Wrong: top = same person (rejected), bottom = different (accepted)", OUT / f"wrong_{tag}.png")

    # ---------- 2. Identification with a gallery and "Unknown" ----------
    def probe_setup(names):
        g = args.gallery
        known = [n for n in names if len(files[n]) > g]
        strangers = [n for n in names if len(files[n]) == 1]
        G = np.stack([np.mean([emb[f] for f in files[n][:g]], axis=0) for n in known])
        G /= np.linalg.norm(G, axis=1, keepdims=True)  # class centroid of the enrolled images
        probes = [(f, n) for n in known for f in files[n][g:]]
        probes += [(files[n][0], "Unknown") for n in strangers]
        P = np.stack([emb[f] for f, _ in probes])
        D = cdist(P, G)
        truth = np.array([t for _, t in probes])
        return known, truth, D.argmin(1), D.min(1)

    def open_set(known, truth, nearest, dmin, t):
        is_known = truth != "Unknown"
        right = (np.array(known)[nearest] == truth) & (dmin <= t)
        return right[is_known].mean(), (dmin > t)[~is_known].mean()

    # the identification threshold is chosen on VAL people, then used on TEST people
    v = probe_setup(val_people)
    id_th = max(np.linspace(0.2, 1.6, 141), key=lambda t: sum(open_set(*v, t)))
    known, truth, nearest, dmin = probe_setup(people)
    is_known = truth != "Unknown"
    rank1 = (np.array(known)[nearest] == truth)[is_known].mean()
    known_acc, unk_acc = open_set(known, truth, nearest, dmin, id_th)
    print(f"[Identification] gallery {len(known)} people | known probes {is_known.sum()} | unknown probes {(~is_known).sum()}")
    print(f"  rank-1 (no Unknown option): {rank1:.3f}")
    print(f"  identification threshold (from val): {id_th:.3f}")
    print(f"  known people correctly named (with threshold): {known_acc:.3f}")
    print(f"  strangers correctly labelled Unknown: {unk_acc:.3f}")

    # ---------- 3. t-SNE of the biggest test identities ----------
    top = sorted(multi, key=lambda n: len(files[n]), reverse=True)[:15]
    X = np.stack([emb[f] for n in top for f in files[n]])
    lab = [i for i, n in enumerate(top) for _ in files[n]]
    Z = TSNE(n_components=2, perplexity=min(30, len(X) - 1), random_state=0).fit_transform(X)
    plt.figure(figsize=(7, 6))
    plt.scatter(Z[:, 0], Z[:, 1], c=lab, cmap="tab20", s=15)
    plt.title("t-SNE of embeddings (15 test identities)")
    plt.tight_layout()
    plt.savefig(OUT / f"tsne_{tag}.png")
    plt.close()

    summary = {"model": args.model, "threshold": th, "verification_acc": float(acc), "auc": float(auc),
               "id_threshold": float(id_th), "gallery": args.gallery, "rank1": float(rank1), "known_acc": float(known_acc), "unknown_acc": float(unk_acc)}
    (OUT / f"test_{tag}.json").write_text(json.dumps(summary, indent=2))
    print("Saved plots and test_%s.json in results/" % tag)


if __name__ == "__main__":
    main()
