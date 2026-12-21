import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from dataset import TripletDataset
from losses import mine, triplet_loss
from model import EmbeddingNet


def evaluate(model, loader, margin, device):
    model.eval()
    losses, same, diff = [], [], []
    with torch.no_grad():
        for a, p, n, _, _ in loader:
            ea, ep, en = (model(x.to(device)) for x in (a, p, n))
            losses.append(triplet_loss(ea, ep, en, margin).item())
            same += (ea - ep).norm(dim=1).tolist()
            diff += (ea - en).norm(dim=1).tolist()
    s, d = torch.tensor(same), torch.tensor(diff)
    # best same/different threshold
    acc, th = max((((s < t).float().mean() + (d >= t).float().mean()).item() / 2, t)
                  for t in torch.linspace(0, 2, 201).tolist())
    return sum(losses) / len(losses), acc, th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mining", choices=["easy", "semi", "hard"], default="semi")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--dim", type=int, default=128)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    torch.manual_seed(42)
    train_dl = DataLoader(TripletDataset("train", 6400), batch_size=64, shuffle=True, num_workers=2)
    val_dl = DataLoader(TripletDataset("val", 1000, train=False), batch_size=64)
    model = EmbeddingNet(args.dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Path("models").mkdir(exist_ok=True)
    hist, best = {"train": [], "val": [], "acc": []}, 0

    for epoch in range(args.epochs):
        model.train()
        total = 0
        for a, p, n, pid, nid in train_dl:
            B = len(a)
            emb = model(torch.cat([a, p, n]).to(device))
            labels = torch.cat([pid, pid, nid]).to(device)
            ai = torch.arange(B, device=device)
            pi = ai + B
            ni = mine(emb.detach(), labels, ai, pi, args.mining, args.margin)
            loss = triplet_loss(emb[ai], emb[pi], emb[ni], args.margin)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        vloss, acc, th = evaluate(model, val_dl, args.margin, device)
        hist["train"].append(total / len(train_dl))
        hist["val"].append(vloss)
        hist["acc"].append(acc)
        print(f"{epoch+1}: train {hist['train'][-1]:.3f} val {vloss:.3f} acc {acc:.3f}")
        if acc > best:
            best = acc
            torch.save({"weights": model.state_dict(), "dim": args.dim, "img_size": 112,
                        "margin": args.margin, "threshold": th, "mining": args.mining},
                       f"models/{args.mining}.pt")

    Path(f"results/history_{args.mining}.json").write_text(json.dumps(hist))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(hist["train"], label="train")
    ax[0].plot(hist["val"], label="val")
    ax[0].set_title("Triplet loss")
    ax[0].legend()
    ax[1].plot(hist["acc"])
    ax[1].set_title("Val verification accuracy")
    plt.tight_layout()
    plt.savefig(f"results/curves_{args.mining}.png")


if __name__ == "__main__":
    main()
