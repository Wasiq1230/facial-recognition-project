import torch
import torch.nn.functional as F


def mine(emb, labels, a_idx, p_idx, mode, margin):
    """For each anchor-positive pair, pick a negative from the batch."""
    dist = torch.cdist(emb, emb)
    d_ap = dist[a_idx, p_idx].unsqueeze(1)
    d_an = dist[a_idx]
    valid = labels[a_idx].unsqueeze(1) != labels.unsqueeze(0)
    if mode == "easy":
        cond = valid & (d_an > d_ap + margin)
    elif mode == "semi":
        cond = valid & (d_an > d_ap) & (d_an < d_ap + margin)
    else:  # hard: closest wrong person
        return d_an.masked_fill(~valid, float("inf")).argmin(1)
    cond = torch.where(cond.any(1, keepdim=True), cond, valid)  # fallback
    return torch.multinomial(cond.float(), 1).squeeze(1)


def triplet_loss(a, p, n, margin):
    return F.relu((a - p).norm(dim=1) - (a - n).norm(dim=1) + margin).mean()
