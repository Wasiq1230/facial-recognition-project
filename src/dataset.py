import json
import random
from pathlib import Path
import cv2
from torch.utils.data import Dataset
from common import to_tensor

FACES = Path("data/faces")


class TripletDataset(Dataset):
    def __init__(self, split, length, train=True):
        names = json.loads(Path("results/split.json").read_text())[split]
        self.files = {n: sorted((FACES / n).glob("*.jpg")) for n in names}
        self.names = names
        self.multi = [n for n in names if len(self.files[n]) >= 2]
        self.ids = {n: i for i, n in enumerate(names)}
        self.length, self.train = length, train

    def __len__(self):
        return self.length

    def load(self, path):
        img = cv2.imread(str(path))
        if self.train and random.random() < 0.5:
            img = cv2.flip(img, 1)
        return to_tensor(img)

    def __getitem__(self, i):
        rng = random if self.train else random.Random(i)  # fixed val triplets
        p = rng.choice(self.multi)
        n = rng.choice(self.names)
        while n == p:
            n = rng.choice(self.names)
        a, pos = rng.sample(self.files[p], 2)
        neg = rng.choice(self.files[n])
        return self.load(a), self.load(pos), self.load(neg), self.ids[p], self.ids[n]
