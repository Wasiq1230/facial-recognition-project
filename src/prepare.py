from pathlib import Path
import cv2
from common import detect_faces, IMG_SIZE

SRC = Path("data/lfw_home/lfw_funneled")
DST = Path("data/faces")

for f in SRC.glob("*/*.jpg"):
    img = cv2.imread(str(f))
    boxes = detect_faces(img)
    if len(boxes):  # biggest face
        x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
    else:           # fallback: centre crop
        x, y, w, h = 60, 60, 130, 130
    out = DST / f.parent.name / f.name
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.resize(img[y:y+h, x:x+w], (IMG_SIZE, IMG_SIZE)))
print("Faces saved to", DST)
