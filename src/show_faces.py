import sys
from pathlib import Path

import cv2

from common import detect_faces

# usage: python src/show_faces.py "path/to/photo.jpg"
img = cv2.imread(sys.argv[1])
boxes = detect_faces(img)
print("Faces found:", len(boxes))
for i, (x, y, w, h) in enumerate(boxes):
    print(f"  face {i + 1}: x={x} y={y} w={w} h={h}")
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 4)
    cv2.putText(img, str(i + 1), (x, max(y - 10, 30)), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4)

out = Path("results/debug_faces.jpg")
cv2.imwrite(str(out), cv2.resize(img, None, fx=0.5, fy=0.5))
print("Saved", out)
