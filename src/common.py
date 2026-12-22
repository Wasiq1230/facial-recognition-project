from pathlib import Path

import cv2
import torch

IMG_SIZE = 112
DETECTOR_PATH = Path(__file__).resolve().parent.parent / "models" / "detector" / "face_detection_yunet_2023mar.onnx"
detector = cv2.FaceDetectorYN.create(
    str(DETECTOR_PATH), "", (320, 320), score_threshold=0.75, nms_threshold=0.3, top_k=5000
)


def detect_faces(bgr):
    h, w = bgr.shape[:2]
    detector.setInputSize((w, h))  # width first, height second
    _, faces = detector.detect(bgr)
    if faces is None:
        return []

    boxes = []
    for f in faces:
        x, y, bw, bh = map(int, f[:4])
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + bw), min(h, y + bh)
        if x2 - x1 >= 40 and y2 - y1 >= 40:
            boxes.append((x1, y1, x2 - x1, y2 - y1))
    return boxes


def to_tensor(face_bgr):
    # same preprocessing for training, testing and the app
    rgb = cv2.cvtColor(cv2.resize(face_bgr, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)
    return (torch.from_numpy(rgb).permute(2, 0, 1).float() / 255 - 0.5) / 0.5