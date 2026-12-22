import cv2
import torch

IMG_SIZE = 112
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detect_faces(bgr):
    gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    side = max(60, min(gray.shape) // 8)  # ignore tiny false boxes
    for neighbors in (5,):  # strict only, avoids false boxes
        boxes = detector.detectMultiScale(gray, 1.1, neighbors, minSize=(side, side))
        if len(boxes) > 0:
            break
    return boxes


def to_tensor(face_bgr):
    # same preprocessing for training, testing and the app
    rgb = cv2.cvtColor(cv2.resize(face_bgr, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)
    return (torch.from_numpy(rgb).permute(2, 0, 1).float() / 255 - 0.5) / 0.5
