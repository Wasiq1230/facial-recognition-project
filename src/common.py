import cv2
import torch

IMG_SIZE = 112
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detect_faces(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # strict settings first (same as when the training faces were cropped)
    boxes = detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(boxes) == 0:  # nothing found: try again, more tolerant
        boxes = detector.detectMultiScale(cv2.equalizeHist(gray), 1.1, 4, minSize=(50, 50))
    return boxes


def to_tensor(face_bgr):
    # same preprocessing for training, testing and the app
    rgb = cv2.cvtColor(cv2.resize(face_bgr, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)
    return (torch.from_numpy(rgb).permute(2, 0, 1).float() / 255 - 0.5) / 0.5
