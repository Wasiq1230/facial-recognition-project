import json
import os
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import detect_faces, to_tensor  # noqa: E402
from model import EmbeddingNet  # noqa: E402

MODEL_PATH = ROOT / "models" / "hard.pt"
GALLERY_PATH = ROOT / "gallery" / "gallery.json"
MAX_VIDEO_FRAMES = 3000
device = "cuda" if torch.cuda.is_available() else "cpu"

settings = {"threshold": 0.6, "skip": 3}  # skip = run the model on every Nth frame
state = {}


@asynccontextmanager
async def lifespan(app):
    # the model is loaded ONCE, when the server starts
    ck = torch.load(MODEL_PATH, map_location=device)
    model = EmbeddingNet(ck["dim"]).to(device)
    model.load_state_dict(ck["weights"])
    model.eval()
    state["model"] = model
    state["gallery"] = json.loads(GALLERY_PATH.read_text()) if GALLERY_PATH.exists() else {}
    settings["threshold"] = round(float(ck["threshold"]), 2)
    print(f"Model loaded on {device}, threshold {settings['threshold']}, gallery has {len(state['gallery'])} people")
    yield


app = FastAPI(title="Face Recognition API", lifespan=lifespan)


# ---------------- helpers ----------------
def save_gallery():
    GALLERY_PATH.parent.mkdir(exist_ok=True)
    GALLERY_PATH.write_text(json.dumps(state["gallery"]))


def decode(data):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Could not read this file as an image")
    return img


def find_faces(bgr):
    # detect on a smaller copy (faster), return boxes clamped to original frame
    h, w = bgr.shape[:2]
    scale = min(1.0, 640 / w)
    small = cv2.resize(bgr, None, fx=scale, fy=scale) if scale < 1 else bgr
    boxes = []
    for x, y, bw, bh in detect_faces(small):
        x1, y1 = max(0, int(x / scale)), max(0, int(y / scale))
        x2, y2 = min(w, int((x + bw) / scale)), min(h, int((y + bh) / scale))
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2 - x1, y2 - y1))
    return boxes


@torch.no_grad()
def embed(bgr, boxes):
    crops = [to_tensor(bgr[y:y + h, x:x + w]) for x, y, w, h in boxes]
    return state["model"](torch.stack(crops).to(device)).cpu().numpy()


def recognise(bgr):
    boxes = find_faces(bgr)
    if not boxes:
        return []
    embs = embed(bgr, boxes)
    names = list(state["gallery"])
    G = np.array([state["gallery"][n]["emb"] for n in names]) if names else None
    th = settings["threshold"]
    faces = []
    for (x, y, w, h), e in zip(boxes, embs):
        name, d = "Unknown", None
        if G is not None:
            dist = np.linalg.norm(G - e, axis=1)
            i = int(dist.argmin())
            d = float(dist[i])
            if d <= th:
                name = names[i]
        faces.append({
            "box": [x, y, w, h],
            "name": name,
            "distance": None if d is None else round(d, 3),
            "confidence": 0 if name == "Unknown" else round(max(0.0, 1 - d / th), 3),
        })
    return faces


# ---------------- settings and gallery ----------------
class SettingsIn(BaseModel):
    threshold: float | None = None
    skip: int | None = None


@app.get("/api/health")
def health():
    return {"status": "ok", "device": device, "people": len(state["gallery"])}


@app.get("/api/settings")
def get_settings():
    return settings


@app.post("/api/settings")
def set_settings(s: SettingsIn):
    if s.threshold is not None:
        settings["threshold"] = max(0.05, min(2.0, s.threshold))
    if s.skip is not None:
        settings["skip"] = max(1, min(8, s.skip))
    return settings


@app.get("/api/gallery")
def list_gallery():
    return [{"name": n, "images": g["n"]} for n, g in state["gallery"].items()]


@app.delete("/api/gallery/{name}")
def delete_person(name: str):
    if name not in state["gallery"]:
        raise HTTPException(404, "Person not in gallery")
    del state["gallery"][name]
    save_gallery()
    return {"deleted": name}


@app.post("/api/enroll")
async def enroll(name: str = Form(...), files: list[UploadFile] = File(...)):
    name = name.strip()
    if not name:
        raise HTTPException(400, "Please type a name")
    embs = []
    for f in files:
        img = decode(await f.read())
        boxes = find_faces(img)
        if boxes:
            embs.append(embed(img, [max(boxes, key=lambda b: b[2] * b[3])])[0])
    if not embs:
        raise HTTPException(422, "No face found in the photos. Use good light and look at the camera.")
    total = np.sum(embs, axis=0)
    n = len(embs)
    old = state["gallery"].get(name)
    if old:  # same person enrolled again: merge with the old average
        total = total + np.array(old["emb"]) * old["n"]
        n += old["n"]
    centre = total / n
    centre /= np.linalg.norm(centre)
    state["gallery"][name] = {"emb": centre.tolist(), "n": n}
    save_gallery()
    return {"name": name, "images_used": len(embs), "images_sent": len(files), "people": len(state["gallery"])}


# ---------------- recognition ----------------
@app.post("/api/image")
async def image(file: UploadFile = File(...)):
    img = decode(await file.read())
    t = time.perf_counter()
    faces = recognise(img)
    return {"width": img.shape[1], "height": img.shape[0], "faces": faces,
            "latency_ms": round((time.perf_counter() - t) * 1000, 1)}


@app.post("/api/video")
async def video(file: UploadFile = File(...), skip: int | None = None):
    skip = max(1, min(8, skip or settings["skip"]))
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename or "v.mp4").suffix) as tmp:
        tmp.write(await file.read())
        path = tmp.name
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        os.unlink(path)
        raise HTTPException(400, "Could not open this video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    results, faces, ran, i = [], [], 0, 0
    start = time.perf_counter()
    try:
        while i < MAX_VIDEO_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break
            if i % skip == 0:
                faces = recognise(frame)
                ran += 1
            results.append({"frame": i, "faces": faces})  # frames in between reuse the last result
            i += 1
    finally:
        cap.release()
        os.unlink(path)
    if i == 0:
        raise HTTPException(400, "The video has no frames")
    took = time.perf_counter() - start
    return {"video_fps": fps, "frames": i, "skip": skip, "model_runs": ran,
            "processing_fps": round(i / took, 1), "latency_ms": round(took / ran * 1000, 1),
            "results": results}


@app.websocket("/ws/webcam")
async def webcam(ws: WebSocket):
    # the browser sends JPEG frames, the model runs on every settings["skip"]-th one
    await ws.accept()
    n, faces, fps, last = 0, [], 0.0, time.perf_counter()
    try:
        while True:
            frame = cv2.imdecode(np.frombuffer(await ws.receive_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            ran, ms = n % settings["skip"] == 0, None
            if ran:
                t = time.perf_counter()
                faces = recognise(frame)
                ms = round((time.perf_counter() - t) * 1000, 1)
            n += 1
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
            await ws.send_json({"faces": faces, "ran_model": ran, "latency_ms": ms, "fps": round(fps, 1)})
    except WebSocketDisconnect:
        pass


# the web frontend (Part E) is served from /frontend
if (ROOT / "frontend").exists():
    app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")