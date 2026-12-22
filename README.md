# \# facial-recognition-project

# 

# End-to-end facial recognition system trained from scratch on the \*\*LFW (Labeled Faces in the Wild)\*\* dataset using a \*\*PyTorch Siamese CNN with Triplet Loss\*\*, evaluated in a separate script, served through a \*\*FastAPI\*\* backend, and displayed in a \*\*HTML / JavaScript / jQuery / Bootstrap / custom CSS\*\* web frontend (Image, Video, Live Webcam, and Enrolment).

# 

# \- \*\*Course:\*\* Artificial Neural Network \& Deep Learning (Lab) — Semester Project

# \- \*\*Institution:\*\* Institute of Space Technology, Islamabad (Department of Computing)

# \- \*\*Rules compliance:\*\* No ready-made face recognition models or libraries are used. \*\*OpenCV YuNet\*\* (`cv2.FaceDetectorYN`) is used \*only\* to detect and crop faces; all embeddings and recognition come from our own PyTorch `EmbeddingNet` trained on LFW.

# 

# \---

# 

# \## Folder Structure

# 

# ```text

# facial-recognition-project/

# ├── backend/

# │   ├── \_\_init\_\_.py

# │   └── main.py                 # FastAPI server (image, video, webcam WebSocket, enrolment, gallery)

# ├── frontend/

# │   ├── index.html              # UI layout (Image / Video / Webcam / Enrol)

# │   ├── app.js                  # jQuery + Canvas box overlay + WebSocket streaming

# │   └── style.css               # Custom styling

# ├── models/

# │   ├── detector/

# │   │   └── face\_detection\_yunet\_2023mar.onnx   # OpenCV face detector only (no recognition)

# │   ├── easy.pt                 # Saved EmbeddingNet trained with easy mining

# │   ├── semi.pt                 # Saved EmbeddingNet trained with semi-hard mining

# │   └── hard.pt                 # Saved EmbeddingNet trained with hard mining (served by app)

# ├── results/                    # EDA, training curves, comparison, ROC, histograms, t-SNE, JSON metrics

# ├── src/

# │   ├── common.py               # YuNet face detector + shared to\_tensor() preprocessing

# │   ├── download.py             # Downloads LFW into data/lfw\_home/

# │   ├── explore.py              # LFW exploration + imbalance plots

# │   ├── split.py                # Disjoint 70/15/15 train/val/test split by identity

# │   ├── prepare.py              # Face crop preprocessing into data/faces/

# │   ├── dataset.py              # Custom PyTorch TripletDataset (anchor, positive, negative)

# │   ├── model.py                # Shared-weight EmbeddingNet (L2-normalised embeddings)

# │   ├── losses.py               # Custom triplet\_loss() + easy/semi-hard/hard mine()

# │   ├── train.py                # Training loop, validation metric, checkpoint saving

# │   ├── test.py                 # Standalone testing script (no training code)

# │   ├── compare\_mining.py       # Combined easy/semi-hard/hard comparison plot

# │   └── show\_faces.py           # Quick face-box debugger -> results/debug\_faces.jpg

# ├── .gitignore                  # Excludes venv/, data/, gallery/, \_\_pycache\_\_/, \*.pyc

# ├── requirements.txt

# └── README.md

# ```

# 

# \*(Note: `data/` and `gallery/` are gitignored and not pushed to GitHub. `gallery/gallery.json` is created locally when you enrol someone in the app.)\*

# 

# \---

# 

# \## How to Install

# 

# ```powershell

# git clone https://github.com/Wasiq1230/facial-recognition-project.git

# cd facial-recognition-project

# python -m venv venv

# .\\venv\\Scripts\\Activate.ps1

# pip install -r requirements.txt

# ```

# 

# \---

# 

# \## How to Prepare Data \& Train (Optional — trained weights are already in `models/`)

# 

# ```powershell

# python src\\download.py

# python src\\explore.py

# python src\\split.py

# python src\\prepare.py

# 

# python src\\train.py --mining easy --epochs 30 --margin 0.2 --dim 128

# python src\\train.py --mining semi --epochs 30 --margin 0.2 --dim 128

# python src\\train.py --mining hard --epochs 30 --margin 0.2 --dim 128

# ```

# 

# \### Design Choices \& Justifications

# \- \*\*Embedding size (`128`):\*\* Standard compact size for Siamese face networks — expressive enough to separate thousands of identities while fast to compute on CPU (under 60 ms per webcam check) and small enough to avoid overfitting on LFW.

# \- \*\*Triplet loss margin (`0.2`):\*\* Embeddings are L2-normalised onto the unit sphere (Euclidean distances in `\[0, 2]`). A margin of `0.2` matches the classic FaceNet default: big enough to push different people apart beyond the same-person cluster, yet small enough to stay stable during hard/semi-hard triplet mining.

# \- \*\*Identification method (class centroids + `"Unknown"` threshold):\*\* Each enrolled person is represented by the L2-normalised mean of their embeddings (`gallery.json`). Compared to 1-NN over all raw photos, centroids reduce noise from single bad frames/lighting, keep memory constant per person, and make real-time matching fast. An open-set threshold rejects strangers as `"Unknown"`.

# \- \*\*Face detector upgrade (Haar → OpenCV YuNet):\*\* Initial Haar Cascade (`haarcascade\_frontalface\_default.xml`) missed tilted/low-light faces and placed false boxes on the neck/collar (`results/debug\_faces.jpg` before fix). Switching \*only\* the detector to OpenCV's built-in `cv2.FaceDetectorYN` (YuNet) resolved false detections while keeping recognition 100% in our own `EmbeddingNet`.

# \- \*\*Preprocessing note:\*\* `data/faces/` was originally cropped with Haar Cascade (with a `130×130` centre-crop fallback on `250×250` LFW images). Live inference uses YuNet, and `to\_tensor()` resizes to `112×112`, converts BGR→RGB, and normalises pixels to `\[-1, 1]` identically across training, testing, and serving.

# 

# \---

# 

# \## How to Test (Separate Script — No Training Code)

# 

# ```powershell

# python src\\test.py --model models\\easy.pt --gallery 2

# python src\\test.py --model models\\semi.pt --gallery 2

# python src\\test.py --model models\\hard.pt --gallery 2

# python src\\compare\_mining.py

# ```

# 

# \---

# 

# \## How to Run the Web App

# 

# ```powershell

# .\\venv\\Scripts\\uvicorn.exe backend.main:app --reload

# ```

# 

# Open \*\*`http://127.0.0.1:8000`\*\* in your browser:

# 1\. Go to \*\*Enrol\*\*, type a name, and add clear front-facing photos (or click \*\*Capture 8 from camera\*\*).

# 2\. Switch between \*\*Image\*\*, \*\*Video\*\*, and \*\*Webcam\*\* modes.

# 3\. Adjust \*\*Match threshold\*\* (loaded from `models/hard.pt` as `0.80`; lower values like `0.49–0.60` reject more strangers) and \*\*Run model every N frames\*\* (`1–8`, default `3`).

# 4\. View or delete enrolled people under \*\*Gallery\*\*.

# 

# \*(Note: The displayed percentage confidence is `1 - distance / threshold`, a simple linear score relative to the active threshold — not a probability. For L2-normalised embeddings, cosine similarity is `1 - d²/2`, so e.g. `d = 0.433` corresponds to \~91% cosine similarity.)\*

# 

# \---

# 

# \## Results

# 

# \### LFW Dataset Exploration (`results/images\_per\_person.png`, `results/top20.png`)

# \- \*\*Identities:\*\* 5,749 people

# \- \*\*Images:\*\* 13,233 total (all `250 × 250` pixels)

# \- \*\*Class imbalance:\*\* 4,069 people (70.8%) have only \*\*1\*\* image; 1,680 people (29.2%) have \*\*2+\*\* images; the largest identity (`George\_W\_Bush`) has \*\*530\*\* images.

# \- \*\*Disjoint split (`results/split.json`, seed 42):\*\* `4,024` train / `862` val / `863` test identities (zero identity overlap; stratified 70/15/15 across single-image and multi-image identities).

# 

# \### Triplet Mining Comparison (`results/mining\_comparison.png`, `--gallery 2`: 139 gallery people, 556 known probes, 611 unknown probes)

# 

# | Mining | Best Val Acc | Verif Threshold (val) | Verif Acc | ROC AUC | Rank-1 ID | ID Threshold (val) | Known Acc | Unknown Acc |

# |---|---:|---:|---:|---:|---:|---:|---:|---:|

# | \*\*Easy\*\* | 75.05% | 0.150 | 72.0% | 0.792 | 9.2% | 0.200 | 9.2% | 0.0% |

# | \*\*Semi-hard\*\* | 85.60% | 0.960 | 81.4% | 0.909 | 30.0% | 0.380 | 9.9% | 94.9% |

# | \*\*Hard\*\* | \*\*87.95%\*\* | 0.800 | \*\*87.3%\*\* | \*\*0.946\*\* | \*\*46.0%\*\* | 0.490 | \*\*23.9%\*\* | 83.1% |

# 

# \*\*Key takeaway:\*\*

# \- \*\*Easy mining\*\* picks negatives already beyond `d\_ap + margin`, yielding weak gradients — embeddings stay tightly packed (val threshold `0.150`, `0.0%` unknown rejection).

# \- \*\*Semi-hard mining\*\* converges smoothly and reaches `0.909` ROC AUC and `30.0%` Rank-1 ID accuracy.

# \- \*\*Hard mining\*\* temporarily plateaus near the margin (`loss ≈ 0.20`) with noisy accuracy for the first \~22 epochs, then drops sharply to the lowest validation loss (`\~0.028`) and achieves the best overall verification (`87.3%`, AUC `0.946`) and identification (`46.0%` Rank-1, `23.9%` known, `83.1%` unknown).

# \- \*\*Why `id\_threshold` (`0.49`) < verification `threshold` (`0.80`):\*\* Open-set identification compares a probe against \*all\* 139 gallery centroids instead of a single pair, increasing the chance a stranger is close to \*someone\*, so a stricter distance threshold is needed.

# 

# \### Plots Generated in `results/`

# \- EDA: `images\_per\_person.png`, `top20.png`

# \- Training curves: `curves\_easy.png`, `curves\_semi.png`, `curves\_hard.png`, `mining\_comparison.png`

# \- Verification \& identification (`easy`, `semi`, `hard`): `roc\_\*.png`, `hist\_\*.png`, `tsne\_\*.png`, `correct\_\*.png`, `wrong\_\*.png`, `test\_\*.json`

# \- Detector check: `debug\_faces.jpg`

# 

# \### Live Performance (Laptop CPU)

# \- Typical webcam throughput with `skip = 3`: \*\*\~41 FPS\*\* display loop, \*\*\~58 ms\*\* latency on model-run frames.

