# Handwritten Indian PIN Code Recognition System

An AI-powered **Streamlit** SaaS dashboard that recognizes **6-digit handwritten Indian PIN codes** using your existing pre-trained **Keras CNN model** (`handwritten_digit_cnn.keras`) — preserving the exact trained weights with **no retraining and no dummy predictions**.

---

## Key Features

- **Dark Navy & Electric Blue AI SaaS Dashboard** with white/light-grey cards, SVG logo, animated status pills, hover transitions, and responsive desktop/tablet/mobile layout.
- **8-Section Collapsible Sidebar Navigation**:
  1. **Dashboard Overview** — Live model status, parameters (`225,034`), digits (`0–9`), input size (`28×28`), PIN length (`6 digits`), prediction count, pipeline flow, and quick actions.
  2. **PIN Code Recognition** — JPG/JPEG/PNG upload, live preprocessing & bounding-box overlays, `PREDICT PIN CODE`, 6-box PIN card (preserving leading zeroes), 6 segmented `28×28` digit cards, confidence bar chart, full softmax matrix, `COPY PIN`, `REMOVE IMAGE`, and `RESET`.
  3. **Model Architecture** — Live verified layer table, visual architecture flow diagram, and exact runtime info (no fabricated accuracy/loss metrics).
  4. **Dataset Information** — MNIST details, class specification, polarity convention, and `[0, 1]` normalization pipeline.
  5. **Segmentation Settings** — Interactive controls wired straight to `prediction.py`: segmentation mode, grid-line removal, auto-deskew, Auto/Manual threshold adjustment, digit spacing/merge sensitivity, and live preprocessing preview.
  6. **Indian PIN Zone Information** — Postal zone table (`1–9`) and 6-digit PIN structure diagram (without claiming official address or India Post DB verification).
  7. **Prediction History** — Session-only table with prediction number, PIN, date & time, average confidence, status, and `Clear History` button (no images saved permanently).
  8. **About Project** — Architecture, tech stack, privacy posture, and limitations.
- **Exact Keras Weight Runtime Fallback** — Uses native TensorFlow/Keras by default (including on Linux / Streamlit Community Cloud). If Windows Application Control / Smart App Control blocks TensorFlow's native DLLs locally, `prediction.py` automatically loads the exact trained `float32` weights from `handwritten_digit_cnn.keras` via `h5py` and runs the exact CNN forward pass in NumPy.

---

## Existing CNN Model Architecture

Inspected directly from `handwritten_digit_cnn.keras` (`metadata.json`: Keras `3.15.1`):

| Layer | Type | Output Shape | Parameters |
| :--- | :--- | :--- | ---: |
| `input_layer_3` | InputLayer | `(None, 28, 28, 1)` | 0 |
| `conv2d_6` | Conv2D (32, 3×3, ReLU) | `(None, 26, 26, 32)` | 320 |
| `max_pooling2d_6` | MaxPooling2D (2×2) | `(None, 13, 13, 32)` | 0 |
| `conv2d_7` | Conv2D (64, 3×3, ReLU) | `(None, 11, 11, 64)` | 18,496 |
| `max_pooling2d_7` | MaxPooling2D (2×2) | `(None, 5, 5, 64)` | 0 |
| `flatten_3` | Flatten | `(None, 1600)` | 0 |
| `dense_6` | Dense (128, ReLU) | `(None, 128)` | 204,928 |
| `dropout_3` | Dropout (0.3) | `(None, 128)` | 0 |
| `dense_7` | Dense (10, Softmax) | `(None, 10)` | 1,290 |

- **Total parameters:** `225,034` (`2.61 MB` archive)

---

## Project Structure

```text
Handwritten-PIN-Recognition/
├── handwritten_digit_cnn.keras   # Existing trained CNN model (preserved unchanged)
├── app.py                        # Redesigned 8-page Streamlit SaaS dashboard
├── prediction.py                 # Preprocessing, segmentation & real CNN inference engine
├── requirements.txt              # Minimal cloud-compatible dependencies
├── README.md                     # Documentation
└── .gitignore                    # Git ignore rules (keeps *.keras tracked)
```

---

## Run Locally

From the project folder in PowerShell:

```powershell
.\.venv\Scripts\streamlit.exe run app.py --server.port 8501
```

Or activate `.venv` first:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Open **[http://localhost:8501](http://localhost:8501)** in your browser.

---

## Verify the Prediction System

1. Confirm header pills show **`CNN Model Status: Loaded`** and **`AI System Status: Ready`**.
2. Go to **PIN Code Recognition** and upload a clear JPG, JPEG, or PNG image of 6 separated handwritten digits.
3. Click **`PREDICT PIN CODE`**.
4. Inspect **Detected Bounding Boxes**, **Preprocessed Binary Mask**, the **6 segmented `28×28` digit cards**, and confidence scores.
5. Test **`COPY PIN`**, **`REMOVE IMAGE`**, **`RESET`**, and **Prediction History → `Clear History`**.
6. If strokes look broken or shadows interfere, tune **Segmentation Settings** (threshold mode, manual level, spacing sensitivity, grid-line removal, or `6 Equal Boxes` mode) and re-run.

Run syntax check anytime:

```powershell
.\.venv\Scripts\python.exe -m py_compile prediction.py app.py
```

---

## Deploy to GitHub & Streamlit Community Cloud

```bash
git init
git add .
git commit -m "Redesign Handwritten Indian PIN Code Recognition SaaS dashboard"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

1. Open [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **New app**, pick your repository and branch (`main`), and set **Main file path** to `app.py`.
3. Click **Deploy!** (`handwritten_digit_cnn.keras` is only `2.61 MB`, so Git LFS is not needed.)

---

## Limitations

- Softmax confidence reflects model probability, **not** guaranteed correctness.
- The app displays structural Indian postal zone info for valid prefixes (`1–9`) only — it does **not** identify a complete address or verify against an official India Post database.
- The CNN was trained on MNIST single digits; noisy photos or heavily connected handwriting may reduce accuracy.
