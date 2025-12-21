# Audio-Visual Generative Art Installation

An interactive Python application that uses real-time Machine Learning (Face Mesh) and audio frequency analysis to create a dynamic, generative art experience.

---

## 📁 Project Structure

* `visualizer.py` — Main application script
* `requirements.txt` — Locked dependency versions for Apple Silicon
* `venv/` — Local Python virtual environment (not committed)
* `.gitignore` — Prevents large or private files from being uploaded

---

## 🛠 Setup Instructions (macOS — Apple Silicon)

Because this project relies on specific ML libraries that can be fragile on Apple Silicon (M1 / M2 / M3), follow these steps **exactly**.

### 1. Create and Activate a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

You should now see `(venv)` at the start of your terminal line.

---

### 2. Upgrade pip

```bash
pip install --upgrade pip
```

---

### 3. Install Dependencies

This installs the **known-stable (“golden”) versions** that work on Apple Silicon (M1/M2/M3) with Python 3.9:

* NumPy `1.26.4`
* JAX `0.4.23`
* JAXlib `0.4.23`
* OpenCV `4.8.1.78`
* MediaPipe Silicon `0.9.2.1` (specially built for Apple Silicon)
* SoundDevice `0.4.6`

```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run

Make sure your virtual environment is active, then run:

```bash
python visualizer.py
```

A window should open showing the live generative visualization.

### CLI (recommended)

Run the richer CLI that supports mode selection and recording:

```bash
python -m app.main run --mode abstract --record
```

Collect a dataset of audio+video features over time (CSV):

```bash
python -m app.main collect --duration 30 --interval 1.0
```

### GUI

Run the GUI with sliders, recording, and mode selection:

```bash
python -m app.main gui
```

---

## ⌨️ Controls & Interaction

The installation responds to **sound** and **facial expression** in real time.

### Keyboard Controls

| Key | Action                                                    |
| --- | --------------------------------------------------------- |
| `T` | Cycle forward through modes (Video, Abstract, Edges)      |
| `B` | Cycle backward through modes                              |
| `R` | Start/Stop video recording to the `recordings/` directory (CLI runtime) |
| `Q` | Quit safely (releases camera & microphone)                |

---

### Visual Feedback Mapping

**Audio Input (Microphone)**

* Louder sounds (voice, claps, ambient noise) cause the central form to **expand**.

**Sentiment Input (Camera)**

* **Smile detected** → Yellow radiant **circle**
* **Neutral face** → Purple focused **square**

---

## 💡 Troubleshooting (macOS)

### Camera Access

If the camera window does not appear:

* Go to **System Settings → Privacy & Security → Camera**
* Ensure your **Terminal** app is allowed

### Microphone Access

* macOS may prompt you for microphone access on first run
* Click **Allow** when prompted

### Performance & Stability

* The script uses:

  ```python
  refine_landmarks=False
  ```

  This avoids a **known GPU crash** in MediaPipe on Apple Silicon hardware.

---

## 📂 Final Folder Layout

When complete, your project folder should look like this (simplified):

```
audio-visual/
├── app/
│   ├── main.py                 # CLI entry (run, collect, train)
│   ├── runtime.py              # Visualizer runtime with recording
│   ├── data/
│   │   ├── __init__.py
│   │   └── collector.py        # Feature collection to CSV
│   └── ml/
│       ├── __init__.py
│       └── train_model.py      # Simple training pipeline (optional)
├── utils/
│   ├── __init__.py
│   └── video_recorder.py       # Video recording helper
├── visualizer.py               # Original prototype (still works)
├── requirements.txt
├── requirements-ml.txt         # Optional ML deps (scikit-learn, pandas, joblib)
├── README.md
├── CONCEPTUAL.md
├── .gitignore
└── venv/
```

This is a clean, professional structure suitable for:

* Gallery installations
* Academic critique
* Client handoff
* Open-source publication

---

*This README functions as a user manual for the installation.*
