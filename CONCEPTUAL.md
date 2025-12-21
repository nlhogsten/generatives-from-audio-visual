# AV-ML Prototype: Modular ML-Driven Audio-Visualizer

**AV-ML Prototype** is a modular, real-time, ML-driven audio + video visualizer prototype designed to run on a laptop. It captures webcam and microphone input, extracts compact features every 0.5–1.0s, predicts visual instructions (template choice + numeric parameters), and uses an OpenCV/GL renderer to draw shapes, particles, ribbons, and shaders.

The goal is fast iteration on macOS, with a clear path to embedded (Raspberry Pi) and high-performance (GPU) deployments later.

---

## 📑 Table of Contents
1. [Project Goals](#-project-goals)
2. [High-Level Architecture](#-high-level-architecture)
3. [What You'll Build First (Scope)](#-what-youll-build-first-scope)
4. [Dev Environment & Dependencies](#-dev-environment--dependencies)
5. [Project Layout](#-project-layout)
6. [Data Collection Strategy](#-data-collection-strategy)
7. [Training & Model Choice](#-training--model-choice)
8. [Runtime Loop & Smoothing](#-runtime-loop--smoothing)
9. [GUI Features & UX](#-gui-features--ux)
10. [Performance & Deployment](#-performance--deployment-notes)
11. [Development Workflow & Testing](#-development-workflow--testing)
12. [Next Steps & Roadmap](#-next-steps--roadmap)
13. [Appendix: Visual Parameter List](#appendix-visual-parameter-list)

---

## 🎯 Project Goals
- **Real-time macOS Prototype:** Capture webcam + mic input and render visuals simultaneously
- **Feature Extraction:** Extract compact numeric vectors every 0.5–1s window
- **ML-Driven Aesthetics:** Predict template IDs and parameter vectors via a small ML model
- **Modular Design:** Swappable components for feature extraction, ML models, and renderers
- **Path to Hardware:** Optimized for transition to Raspberry Pi (TFLite) or high-end GPU servers

---

## 🏗 High-Level Architecture

The system is designed to keep components separate and independently testable:

```
[Webcam + Mic] → [Feature Extractor] → [Model (Predict)] → [Param Smoother] → [Renderer]
                                                ↑
                                                |
                                    [GUI Controls + Data Collector]
```

### Components:
- **Feature Extractor:** Loudness, spectral centroid, tempo, motion energy, brightness, face presence
- **Model:** Small regressor (or classifier+regressor) for template and parameter prediction
- **Param Smoother:** Applies EMA or linear interpolation; allows manual override
- **Renderer:** Executes selected templates with live parameters
- **GUI:** Qt-based interface for monitoring, sliders, and data collection
- **Data Collector:** Records feature vectors + current slider values during live "performances"

---

## 🛠 What You'll Build First (Scope)

Focus on a minimal working loop to allow for fast iteration:

- **CLI/Terminal Runtime:** Mode toggling (T/B), recording (R), quitting (Q); run via `python -m app.main run`
- **Qt GUI:**
  - Preview canvas
  - 6–8 parameter sliders
  - Template selector
  - Buttons (Start/Stop, Record Data, Save Dataset)
- **Feature Extractor:** Runs every 0.5–1s returning a compact numeric vector
- **Auto-Save Collector:** Records features + slider values every interval when "Record" is ON
- **Training Script:** Simple `scikit-learn` script (MLPRegressor or RandomForest)
- **Runtime:** Loads the model, predicts cadence-based parameters, and applies smoothing

---

## 💻 Dev Environment & Dependencies

**Recommended Python Version:** 3.10–3.11 (macOS)

```bash
# Setup
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Core Libraries
pip install numpy opencv-python sounddevice librosa scikit-learn joblib PySide6

# Optional ML/Hardware
pip install torch torchvision torchaudio  # For PyTorch experiments
```

> **Note:** For Apple Silicon, consider `tensorflow-macos` if using TensorFlow. Use `sounddevice` for cross-platform audio and `librosa` for feature extraction.

---

## 📂 Project Layout

```
audio-visual/
├── app/
│   ├── main.py           # CLI entry (run, collect, train)
│   ├── runtime.py        # Visualizer runtime with recording (CLI)
│   ├── data/
│   │   └── collector.py  # Feature collection to CSV
│   └── ml/
│       └── train_model.py# Simple training pipeline (optional)
├── utils/
│   └── video_recorder.py # Saves MP4 to recordings/
├── visualizer.py         # Original prototype (direct run)
├── requirements.txt
├── requirements-ml.txt   # Optional ML deps
├── README.md
├── CONCEPTUAL.md
└── .gitignore
```

---

## 📊 Data Collection Strategy

- Label time windows (0.5–1s), not individual frames
- Each row in your CSV should look like:
  ```
  [feature1, feature2, ...M] -> [param1, param2, ...N]
  ```

### Features to compute per window:
- **RMS:** Loudness
- **Spectral Centroid:** Brightness of sound
- **ZCR:** Zero Crossing Rate (noise/percussiveness)
- **Tempo:** Estimated BPM
- **Mel-Spectral Means:** Compact timbre information
- **Motion Energy:** Frame-to-frame video change
- **Average Brightness:** Visual ambient light
- **Face Detected:** Boolean or count

---

## 🧠 Training & Model Choice

- **Model:** `scikit-learn` MLPRegressor or RandomForestRegressor
- **Inputs:** Normalized feature vectors (use StandardScaler)
- **Workflow:**
  1. Collect 200–500 windows (POC) or 1000+ (Production)
  2. Run `train_model.py` to produce `param_model.joblib`
  3. Generate `model_metadata.json` to store feature order and scaler stats

---

## 🔄 Runtime Loop & Smoothing

The model predicts every 0.5–1s, while the renderer runs at 30–60 FPS.

### Smoothing Logic:
Use an Exponential Moving Average (EMA) to prevent visual jumps:
```
smoothed = α · predicted + (1 - α) · previous
```
(A smaller α, e.g., 0.15, results in smoother transitions).

### Frame Loop:
1. Compute features from the last 1s window
2. Run model prediction
3. Interpolate/Smooth values toward the new target
4. Render frame with current smoothed values

---

## 🎨 GUI Features & UX

- **Controls:**
  - Start/Stop
  - Template Dropdown
  - 6–10 human-readable sliders
  - CLI prototype hotkeys: T/B (mode), R (record), Q (quit)
- **Diagnostics:**
  - Live feature values
  - FPS counter
  - Model latency
  - Logging console
- **Manual Override:** If a user moves a slider manually, the system should prioritize that input over the ML prediction temporarily
- **Feedback:** Small visual indicators/flashes when the model predicts a major change

- **Recording:** In CLI prototype, press R to toggle MP4 recording (timestamped files in `recordings/`); a red "REC" indicator overlays frames while recording

---

## 🔌 Performance & Deployment Notes

### Raspberry Pi (Embedded)
- Use Pi 4/5 (4GB+ RAM)
- Convert models to TensorFlow Lite or ONNX
- Lower resolution (64–256px) for LED matrices (e.g., rpi-rgb-led-matrix)

### GPU / Large Scale
- Use Workstation + CUDA for heavier generators
- Renderer should utilize GLSL Shaders
- Handle multi-machine sync for massive LED walls

---

## 🧪 Development Workflow & Testing

- **Independent Testing:** Test if the audio extractor produces expected vectors before hooking up the model
- **Unit Tests:** Add tests for the feature normalizer to ensure model input stability
- **Demo Dataset:** Keep a small sample CSV in the repo for reproducibility

---

## 🚀 Next Steps & Roadmap

- **Short-term:** Qt GUI shell + 3 basic templates (particles, ribbons, metaballs)
- **Medium-term:** Template classifier (model predicts style + parameters) and Pi testing
- **Long-term:** GPU-backed renderer and Web-based remote control panel (WebSockets)

---

## Appendix: Visual Parameter List

Initial recommended parameters for mapping:

| Parameter | Range | Description |
|-----------|-------|-------------|
| `template_id` | 0..N | Template selection |
| `hue_shift` | 0..180 | Color adjustment |
| `contrast` | 0.5..2.0 | Visual contrast |
| `blur` | 0..50 | Blur effect intensity |
| `particle_density` | 0..1 | Number of particles |
| `particle_speed` | 0..2 | Particle movement speed |
| `flow_field_strength` | 0..1 | Force field influence |
| `effect_mix` | 0..1 | Original video vs. Visuals blend |