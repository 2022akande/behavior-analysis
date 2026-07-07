# Passenger State Recognition — Airline Demo

Real-time facial behavioral-state recognition aimed at airline cabin use:
detects a face and classifies it as **calm / anxious / agitated / sleeping**,
with temporal smoothing and a live confidence UI.

> **Demonstration only** — assistive framing (cabin-crew awareness), no
> identity recognition, no images stored. Not a medical or security device.

Design doc: [docs/TDD-expression-recognition.md](docs/TDD-expression-recognition.md)

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\pip install -r requirements.txt

# 1. Data: FER-2013 (remapped) + eyes-closed source for `sleeping`
.venv\Scripts\python src\prepare_data.py --fer --eyes-dir data\raw\cew

# 2. Train (baseline, then primary model)
.venv\Scripts\python src\train.py --config configs\train_resnet18.yaml
.venv\Scripts\python src\train.py --config configs\train_effnet_b0.yaml

# 3. Evaluate -> docs/eval-report.md
.venv\Scripts\python src\evaluate.py --checkpoint models\efficientnet_b0\best.pt

# 4. Export + live demo
.venv\Scripts\python src\export_onnx.py --checkpoint models\efficientnet_b0\best.pt
.venv\Scripts\python src\demo.py --model models\efficientnet_b0\best.pt
```

Trained and benchmarked entirely on a GTX 1660 SUPER (6 GB) / i5-9400F / 16 GB RAM.
