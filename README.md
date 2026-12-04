# EyeScope AI — Biological Research Studio

Python local research workstation for animal and plant microscopy. This repository is a partial source publication; the complete EyeScope ZIP contains the existing NanoGuard scientific modules and trained synthetic weights. Copy the full extracted project into this repository to reproduce the tested application.

## Run locally

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe server.py --port 7860
```

Open http://127.0.0.1:7860.

The 2D laboratory uses actual PyTorch inference on models trained with synthetic data. Experimental accuracy is not established. YOLO requires trusted specialized weights at `weights/cells.pt`; generic COCO weights are not used for cellular inference. The laptop camera alone cannot resolve microscopic cells. Physical camera tests and YOLO training remain pending.

The full distribution includes the previous desktop modules (`main.py`).
