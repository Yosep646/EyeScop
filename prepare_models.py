from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parent
if not (root/'model.pt').is_file():subprocess.run([sys.executable,'train.py','--epochs','20'],cwd=root,check=True)
if not (root/'types.joblib').is_file():subprocess.run([sys.executable,'lab.py'],cwd=root,check=True)

if not (root/'grid_detector.pt').is_file():subprocess.run([sys.executable,'grid_detector.py'],cwd=root,check=True)
