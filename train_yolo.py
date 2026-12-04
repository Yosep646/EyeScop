"""Train a cell-specific YOLO detector from an independently annotated dataset."""
import argparse, shutil
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--base',default='yolo11n.pt');p.add_argument('--epochs',type=int,default=80);p.add_argument('--device',default='cpu');a=p.parse_args()
    from ultralytics import YOLO
    data=Path(a.data).resolve(); assert data.is_file(), 'Dataset YAML missing'
    model=YOLO(a.base);model.train(data=str(data),epochs=a.epochs,imgsz=640,device=a.device,seed=42,project='runs/eyescope',name='cells'); best=Path(model.trainer.best); assert best.is_file()
    target=Path(__file__).parent/'weights'/'cells.pt';target.parent.mkdir(exist_ok=True);shutil.copy2(best,target); print('Weights:',target)
    model=YOLO(str(target));model.val(data=str(data),split='test',device=a.device)
if __name__=='__main__':main()
