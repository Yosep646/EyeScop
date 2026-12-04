"""Train official YOLOv8n on BCCD; export CPU-friendly ONNX and actual metrics."""
import json,shutil,argparse
from pathlib import Path
from prepare_bccd import prepare
ROOT=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=25);p.add_argument('--device',default='cpu');a=p.parse_args()
 from ultralytics import YOLO
 import torch
 torch.set_num_threads(2)
 data=prepare();m=YOLO('yolov8n.pt')
 m.train(data=str(data),epochs=a.epochs,imgsz=320,batch=8,device=a.device,workers=0,seed=42,project=str(ROOT/'runs'/'bccd'),name='train',exist_ok=True,plots=False)
 best=Path(m.trainer.best)
 if not best.is_file():raise RuntimeError('Missing trained checkpoint')
 m=YOLO(str(best));v=m.val(data=str(data),split='test',imgsz=320,device=a.device,workers=0,plots=False)
 dest=ROOT/'weights';dest.mkdir(exist_ok=True)
 onnx=m.export(format='onnx',imgsz=320,opset=12,simplify=False,dynamic=False,nms=False,device='cpu')
 shutil.copy2(onnx,dest/'blood_yolo.onnx')
 (dest/'blood_metrics.json').write_text(json.dumps({'model':'Ultralytics YOLOv8n','domain':'BCCD blood smear only','classes':m.names,'imgsz':320,'epochs':a.epochs,'precision':float(v.box.mp),'recall':float(v.box.mr),'mAP50':float(v.box.map50),'mAP50_95':float(v.box.map),'provenance':json.loads((data.parent/'provenance.json').read_text())},indent=2))
 print((dest/'blood_metrics.json').read_text(),flush=True)
if __name__=='__main__':main()
