"""Single-stage grid detector inspired by YOLO, not Ultralytics YOLO.
Train only on synthetic candidate-cell boxes; never claim experimental validation.
"""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image, ImageDraw
from synthetic8 import generate
import time
ROOT=Path(__file__).resolve().parent
SIZE=128
GRID=16

class GridDetector(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for a,b in [(1,12),(12,24),(24,40)]:
            layers.extend([nn.Conv2d(a,b,3,stride=2,padding=1),nn.BatchNorm2d(b),nn.SiLU(),nn.Conv2d(b,b,3,padding=1),nn.BatchNorm2d(b),nn.SiLU()])
        self.net=nn.Sequential(*layers,nn.Conv2d(40,5,1))
    def forward(self,x):return self.net(x).permute(0,2,3,1)

def dataset(start,n):
    ims=[]; targets=[]
    for k in range(8):
        for i in range(n):
            a,_,ids,_=generate(start+i,k,SIZE)
            target=np.zeros((GRID,GRID,5),np.float32)
            for label in np.unique(ids):
                if label==0:continue
                y,x=np.where(ids==label)
                if len(x)<8:continue
                cx=(x.min()+x.max()+1)/2/8;cy=(y.min()+y.max()+1)/2/8
                ix=min(GRID-1,int(cx));iy=min(GRID-1,int(cy))
                target[iy,ix]=[1,cx-ix,cy-iy,(x.max()-x.min()+1)/32,(y.max()-y.min()+1)/32]
            ims.append(a);targets.append(target)
    return torch.tensor(np.stack(ims))[:,None],torch.tensor(np.stack(targets))

def train():
    torch.manual_seed(42);torch.set_num_threads(2)
    x,y=dataset(210000,20);vx,vy=dataset(220000,5)
    model=GridDetector();opt=torch.optim.AdamW(model.parameters(),lr=.003)
    best=float("inf")
    def loss(p,t):
        pos=t[...,0]>0
        obj=nn.functional.binary_cross_entropy_with_logits(p[...,0],t[...,0],pos_weight=torch.tensor(3.))
        box=nn.functional.smooth_l1_loss(p[...,1:][pos].sigmoid(),t[...,1:][pos])
        return obj+5*box
    for epoch in range(24):
        model.train()
        for ids in torch.randperm(len(x)).split(16):
            l=loss(model(x[ids]),y[ids]);opt.zero_grad();l.backward();opt.step()
        model.eval()
        with torch.no_grad(): val=float(loss(model(vx),vy))
        print(f"Grid detector synthetic epoch {epoch+1}/24 validation loss {val:.4f}",flush=True)
        if val<best:
            best=val;torch.save(model.state_dict(),ROOT/"grid_detector.pt")
    model.load_state_dict(torch.load(ROOT/"grid_detector.pt",weights_only=True,map_location="cpu"))
    model.eval()
    with torch.no_grad():
        p=model(vx)[...,0].sigmoid()>=.35;t=vy[...,0]>0
        tp=int((p&t).sum());fp=int((p&~t).sum());fn=int((~p&t).sum())
    print(f"Grid occupancy validation (not detection mAP): TP={tp} FP={fp} FN={fn}",flush=True)

_MODEL=None
def detect(image,confidence=.35,iou=.5):
    global _MODEL
    if image is None:raise ValueError("Importa una imagen o activa la cámara.")
    rgb=np.array(Image.fromarray(np.asarray(image)).convert("RGB"))
    if max(rgb.shape[:2])>2048 or min(rgb.shape[:2])<8:raise ValueError("Dimensiones admitidas: 8 a 2048 píxeles.")
    if _MODEL is None:
        _MODEL=GridDetector();_MODEL.load_state_dict(torch.load(ROOT/"grid_detector.pt",map_location="cpu",weights_only=True));_MODEL.eval()
    t=time.perf_counter()
    h,w=rgb.shape[:2]
    gray=np.asarray(Image.fromarray(rgb).convert("L").resize((SIZE,SIZE)),dtype=np.float32)/255
    with torch.inference_mode(): p=_MODEL(torch.from_numpy(gray)[None,None]).sigmoid()[0].numpy()
    boxes=[]
    for y,x in zip(*np.where(p[...,0]>=float(confidence))):
        score,dx,dy,bw,bh=p[y,x];cx=(x+dx)*8;cy=(y+dy)*8
        x1=max(0,(cx-bw*16)*w/SIZE);x2=min(w,(cx+bw*16)*w/SIZE)
        y1=max(0,(cy-bh*16)*h/SIZE);y2=min(h,(cy+bh*16)*h/SIZE)
        if x2>x1 and y2>y1:boxes.append((float(score),float(x1),float(y1),float(x2),float(y2)))
    def overlap(a,b):
        _,x,y,X,Y=a;_,u,v,U,V=b
        inter=max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,v))
        return inter/max(1e-8,(X-x)*(Y-y)+(U-u)*(V-v)-inter)
    kept=[]
    for b in sorted(boxes,reverse=True):
        if all(overlap(b,k)<=float(iou) for k in kept):kept.append(b)
    pic=Image.fromarray(rgb);d=ImageDraw.Draw(pic);rows=[]
    for i,(s,x,y,X,Y) in enumerate(kept,1):
        d.rectangle((x,y,X,Y),outline="#48e8ba",width=max(1,round(w/320)));d.text((x,max(0,y-11)),f"{i} {s:.2f}",fill="#48e8ba")
        rows.append([i,"Célula candidata",round(s,3),round(x,1),round(y,1),round(X,1),round(Y,1)])
    ms=(time.perf_counter()-t)*1000
    return np.array(pic),rows,f"{len(rows)} candidatos · {ms:.0f} ms · Detector tipo YOLO propio, entrenamiento sintético; sin validación real."
if __name__=="__main__":train()
