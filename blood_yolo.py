"""Official YOLOv8 exported ONNX inference, blood cells only."""
from pathlib import Path
import cv2,numpy as np,time,threading
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parent
MODEL=ROOT/'weights'/'blood_yolo.onnx'
NET=None
LOCK=threading.Lock()
NAMES=['Glóbulo rojo','Glóbulo blanco','Plaqueta']
def detect(image,confidence=.35,iou=.5):
 global NET
 if image is None:raise ValueError('Importa una imagen o activa la cámara.')
 if not MODEL.is_file():raise RuntimeError('YOLO sanguíneo aún no tiene pesos exportados. Consulta el entrenamiento en GitHub Actions.')
 im=Image.fromarray(np.asarray(image)).convert('RGB');im.thumbnail((1024,1024));rgb=np.array(im);h,w=rgb.shape[:2]
 if min(h,w)<8:raise ValueError('Imagen demasiado pequeña.')
 t=time.perf_counter();ratio=min(320/w,320/h);nw,nh=max(1,round(w*ratio)),max(1,round(h*ratio));left,top=(320-nw)//2,(320-nh)//2
 canvas=np.full((320,320,3),114,np.uint8);canvas[top:top+nh,left:left+nw]=cv2.resize(rgb,(nw,nh))
 blob=cv2.dnn.blobFromImage(canvas,1/255,(320,320),swapRB=False)
 with LOCK:
  if NET is None:NET=cv2.dnn.readNetFromONNX(str(MODEL))
  NET.setInput(blob);p=NET.forward()[0].T
 if p.ndim!=2 or p.shape[1]!=7:raise RuntimeError('Formato ONNX incompatible.')
 boxes=[];scores=[];classes=[]
 for row in p:
  cls=int(np.argmax(row[4:]));s=float(row[4+cls])
  if s<float(confidence):continue
  x,y,bw,bh=row[:4];x1=max(0,(x-bw/2-left)/ratio);y1=max(0,(y-bh/2-top)/ratio);x2=min(w,(x+bw/2-left)/ratio);y2=min(h,(y+bh/2-top)/ratio)
  if x2>x1 and y2>y1:boxes.append([float(x1),float(y1),float(x2-x1),float(y2-y1)]);scores.append(s);classes.append(cls)
 kept=[]
 for cls in range(3):
  ids=[i for i,c in enumerate(classes) if c==cls]
  if ids:kept.extend(ids[int(j)] for j in np.asarray(cv2.dnn.NMSBoxes([boxes[i] for i in ids],[scores[i] for i in ids],float(confidence),float(iou))).reshape(-1))
 pic=Image.fromarray(rgb);d=ImageDraw.Draw(pic);rows=[]
 for n,i in enumerate(sorted(kept,key=lambda j:scores[j],reverse=True),1):
  x,y,bw,bh=boxes[i];X,Y=x+bw,y+bh;c=classes[i];s=scores[i];color=['#48e8ba','#b59ae8','#f5cb72'][c]
  d.rectangle((x,y,X,Y),outline=color,width=2);d.text((x,max(0,y-12)),f'{NAMES[c]} {s:.2f}',fill=color);rows.append([n,NAMES[c],round(s,3),round(x,1),round(y,1),round(X,1),round(Y,1)])
 return np.array(pic),rows,f'{len(rows)} candidatos · {(time.perf_counter()-t)*1000:.0f} ms · YOLOv8n BCCD · exclusivamente frotis sanguíneos; no diagnóstico.'
