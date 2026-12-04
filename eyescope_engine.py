from lab import *
from PIL import Image,ImageDraw
from matplotlib import colormaps
from skimage.segmentation import find_boundaries
import time,threading,tempfile,csv
LOCK=threading.RLock()
torch.set_num_threads(2)
MODEL=load(ROOT/'model.pt')
CLASSIFIER=joblib.load(ROOT/'types.joblib')
YOLO=None
NAMES=['Epitelial','Muscular','Sanguínea','Nerviosa','Epidermis','Estomas','Rica en cloroplastos','Raíces']
def sample(kind,seed):return (generate(int(seed),NAMES.index(kind))[0]*255).astype(np.uint8)
def gray(image):
 if image is None:raise ValueError('Importa una imagen o genera una muestra.')
 a=np.asarray(Image.fromarray(np.asarray(image)).convert('L'),dtype=np.float32)
 if min(a.shape)<8 or max(a.shape)>1024:raise ValueError('Usa una imagen de 8 a 1024 píxeles por dimensión.')
 return a/255
def analyze_2d(image,threshold=.5,opacity=.2,scale=0,source='Simulación',blur=0,illum=1,noise=0):
 a=focus(gray(image),float(blur),float(illum),float(noise));t=time.perf_counter()
 with LOCK:
  p=analyze(MODEL,a,float(threshold));labels=instances(p,float(threshold));rows=measure(labels,float(scale) or None);name,scores=classify(a,CLASSIFIER);n=objects(p,threshold)
 if np.std(a)<.025:name='Incierta / desconocida'
 original=np.repeat((a*255).astype(np.uint8)[...,None],3,axis=2)
 overlay=original.copy();mask=labels>0
 overlay[mask]=(overlay[mask]*(1-opacity)+np.array([57,234,171])*opacity).astype(np.uint8)
 overlay[find_boundaries(labels,mode='inner')]=[57,234,171]
 overlay[find_boundaries(p[2]>=threshold,mode='inner')]=[255,201,100]
 heat=(colormaps['magma'](p[2])[...,:3]*255).astype(np.uint8)
 model2d=(np.zeros_like(original)+[12,23,35]).astype(np.uint8)
 for r in rows:
  ix=labels==r['id'];r['score']=float(p[1:,ix].sum(0).mean());model2d[ix]=[42,130,113]
 model2d[find_boundaries(labels,mode='inner')]=[93,240,191];model2d[p[2]>=threshold]=[244,196,106]
 pic=Image.fromarray(model2d);d=ImageDraw.Draw(pic)
 for r in rows:d.text((r['x'],r['y']),str(r['id']),fill='white',anchor='mm')
 report=dict(source=source,domain='Entrenamiento sintético; imágenes externas no validadas',classification=name,score=float(scores.max()),cells=rows,nuclei=n,elapsed_ms=(time.perf_counter()-t)*1000)
 return dict(original=original,overlay=overlay,heat=heat,model2d=np.array(pic),labels=labels,report=report)
def inspect(result,x,y):
 if not result:return None,'Ejecuta el análisis primero.'
 labels=result['labels'];x,y=int(x),int(y)
 if not(0<=x<labels.shape[1] and 0<=y<labels.shape[0]):return None,'Fuera de la imagen.'
 label=int(labels[y,x]);row=next((r for r in result['report']['cells'] if r['id']==label),None)
 if not row:return None,'Fondo / región sin instancia.'
 yy,xx=np.where(labels==label);crop=result['overlay'][max(0,yy.min()-4):yy.max()+5,max(0,xx.min()-4):xx.max()+5]
 return crop,f"### Instancia #{label}\nÁrea: {row['area_px']} px² · Perímetro: {row['perimeter_px']:.2f} px\n\nCircularidad: {row['circularity']:.3f} · Excentricidad: {row['eccentricity']:.3f}"
def export(result):
 folder=Path(tempfile.mkdtemp(prefix='eyescope_'));report=result['report'];rows=report['cells'];j=folder/'analysis.json';j.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8');c=folder/'cells.csv'
 keys=list(rows[0]) if rows else ['id','x','y','area_px','perimeter_px','circularity','eccentricity','score']
 with c.open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
 return str(c),str(j)
def yolo_detect(image,confidence=.35,iou=.5):
 global YOLO
 if image is None:raise ValueError('Activa la cámara o carga una imagen.')
 path=ROOT/'weights'/'cells.pt'
 if not path.is_file():raise RuntimeError('Faltan pesos celulares especializados: weights/cells.pt. Entrena con train_yolo.py.')
 with LOCK:
  if YOLO is None:
   from ultralytics import YOLO as Detector
   YOLO=Detector(str(path))
  t=time.perf_counter();rgb=np.asarray(Image.fromarray(np.asarray(image)).convert('RGB'));r=YOLO.predict(rgb[:,:,::-1].copy(),conf=float(confidence),iou=float(iou),verbose=False,imgsz=640)[0];dt=(time.perf_counter()-t)*1000
  rows=[[int(k),str(r.names[int(c)]),round(float(s),3),*[round(float(x),1) for x in b]] for k,(b,c,s) in enumerate(zip(r.boxes.xyxy.cpu().numpy(),r.boxes.cls.cpu().numpy(),r.boxes.conf.cpu().numpy()),1)]
 return r.plot()[:,:,::-1].copy(),rows,f'{len(rows)} candidatos · {dt:.1f} ms'
