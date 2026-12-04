from core import *
from pathlib import Path
import json,joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report,confusion_matrix
from skimage.segmentation import watershed
from skimage.measure import regionprops
from synthetic8 import NAMES as CLASSES, generate as generate_full
ROOT=Path(__file__).parent
def generate(seed,k,size=128):return generate_full(seed,k,size)[:2]
def features(a):
 b=a>.35;lab,n=ndi.label(b);props=[p for p in regionprops(lab) if p.area>8];v=np.array([[p.area,p.eccentricity,p.solidity,p.extent,p.axis_major_length/max(p.axis_minor_length,1)] for p in props]);s=np.r_[v.mean(0),v.std(0)] if len(v) else np.zeros(10);gy,gx=np.gradient(a);return np.r_[s,b.mean(),np.mean(a<.18),np.std(a),np.mean(abs(gx)),np.mean(abs(gy)),np.quantile(a,[.1,.5,.9])]
def train_types():
 def ds(start,n):return np.array([features(generate(start+i,k)[0]) for k in range(8) for i in range(n)]),np.repeat(np.arange(8),n)
 x,y=ds(110000,40);v,t=ds(130000,15);m=RandomForestClassifier(n_estimators=80,random_state=42,n_jobs=2).fit(x,y);pred=m.predict(v);joblib.dump(m,ROOT/'types.joblib');res={'domain':'synthetic only','train':len(y),'test':len(t),'report':classification_report(t,pred,target_names=CLASSES,output_dict=True,zero_division=0),'confusion':confusion_matrix(t,pred).tolist()};(ROOT/'type_metrics.json').write_text(json.dumps(res,indent=2));return res
def classify(a,m):
 s=m.predict_proba(features(a)[None])[0];return CLASSES[int(s.argmax())] if s.max()>=.7 else 'Incierta',s
def instances(p,threshold=.5):
 mask=p.argmax(0)>0;nuc,_=ndi.label((p[2]>=threshold)&mask);markers=np.zeros(mask.shape,np.int32);index=0
 for reg in regionprops(nuc):
  if reg.area>=3:index+=1;markers[nuc==reg.label]=index
 dist=ndi.distance_transform_edt(mask);components,n=ndi.label(mask)
 for i in range(1,n+1):
  region=components==i
  if region.sum()>=8 and not markers[region].any():
   index+=1;markers[np.unravel_index(np.argmax(dist*region),mask.shape)]=index
 return watershed(-dist,markers,mask=mask)
def measure(labels,scale=None):
 rows=[]
 for p in regionprops(labels):
  if p.area<8:continue
  row=dict(id=int(p.label),x=float(p.centroid[1]),y=float(p.centroid[0]),area_px=int(p.area),perimeter_px=float(p.perimeter),eccentricity=float(p.eccentricity),circularity=float(4*np.pi*p.area/max(p.perimeter**2,1)))
  if scale:row.update(area_um2=float(p.area*scale**2),perimeter_um=float(p.perimeter*scale))
  rows.append(row)
 return rows
def analyze(m,a,threshold=.5):
 h,w=a.shape;p=np.zeros((3,h,w),np.float32);weights=np.zeros((h,w),np.float32)
 for y in sorted(set(list(range(0,max(1,h-63),48))+[max(0,h-64)])):
  for x in sorted(set(list(range(0,max(1,w-63),48))+[max(0,w-64)])):
   t=a[y:y+64,x:x+64];th,tw=t.shape;q,c=infer(m,np.pad(t,((0,64-th),(0,64-tw)),mode='edge'));p[:,y:y+th,x:x+tw]+=q[:,:th,:tw];weights[y:y+th,x:x+tw]+=1
 return p/weights
def focus(a,blur=0,illum=1,noise=0,seed=1):
 return np.clip(ndi.gaussian_filter(a,blur)*illum+np.random.default_rng(seed).normal(0,noise,a.shape),0,1).astype(np.float32)
if __name__=='__main__':print(train_types()['report']['accuracy'])
