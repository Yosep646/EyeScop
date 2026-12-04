"""Prepare real BCCD blood-smear images using the published image split."""
from pathlib import Path
import subprocess,xml.etree.ElementTree as ET,shutil,json
from PIL import Image
ROOT=Path(__file__).resolve().parent
def prepare():
 src=ROOT/'datasets'/'BCCD_Dataset';dst=ROOT/'datasets'/'bccd_yolo'
 src.parent.mkdir(exist_ok=True)
 if not src.exists():subprocess.run(['git','clone','--depth','1','https://github.com/Shenggan/BCCD_Dataset.git',str(src)],check=True)
 names=['RBC','WBC','Platelets'];base=src/'BCCD';counts={}
 for split,original in [('train','train'),('val','val'),('test','test')]:
  ids=(base/'ImageSets'/'Main'/f'{original}.txt').read_text().split()
  if not ids:raise RuntimeError('Empty split')
  counts[split]=len(ids)
  for id in ids:
   im=base/'JPEGImages'/f'{id}.jpg';xml=base/'Annotations'/f'{id}.xml'
   for sub in ['images','labels']:(dst/sub/split).mkdir(parents=True,exist_ok=True)
   with Image.open(im) as pic:w,h=pic.size
   rows=[]
   for obj in ET.parse(xml).getroot().findall('object'):
    name=obj.findtext('name')
    if name not in names:raise ValueError(f'Unknown class {name}')
    b=obj.find('bndbox');x1,y1,x2,y2=[float(b.findtext(k)) for k in ['xmin','ymin','xmax','ymax']]
    x1,x2=max(0,x1-1),min(w,x2);y1,y2=max(0,y1-1),min(h,y2)
    if x2>x1 and y2>y1:rows.append(f'{names.index(name)} {(x1+x2)/2/w:.7f} {(y1+y2)/2/h:.7f} {(x2-x1)/w:.7f} {(y2-y1)/h:.7f}')
   shutil.copy2(im,dst/'images'/split/im.name);(dst/'labels'/split/f'{id}.txt').write_text('\n'.join(rows))
  if len(set(ids))!=len(ids):raise RuntimeError('Duplicate split entries')
 sets=[set(p.stem for p in (dst/'images'/s).glob('*.jpg')) for s in ['train','val','test']]
 if any(sets[i]&sets[j] for i,j in [(0,1),(0,2),(1,2)]):raise RuntimeError('Overlapping images')
 data=dst/'dataset.yaml';data.write_text(f'path: {dst.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames: [RBC, WBC, Platelets]\n')
 (dst/'provenance.json').write_text(json.dumps({'source':'https://github.com/Shenggan/BCCD_Dataset','commit':subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip(),'counts':counts,'limit':'Image split only; patient independence unknown'},indent=2))
 return data
if __name__=='__main__':print(prepare())
