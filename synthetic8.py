"""Stylized synthetic microscopy, not experimental data."""
import numpy as np
from scipy import ndimage as ndi
NAMES=['Animal / epithelial-like','Animal / muscle-like','Animal / blood-like','Animal / neural-like','Plant / epidermis-like','Plant / stomata-like','Plant / chloroplast-rich-like','Plant / root-like']
def generate(seed,k,size=128):
 if not 0<=k<8 or size<32: raise ValueError('Invalid class or image size')
 r=np.random.default_rng(seed); y,x=np.mgrid[:size,:size]; a=np.full((size,size),.22); mask=np.zeros((size,size),np.uint8); ids=np.zeros_like(mask,dtype=np.int32); organ=np.zeros_like(mask); idx=0
 step=16 if k!=2 else 12
 for cy in range(step//2,size,step):
  for cx in range(step//2,size,step):
   if r.random()<.15:continue
   u=x-cx-r.uniform(-1.5,1.5);v=y-cy-r.uniform(-1.5,1.5);th=r.uniform(-.35,.35); U=u*np.cos(th)+v*np.sin(th);V=-u*np.sin(th)+v*np.cos(th)
   aa,bb={1:(7,3),2:(4.6,4.6),3:(4.5,4.5),7:(4.4,7)}.get(k,(6,6)); aa*=r.uniform(.85,1.1);bb*=r.uniform(.85,1.1)
   power=6 if k in (4,6,7) else 2; d=abs(U/aa)**power+abs(V/bb)**power; body=d<1; nuc=((U-r.uniform(-1,1))/2.3)**2+((V-r.uniform(-1,1))/2.1)**2<1
   if k==2:nuc=np.zeros_like(body); body=d<1
   if k==3:body|=((abs(U)<.9)&(abs(V)<7))|((abs(V)<.8)&(abs(U)<7))
   if k==5:
    body=(((U-3)/2.4)**2+(V/6)**2<1)|(((U+3)/2.4)**2+(V/6)**2<1);nuc=(((U-3)/1.4)**2+(V/2)**2<1)|(((U+3)/1.4)**2+(V/2)**2<1)
   idx+=1;ids[body]=idx;mask[body]=1;a[body]=r.uniform(.48,.68);a[(d>.72)&body]=r.uniform(.78,.95)
   if k==2:a[(d<.30)&body]=r.uniform(.30,.42)
   if k==6:
    for dx,dy in [(-3,-3),(3,-3),(-3,3),(3,3)]:
     q=((U-dx)**2+(V-dy)**2<1.6)&body;organ[q]=1;a[q]=.35
   mask[nuc&body]=2;a[nuc&body]=r.uniform(.07,.16)
 a=ndi.gaussian_filter(a,r.uniform(.3,.65))+r.normal(0,r.uniform(.015,.035),a.shape)
 return np.clip(a,0,1).astype('float32'),mask,ids,organ
