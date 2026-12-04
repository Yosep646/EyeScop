import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn
SIZE=64
class Net(nn.Module):
 def __init__(self):
  super().__init__(); self.a=nn.Sequential(nn.Conv2d(1,12,5,padding=2),nn.BatchNorm2d(12),nn.ReLU(),nn.Conv2d(12,24,3,padding=1),nn.BatchNorm2d(24),nn.ReLU()); self.b=nn.Sequential(nn.Conv2d(24,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU()); self.out=nn.Conv2d(56,3,1); self.cls=nn.Linear(32,2)
 def forward(self,x):
  a=self.a(x); b=self.b(nn.functional.max_pool2d(a,2)); return self.out(torch.cat([a,nn.functional.interpolate(b,scale_factor=2,mode='nearest')],1)),self.cls(b.mean((2,3)))
def load(path):
 m=Net(); m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)); return m.eval()
@torch.no_grad()
def infer(m,img):
 z,c=m(torch.tensor(img[None,None],dtype=torch.float32)); return z.softmax(1)[0].numpy(),c.softmax(1)[0].numpy()
def objects(p,threshold=.5):
 labels,n=ndi.label(p[2]>=threshold); out=[]
 for i in range(1,n+1):
  yy,xx=np.where(labels==i)
  if len(xx)>=3: out.append(dict(x=float(xx.mean()),y=float(yy.mean()),area=int(len(xx)),score=float(p[2,yy,xx].mean())))
 return out
