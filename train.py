from lab import *
import argparse
def dataset(start,n):
 a=[(*generate(start+i,k,64),k//4) for k in range(8) for i in range(n)]
 return torch.tensor(np.stack([v[0] for v in a]))[:,None],torch.tensor(np.stack([v[1] for v in a])).long(),torch.tensor([v[2] for v in a])
def evaluate(m,ds):
 m.eval();cm=torch.zeros(3,3,dtype=torch.long);correct=0
 with torch.no_grad():
  for x,y,c in zip(*(v.split(16) for v in ds)):
   z,k=m(x);cm+=torch.bincount((y*3+z.argmax(1)).flatten(),minlength=9).reshape(3,3);correct+=(k.argmax(1)==c).sum().item()
 d=cm.diag().float();return {'accuracy':correct/len(ds[0]),'dice':(2*d/(cm.sum(0)+cm.sum(1)).clamp(min=1)).tolist(),'confusion':cm.tolist()}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=20);args=ap.parse_args();torch.manual_seed(42);torch.set_num_threads(2)
 tr=dataset(150000,24);va=dataset(160000,8);te=dataset(170000,12);m=load(ROOT/'model.pt') if (ROOT/'model.pt').exists() else Net();opt=torch.optim.AdamW(m.parameters(),lr=.002);best=-1;hist=[]
 for epoch in range(args.epochs):
  m.train();losses=[]
  for ids in torch.randperm(len(tr[0])).split(16):
   x,y,c=[v[ids] for v in tr];z,k=m(x);loss=nn.functional.cross_entropy(z,y,weight=torch.tensor([1.,1.,4.]))+nn.functional.cross_entropy(k,c);opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
  v=evaluate(m,va);score=np.mean(v['dice'][1:]);hist.append({'epoch':epoch+1,'loss':float(np.mean(losses)),**v});print(hist[-1],flush=True)
  if score>best:best=score;torch.save(m.state_dict(),ROOT/'model.pt')
 result={'synthetic_only':True,'train':192,'validation':64,'test':96,'history':hist,'test_metrics':evaluate(load(ROOT/'model.pt'),te)};(ROOT/'metrics.json').write_text(json.dumps(result,indent=2));print(result['test_metrics'],flush=True)
if __name__=='__main__':main()
