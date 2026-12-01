"""Exact 40x40 RGB mean and integer trust-region constraints."""
import numpy as np
import torch

SIZE=40
def project_mean(x,anchor=None,radius=38/255):
 low=torch.zeros_like(x) if anchor is None else (anchor-radius).clamp(0,1)
 high=torch.ones_like(x) if anchor is None else (anchor+radius).clamp(0,1)
 with torch.no_grad():
  a=torch.full((1,3,1,1),-4.,device=x.device);b=-a
  for _ in range(42):
   mid=(a+b)/2;z=torch.maximum(low,torch.minimum(high,x.detach()+mid));below=z.mean((2,3),keepdim=True)<.5;a=torch.where(below,mid,a);b=torch.where(below,b,mid)
  return torch.maximum(low,torch.minimum(high,x.detach()+(a+b)/2))
def quantize(x,anchor=None):
 if isinstance(x,torch.Tensor):x=x.detach().cpu().numpy()[0].transpose(1,2,0)*255
 a=np.asarray(x,float);assert a.shape==(40,40,3)
 lo=np.zeros_like(a,dtype=int) if anchor is None else np.maximum(np.asarray(anchor,int)-38,0)
 hi=np.full_like(lo,255) if anchor is None else np.minimum(np.asarray(anchor,int)+38,255)
 out=np.maximum(lo,np.minimum(hi,np.rint(a).astype(int)))
 for c in range(3):
  v=out[:,:,c].reshape(-1).copy();l=lo[:,:,c].ravel();h=hi[:,:,c].ravel();d=204000-int(v.sum())
  while d:
   ids=np.flatnonzero(v<h if d>0 else v>l)[:abs(d)];assert len(ids),'infeasible mean/trust constraints';sgn=1 if d>0 else -1;v[ids]+=sgn;d-=sgn*len(ids)
  out[:,:,c]=v.reshape(40,40)
 out=out.astype(np.uint8);assert np.array_equal(out.sum((0,1)),[204000]*3)
 if anchor is not None:assert abs(out.astype(int)-anchor.astype(int)).max()<=38
 return out
def gray():return quantize(np.full((40,40,3),127.5))
def random_pattern(rng):return quantize(project_mean(torch.tensor(rng.random((1,3,40,40)),dtype=torch.float32)))
def tensor(rgb,device):return torch.as_tensor(np.asarray(rgb).copy(),device=device,dtype=torch.float32).permute(2,0,1)[None]/255
