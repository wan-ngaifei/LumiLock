import os,sys,json,time,csv,hashlib,subprocess,argparse
from pathlib import Path
import numpy as np,cv2,torch
from torch import nn
import torch.nn.functional as F
from location import ROOT, RUN
OUT=RUN;sys.path.insert(0,str(ROOT));torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.35)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def feasible(x):
 x=x.detach().clamp(-2,3);lo=torch.full((1,3,1,1),-4.,device=x.device);hi=-lo
 for _ in range(40):
  mid=(lo+hi)/2;m=(x+mid).clamp(0,1).mean((2,3),keepdim=True);lo=torch.where(m<.5,mid,lo);hi=torch.where(m>=.5,mid,hi)
 return (x+(lo+hi)/2).clamp(0,1)
def quantize(x):
 a=np.rint(x.detach().cpu().numpy()[0].transpose(1,2,0)*255).astype(np.int32)
 for ch in range(3):
  v=a[:,:,ch].copy().ravel();d=int(127.5*len(v))-int(v.sum())
  while d:
   ix=np.flatnonzero(v<255 if d>0 else v>0)[:abs(d)];step=1 if d>0 else -1;v[ix]+=step;d-=step*len(ix)
  a[:,:,ch]=v.reshape(a.shape[:2])
 return a.astype('uint8')
def tensor(a):return torch.tensor(a.transpose(2,0,1).copy(),device='cuda',dtype=torch.float32)[None]/255
def linear(x):return torch.where(x<=.04045,x/12.92,((x+.055)/1.055).clamp_min(1e-8)**2.4)
def srgb(x):return torch.where(x<=.0031308,12.92*x,1.055*x.clamp_min(1e-8)**(1/2.4)-.055)
def angle(R,G):
 delta=R@G.transpose(-1,-2);cos=(delta.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2
 return torch.rad2deg(torch.acos(cos.clamp(-1+1e-7,1-1e-7)))
class OpticalProxy(nn.Module):
 def __init__(self,images):
  super().__init__();base=linear(images['off']);gray=linear(images['gray']);gain=((gray-base)/linear(torch.tensor(.5,device='cuda'))).clamp(0,5)
  coords=[]
  for name in ['ramp_x','ramp_y']:
   ratio=((linear(images[name])-base)/(gain+1e-6)).clamp(0,1);w=gain/(gain.sum(1,keepdim=True)+1e-6);coords.append((srgb(ratio)*w).sum(1))
  grid=torch.stack(coords,-1)*2-1;self.register_buffer('grid',grid);self.base=nn.Parameter(base);self.gain=nn.Parameter(gain);self.register_buffer('mask',(gain.sum(1,keepdim=True)>.002).float())
 def features(self,pattern):
  assert list(pattern.shape)==[1,3,40,40],f'Invalid proxy pattern shape {pattern.shape}'
  slide=F.interpolate(pattern,size=(1000,1000),mode='nearest');axis=torch.arange(-28,29,device=slide.device,dtype=slide.dtype);k=torch.exp(-.5*(axis/7)**2);k=k/k.sum();slide=F.conv2d(F.pad(slide,(28,28,0,0),mode='reflect'),k[None,None,None,:].expand(3,1,1,-1),groups=3);slide=F.conv2d(F.pad(slide,(0,0,28,28),mode='reflect'),k[None,None,:,None].expand(3,1,-1,1),groups=3)
  q=torch.round(slide*255)/255;slide=slide+(q-slide).detach()
  return F.grid_sample(linear(slide),self.grid,align_corners=False,padding_mode='zeros')
 def forward(self,p):return srgb((self.base+self.gain.clamp_min(0)*self.features(p)*self.mask).clamp(0,1)).clamp(0,1)
 def fit(self,pairs,steps):
  self.requires_grad_(True);cached=[(self.features(p).detach(),im) for p,im in pairs];opt=torch.optim.Adam(self.parameters(),lr=.005)
  for j in range(steps):
   f,im=cached[j%len(cached)];pred=srgb((self.base+self.gain.clamp_min(0)*f*self.mask).clamp(0,1)).clamp(0,1);loss=((pred-im)**2).mean()+.0001*self.gain.square().mean();opt.zero_grad();loss.backward();opt.step()
  self.requires_grad_(False)
def trust_project(x,anchor,radius):
 low=(anchor-radius).clamp(0,1);high=(anchor+radius).clamp(0,1);lo=torch.full((1,3,1,1),-4.,device=x.device);hi=-lo
 for _ in range(40):
  mid=(lo+hi)/2;z=torch.maximum(low,torch.minimum(high,x.detach()+mid));mask=z.mean((2,3),keepdim=True)<.5;lo=torch.where(mask,mid,lo);hi=torch.where(mask,hi,mid)
 return torch.maximum(low,torch.minimum(high,x.detach()+(lo+hi)/2))
def trust_quantize(x,anchor):
 a=quantize(anchor).astype('int32');v=np.rint(x.detach().cpu().numpy()[0].transpose(1,2,0)*255).astype('int32');low=np.maximum(a-38,0);high=np.minimum(a+38,255);v=np.maximum(low,np.minimum(high,v))
 for ch in range(3):
  flat=v[:,:,ch].copy().ravel();l=low[:,:,ch].ravel();h=high[:,:,ch].ravel();diff=int(127.5*len(flat))-int(flat.sum())
  while diff:
   ix=np.flatnonzero(flat<h if diff>0 else flat>l)[:abs(diff)];assert len(ix);step=1 if diff>0 else -1;flat[ix]+=step;diff-=step*len(ix)
  v[:,:,ch]=flat.reshape(v.shape[:2])
 assert abs(v-a).max()<=38
 return tensor(v.astype('uint8'))
def eot(image,c):return image
