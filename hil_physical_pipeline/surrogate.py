import numpy as np,torch
from torch import nn
import torch.nn.functional as F
class OpticalProxy(nn.Module):
 """Per-pixel affine response in fitted power-law light space; fixed UV/mask."""
 def __init__(self,base,gain,uv,mask,gamma,device='cpu'):
  super().__init__();self.base=nn.Parameter(torch.tensor(base.transpose(2,0,1).copy(),dtype=torch.float32,device=device)[None]);self.gain=nn.Parameter(torch.tensor(gain.transpose(2,0,1).copy(),dtype=torch.float32,device=device)[None]);self.register_buffer('grid',torch.tensor(uv*2-1,device=device,dtype=torch.float32)[None]);self.register_buffer('mask',torch.tensor(mask,device=device,dtype=torch.float32)[None,None]);self.register_buffer('gamma',torch.tensor(gamma,device=device,dtype=torch.float32)[None,:,None,None]);self.to(device)
 def features(self,p):return F.grid_sample(p.clamp(0,1).pow(self.gamma),self.grid,mode='nearest',padding_mode='zeros',align_corners=False)
 def forward(self,p):return (self.base+self.gain.clamp_min(0)*self.features(p)*self.mask).clamp(0,1)
 def fit(self,pairs,steps=250,newest_weight=1):
  self.requires_grad_(True);cached=[(self.features(p).detach(),im) for p,im in pairs];cached+=([cached[-1]]*(newest_weight-1));opt=torch.optim.Adam(self.parameters(),lr=.005)
  for i in range(steps):
   f,im=cached[i%len(cached)];pred=(self.base+self.gain.clamp_min(0)*f*self.mask).clamp(0,1);diff=(pred-im).square();loss=(diff*self.mask).sum()/(3*self.mask.sum().clamp_min(1))+.02*diff.mean();opt.zero_grad();loss.backward();opt.step()
  self.requires_grad_(False)
 def validation(self,p,im):
  with torch.no_grad():
   d=self(p)-im;n=(3*self.mask.sum()).clamp_min(1);mae=(d.abs()*self.mask).sum()/n;mse=(d.square()*self.mask).sum()/n
  return {'effective_pixels':int(self.mask.sum()),'ROI_MAE':float(mae),'ROI_PSNR_dB':float(-10*torch.log10(mse.clamp_min(1e-12)))}
 def save(self,path):torch.save({'state_dict':self.state_dict(),'version':1},path)
 @classmethod
 def load(cls,path,device):
  state=torch.load(path,map_location=device,weights_only=True)['state_dict'];o=cls(state['base'][0].cpu().numpy().transpose(1,2,0),state['gain'][0].cpu().numpy().transpose(1,2,0),(state['grid'][0].cpu().numpy()+1)/2,state['mask'][0,0].cpu().numpy(),state['gamma'][0,:,0,0].cpu().numpy(),device);o.load_state_dict(state);o.requires_grad_(False);return o
