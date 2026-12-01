"""Constraint/decoder tests and optional real frozen-model gradient checks."""
import argparse,json
from pathlib import Path
import numpy as np,torch
from patterns import random_pattern,gray,tensor,project_mean,quantize
from calibrate import binary_to_gray,decode_gray
from victim import FrozenVictim,rotation_y,targeted_loss
from mock import MockRig
from projector import Projector
ap=argparse.ArgumentParser();ap.add_argument('--real_models',action='store_true');ap.add_argument('--device',default='cpu');args=ap.parse_args();torch.set_num_threads(4);rng=np.random.default_rng(4);anchor=gray()
for _ in range(12):
 x=torch.randn(1,3,40,40)*2;bounded=project_mean(x,tensor(anchor,'cpu'));p=quantize(bounded,anchor);assert np.array_equal(p.mean((0,1)),[127.5]*3) and abs(p.astype(int)-anchor.astype(int)).max()<=38;anchor=p
x,y=np.meshgrid(np.arange(40,dtype=np.uint8),np.arange(40,dtype=np.uint8));black=np.zeros((40,40,3),float);white=np.ones_like(black)
for paired in [False,True]:
 images=[]
 for coord in [x,y]:
  code=binary_to_gray(coord)
  for bit in range(5,-1,-1):
   a=np.repeat(((code>>bit)&1)[:,:,None],3,2).astype(float);images.append(a)
   if paired:images.append(1-a)
 uv,valid=decode_gray(images,black,white,paired);assert valid.all() and np.allclose(uv[:,:,0],(x+.5)/40) and np.allclose(uv[:,:,1],(y+.5)/40)
checks={'exact_mean_and_integer_trust':True,'gray_single_all_1600_cells':True,'gray_paired_all_1600_cells':True}
rig=MockRig();proj=Projector(rig=rig);proj.show(gray());assert rig.frame.shape==(1080,1920,3) and rig.frame[:,:420].max()==0 and rig.frame[:,1500:].max()==0;assert np.array_equal(rig.frame[:,420:1500].mean((0,1)),[127.5]*3);proj.close();assert rig.frame.max()==0;checks['projector_RGB_viewport_black_and_mean']=True
if args.real_models:
 image=np.asarray(__import__('PIL.Image',fromlist=['Image']).open(Path(__file__).parent/'models/mock_scene.png').convert('RGB'))
 for name in ['spnv2','resnet50']:
  victim=FrozenVictim(name,device=args.device);input=tensor(image,args.device).requires_grad_();R,t=victim(input);G=R.detach()@rotation_y(torch.tensor(10.,device=args.device));tt=t.detach().clone();loss=targeted_loss(R,t,G,tt);loss.backward();assert input.grad is not None and torch.isfinite(input.grad).all() and input.grad.abs().sum()>0
  # Exact uint8 preprocessing alignment with the original RGB512 interface.
  old=(torch.tensor(image.transpose(2,0,1).copy(),device=args.device,dtype=torch.float32)[None]/255-victim.mean)/victim.std
  assert torch.allclose(victim.preprocess(tensor(image,args.device)),old,atol=1e-6);checks[name]={'input_gradient_norm':float(input.grad.norm()),'audit':victim.audit()};del victim
print(json.dumps(checks,indent=2))
