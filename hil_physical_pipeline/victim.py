"""Differentiable RGB-only frozen pose adapters. No training-module imports."""
import sys,json,hashlib,os
from pathlib import Path
os.environ['MPLCONFIGDIR']=str(Path(__file__).resolve().parent/'.cache/matplotlib')
import torch,numpy as np
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rotation_y(degrees):
 a=torch.deg2rad(torch.as_tensor(degrees));z=torch.zeros_like(a);o=torch.ones_like(a);c=a.cos();s=a.sin();return torch.stack([c,z,s,z,o,z,-s,z,c]).reshape(3,3)
def rotation_error(R,G):
 d=R@G.T;v=torch.stack([d[2,1]-d[1,2],d[0,2]-d[2,0],d[1,0]-d[0,1]])*.5;s=v.square().sum().clamp_min(1e-16).sqrt();c=((d.trace()-1)*.5).clamp(-1,1);return torch.rad2deg(torch.atan2(s,c))
def targeted_loss(R,t,G,u):return rotation_error(R,G)/5+(t-u).norm()/.05
class ResNetPose(nn.Module):
 def __init__(self):
  super().__init__();from torchvision.models import resnet50
  self.backbone=resnet50(weights=None);self.backbone.fc=nn.Identity();self.head=nn.Sequential(nn.Linear(2048,512),nn.ReLU(),nn.Linear(512,9));self.register_buffer('translation_mean',torch.zeros(3));self.register_buffer('translation_scale',torch.ones(3))
 def forward(self,x):
  p=self.head(self.backbone(x)).float();a=F.normalize(p[:,:3],dim=-1);b=F.normalize(p[:,3:6]-(a*p[:,3:6]).sum(-1,keepdim=True)*a,dim=-1);return torch.stack([a,b,torch.cross(a,b,dim=-1)],-1),p[:,6:]*self.translation_scale+self.translation_mean
def spnv2_build():
 sys.path.insert(0,str(ROOT/'vendor/spnv2/core'))
 from config.default import _C
 from config.efficientdet import EFFICIENTDET_EXTRAS
 from nets import build_spnv2
 from utils.postprocess import rot_6d_to_matrix
 cfg=_C.clone();cfg.defrost();cfg.MODEL.BACKBONE.IMAGENET_PRETRAINED=False;cfg.DATASET.IMAGE_SIZE=[512,512];cfg.DATASET.INPUT_SIZE=[512,512];cfg.DATASET.NUM_KEYPOINTS=16;cfg.DATASET.DATANAME='hil_sat';cfg.DATASET.KEYPOINTS=str(ROOT/'models/keypoints.json');cfg.DATASET.CAMERA=str(ROOT/'models/camera_512.json');cfg.MODEL.BACKBONE.NAME='efficientdet_d0';cfg.MODEL.EFFICIENTDET_PHI=0;cfg.MODEL.BACKBONE.EXTRA=EFFICIENTDET_EXTRAS['efficientdet_d0'];cfg.MODEL.USE_GROUPNORM_HEADS=True;cfg.MODEL.HEAD.NAMES=['efficientpose','heatmap'];cfg.MODEL.HEAD.LOSS_HEADS=['efficientpose','heatmap'];cfg.MODEL.HEAD.LOSS_FACTORS=[1.,.05];cfg.MODEL.HEAD.EFFICIENTPOSE_LOSS_FACTOR=[1.,1.,1.];cfg.MODEL.HEAD.POSE_REGRESSION_LOSS='speed';cfg.MODEL.HEAD.ANCHOR_SCALE='[2**0,2**(1/3),2**(2/3)]';cfg.MODEL.HEAD.ANCHOR_RATIO=[[1.,1.],[1.4,.7],[.7,1.4]];cfg.TEST.HEAD=['efficientpose'];cfg.TEST.BBOX_THRESHOLD=0.;cfg.freeze();return build_spnv2(cfg),rot_6d_to_matrix
class FrozenVictim(nn.Module):
 def __init__(self,name,checkpoint=None,device='cpu',analytic=False):
  super().__init__();self.name=name;self.analytic=analytic;self.device=device;self.checkpoint=None if analytic else Path(checkpoint or ROOT/f'models/{name}_best_ema.pt');self.checkpoint_sha=None if analytic else sha(self.checkpoint)
  if not analytic:
   if name=='spnv2':self.model,self.rot6=spnv2_build()
   else:self.model=ResNetPose()
   ck=torch.load(self.checkpoint,map_location='cpu',weights_only=False);self.model.load_state_dict(ck['state_dict'],strict=True);self.model.to(device).eval().requires_grad_(False)
   self.before={k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()}
  self.register_buffer('mean',torch.tensor([.485,.456,.406],device=device)[None,:,None,None]);self.register_buffer('std',torch.tensor([.229,.224,.225],device=device)[None,:,None,None]);self.eval()
 def preprocess(self,rgb):
  assert rgb.ndim==4 and rgb.shape[1:]==(3,512,512)
  q=torch.floor(rgb*255+.50001)/255;rgb=rgb+(q-rgb).detach();return (rgb-self.mean)/self.std
 def forward(self,image):
  if self.analytic:
   # Deterministic differentiable fixture, explicitly not a trained victim.
   a=(image[:,0].mean()-image[:,2].mean())*300;R=rotation_y(a);t=torch.stack([image[:,1].mean()*.02,image[:,2].mean()*.02,image[:,0].mean()*.05+2]);return R,t
  x=self.preprocess(image)
  if self.name=='resnet50':R,t=self.model(x);return R[0],t[0]
  cls,box,r6,t=self.model(x,gpu=torch.device(self.device))[0];i=cls.argmax(1);b=torch.arange(len(i),device=i.device);return self.rot6(r6[b,i])[0],t[b,i][0]
 def audit(self):
  if self.analytic:return {'analytic_mock_victim':True,'real_checkpoint_evaluated':False}
  identical=all(torch.equal(v.detach().cpu(),self.before[k]) for k,v in self.model.state_dict().items());after=sha(self.checkpoint);assert identical and self.checkpoint_sha==after;assert all(not p.requires_grad and p.grad is None for p in self.model.parameters());assert all(not m.training for m in self.model.modules());return {'analytic_mock_victim':False,'checkpoint':str(self.checkpoint),'sha256_before':self.checkpoint_sha,'sha256_after':after,'parameters_and_BN_unchanged':identical,'all_modules_eval':True,'all_parameters_frozen':True}
