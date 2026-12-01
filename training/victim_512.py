import os,sys,json
from pathlib import Path
import torch,numpy as np,cv2
root=Path(__file__).resolve().parents[1];os.environ['TORCH_HOME']=str(root/'.cache/torch');sys.path.insert(0,str(root/'hil_physical_pipeline/vendor/spnv2/core'))
from config.default import _C
from config.efficientdet import EFFICIENTDET_EXTRAS
from nets import build_spnv2
from utils.postprocess import rot_6d_to_matrix
def build(pretrained=True):
 cfg=_C.clone();cfg.defrost();cfg.MODEL.BACKBONE.IMAGENET_PRETRAINED=pretrained;cfg.DATASET.IMAGE_SIZE=[512,512];cfg.DATASET.INPUT_SIZE=[512,512];cfg.DATASET.NUM_KEYPOINTS=16;cfg.DATASET.DATANAME='nasa_aqua';cfg.DATASET.KEYPOINTS=str((Path(os.environ['LUMILOCK_TRAINING_RUN'])/'assets/keypoints.json'));cfg.DATASET.CADMODEL=str(Path(json.loads((Path(os.environ['LUMILOCK_TRAINING_RUN'])/'config.json').read_text())['asset']['path']));cfg.MODEL.BACKBONE.NAME='efficientdet_d0';cfg.MODEL.EFFICIENTDET_PHI=0;cfg.MODEL.BACKBONE.EXTRA=EFFICIENTDET_EXTRAS['efficientdet_d0'];cfg.MODEL.USE_GROUPNORM_HEADS=True
 cfg.MODEL.HEAD.NAMES=['efficientpose','heatmap'];cfg.MODEL.HEAD.LOSS_HEADS=['efficientpose','heatmap'];cfg.MODEL.HEAD.LOSS_FACTORS=[1.,.05];cfg.MODEL.HEAD.EFFICIENTPOSE_LOSS_FACTOR=[1.,1.,1.];cfg.MODEL.HEAD.POSE_REGRESSION_LOSS='speed';cfg.MODEL.HEAD.ANCHOR_SCALE='[2**0,2**(1/3),2**(2/3)]';cfg.MODEL.HEAD.ANCHOR_RATIO=[[1.,1.],[1.4,.7],[.7,1.4]];cfg.TEST.HEAD=['efficientpose'];cfg.TEST.BBOX_THRESHOLD=0.
 camera=(Path(os.environ['LUMILOCK_TRAINING_RUN'])/'camera_512.json');camera.write_text(json.dumps({'cameraMatrix':[[625,0,256],[0,625,256],[0,0,1]],'distCoeffs':[0,0,0,0,0],'Nu':512,'Nv':512,'ppx':1.,'fx':625.}));cfg.DATASET.CAMERA=str(camera);cfg.freeze();return build_spnv2(cfg),cfg
def image_tensor(image):
 im=cv2.resize(image,(512,512)).astype(np.float32)/255;im=(im-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32);return torch.from_numpy(im.transpose(2,0,1).copy())
def decode(output):
 cls,box,r6,t=output[0];index=cls.argmax(1);batch=torch.arange(len(index),device=cls.device);return torch.sigmoid(cls[batch,index]),box[batch,index],rot_6d_to_matrix(r6[batch,index]),t[batch,index]

class DirectRGBPose:
 def __init__(self,checkpoint=None,device='cuda'):
  self.device=torch.device(device);self.model,_=build(pretrained=False)
  checkpoint=checkpoint or root/'models/spnv2_expanded_best_ema.pt';state=torch.load(checkpoint,map_location='cpu',weights_only=False);self.model.load_state_dict(state['state_dict']);self.model.to(self.device).eval()
 @torch.inference_mode()
 def predict(self,rgb):
  # Fixed calibrated field of view; only full RGB is supplied. No crop, mask, depth, GT box or PnP.
  confidence,box,R,t=decode(self.model(image_tensor(rgb)[None],gpu=self.device));h,w=rgb.shape[:2];bbox=box[0].cpu().numpy()*np.array([w/512,h/512,w/512,h/512])
  return {'confidence':float(confidence[0]),'bbox':bbox,'R':R[0].cpu().numpy(),'t':t[0].cpu().numpy()}
