"""Victim-independent aiming score and a future temporal hysteresis interface."""
import numpy as np
def projector_basis(direction):
 # Blender track_quat('-Z','Y') with zero roll: local x=cross(forward,worldZ).
 f=np.asarray(direction,float);f/=np.linalg.norm(f);right=np.cross(f,[0,0,1.])
 if np.linalg.norm(right)<1e-8:right=np.cross(f,[0,1.,0])
 right/=np.linalg.norm(right);up=np.cross(right,f)
 return np.stack([right,up,-f],axis=1)
def footprint(X,projector,aim,fov_deg=25):
 local=(X-projector)@projector_basis(aim-projector);z=-local[:,2];limit=np.tan(np.deg2rad(fov_deg)/2)*z
 return (z>0)&(abs(local[:,0])<=limit)&(abs(local[:,1])<=limit)
def sample_candidates(uv,count=96):
 # Deterministic image-space farthest-point stratification of covisible pixels.
 uv=np.asarray(uv,float);first=int(np.argmin(((uv-uv.mean(0))**2).sum(1)));chosen=[];dist=np.full(len(uv),np.inf);i=first
 for _ in range(min(count,len(uv))):
  chosen.append(i);dist=np.minimum(dist,((uv-uv[i])**2).sum(1));dist[chosen]=-1;i=int(np.argmax(dist))
 return np.array(chosen)
def select_aim(X,uv,cosine,saliency,projector,alpha=1.,count=96,previous_aim=None,hysteresis_relative=0.):
 if not len(X):raise ValueError('No camera-projector covisible front-lit surface')
 projector=np.asarray(projector);ids=sample_candidates(uv,count);weights=cosine*(1+alpha*saliency)
 scores=np.array([weights[footprint(X,projector,X[i])].sum() for i in ids]);best=int(np.argmax(scores));aim=X[ids[best]].copy();held=False
 if previous_aim is not None:
  previous_aim=np.asarray(previous_aim);old=float(weights[footprint(X,projector,previous_aim)].sum())
  if old>0 and scores[best]<=old*(1+hysteresis_relative):aim=previous_aim.copy();held=True
 mask=footprint(X,projector,aim)
 return {'aim':aim,'mask':mask,'score':float(weights[mask].sum()),'candidate_indices':ids,'candidate_scores':scores,'held_by_hysteresis':held}
