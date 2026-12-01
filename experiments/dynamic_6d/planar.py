"""Connected planar clustering and plane-only scoring, independent of the victim."""
import numpy as np
from aiming import footprint

def fit_plane(X,N):
 center=X.mean(0);delta=X-center;mean=N.mean(0);mean/=max(np.linalg.norm(mean),1e-12)
 if len(X)>=3:
  w,V=np.linalg.eigh(delta.T@delta);normal=V[:,0] if w[1]>1e-10 else mean
 else:normal=mean
 if normal@mean<0:normal=-normal
 distance=delta@normal;angles=np.degrees(np.arccos(np.clip(N@normal,-1,1)))
 return {'center':center,'normal':normal,'rmse_m':float(np.sqrt(np.mean(distance**2))),'max_residual_m':float(abs(distance).max()),'normal_std_deg':float(angles.std()),'normal_rms_deg':float(np.sqrt(np.mean(angles**2))),'max_normal_angle_deg':float(angles.max())}

def extract_planes(X,N,uv,normal_angle_deg=15,plane_distance_m=.05,min_pixels=250,max_neighbor_jump_m=.1):
 n=len(X)
 if not n:raise ValueError('No covisible surface pixels')
 grid=np.full((512,512),-1,int);grid[uv[:,1],uv[:,0]]=np.arange(n)
 neighbors=np.full((n,4),-1,int)
 for col,(dx,dy) in enumerate([(1,0),(-1,0),(0,1),(0,-1)]):
  u=uv[:,0]+dx;v=uv[:,1]+dy;inside=(u>=0)&(u<512)&(v>=0)&(v<512);ids=np.flatnonzero(inside);neighbors[ids,col]=grid[v[inside],u[inside]]
  ok=neighbors[:,col]>=0;ids=np.flatnonzero(ok);jump=np.linalg.norm(X[ids]-X[neighbors[ids,col]],axis=1);neighbors[ids[jump>max_neighbor_jump_m],col]=-1
 labels=np.full(n,-1,int);planes=[];cos=np.cos(np.deg2rad(normal_angle_deg))
 while np.any(labels==-1):
  seed=int(np.flatnonzero(labels==-1)[0]);eligible=(labels==-1)&((N@N[seed])>cos)&(abs((X-X[seed])@N[seed])<plane_distance_m)
  stack=[seed];labels[seed]=-2;members=[]
  while stack:
   i=stack.pop();members.append(i)
   for j in neighbors[i]:
    if j>=0 and labels[j]==-1 and eligible[j]:labels[j]=-2;stack.append(int(j))
  members=np.array(members,int);keep=members.copy()
  for _ in range(12):
   fit=fit_plane(X[keep],N[keep]);valid=(abs((X[keep]-fit['center'])@fit['normal'])<plane_distance_m)&((N[keep]@fit['normal'])>cos)
   if valid.all():break
   keep=keep[valid]
   if not len(keep):break
  labels[members]=-1
  # Strict final checks; rejected pixels are later grown as their own regions.
  if len(keep):
   fit=fit_plane(X[keep],N[keep]);good=(abs((X[keep]-fit['center'])@fit['normal'])<plane_distance_m)&((N[keep]@fit['normal'])>cos);keep=keep[good]
  if seed not in keep:
   idx=len(planes);labels[seed]=idx;planes.append(dict(id=idx,indices=np.array([seed]),**fit_plane(X[[seed]],N[[seed]])))
  allowed=np.zeros(n,bool);allowed[keep]=True
  for first in keep:
   if labels[first]>=0:continue
   comp=[];stack=[int(first)];labels[first]=-2
   while stack:
    i=stack.pop();comp.append(i)
    for j in neighbors[i]:
     if j>=0 and allowed[j] and labels[j]==-1:labels[j]=-2;stack.append(int(j))
   ids=np.array(comp,int);fit=fit_plane(X[ids],N[ids])
   # Splitting a nearly planar group can change the least-squares normal.
   if fit['max_residual_m']>=plane_distance_m or fit['max_normal_angle_deg']>=normal_angle_deg:
    for j in ids:
     idx=len(planes);labels[j]=idx;planes.append(dict(id=idx,indices=np.array([j]),**fit_plane(X[[j]],N[[j]])))
   else:
    idx=len(planes);labels[ids]=idx;planes.append(dict(id=idx,indices=ids,**fit))
 candidates=[p for p in planes if len(p['indices'])>=min_pixels];fallback=not candidates
 if fallback:candidates=[max(planes,key=lambda p:len(p['indices']))]
 return candidates,labels,{'all_connected_regions':len(planes),'retained_planes':len(candidates),'area_threshold_fallback':fallback,'discarded_pixels':int(n-sum(len(p['indices']) for p in candidates))}

def select_planar_aim(X,uv,cosine,saliency,planes,projector,fov_deg=12,alpha=1.,previous_aim=None,hysteresis_relative=0.):
 P=np.asarray(projector);records=[]
 for plane in planes:
  ids=plane['indices'];near=ids[np.argmin(((X[ids]-plane['center'])**2).sum(1))];point=X[near].copy();field=footprint(X,P,point,fov_deg)
  inside=np.zeros(len(X),bool);inside[ids]=True;covered=field&inside
  G=float(cosine[covered].sum());J=float((cosine[covered]*(1+saliency[covered])).sum())
  records.append({'plane_id':plane['id'],'aim':point,'coverage':covered,'footprint':field,'geo_score':G,'joint_score':J,'score':G if alpha==0 else float((cosine[covered]*(1+alpha*saliency[covered])).sum()),'plane_area_pixels':len(ids),'covered_plane_pixels':int(covered.sum()),'spill_fraction':float((field&~inside).sum()/max(1,field.sum())),**{k:plane[k] for k in ['rmse_m','max_residual_m','normal_std_deg','normal_rms_deg','max_normal_angle_deg']}})
 best=max(records,key=lambda r:r['score']);held=False
 if previous_aim is not None:
  prev=np.asarray(previous_aim);nearest=int(np.argmin(((X-prev)**2).sum(1)))
  if np.linalg.norm(X[nearest]-prev)<.05:
   match=next((r for r,p in zip(records,planes) if nearest in p['indices']),None)
   if match is not None and match['score']>0 and best['score']<=match['score']*(1+hysteresis_relative):best=match;held=True
 return dict(best,held_by_hysteresis=held),records
