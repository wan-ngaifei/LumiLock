"""Pairwise coplanar graph merging and per-macro-plane adaptive square FOV."""
import numpy as np
from scipy.spatial import cKDTree
from planar import extract_planes,fit_plane
from aiming import footprint,projector_basis

def extract_macros(X,N,uv,normal_angle_deg=15,plane_distance_m=.05,min_pixels=250,max_neighbor_jump_m=.1,initial_min_pixels=100,merge_angle_deg=12,merge_distance_m=.08,merge_gap_m=.30):
 local,local_labels,info=extract_planes(X,N,uv,normal_angle_deg,plane_distance_m,initial_min_pixels,max_neighbor_jump_m)
 for p in local:assert p['max_residual_m']<plane_distance_m and p['max_normal_angle_deg']<normal_angle_deg
 parent=list(range(len(local)));trees=[cKDTree(X[p['indices']]) for p in local];edges=[]
 def root(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 for i,a in enumerate(local):
  for j in range(i+1,len(local)):
   b=local[j];angle=float(np.degrees(np.arccos(np.clip(a['normal']@b['normal'],-1,1))))
   da=abs(float((a['center']-b['center'])@b['normal']));db=abs(float((b['center']-a['center'])@a['normal']))
   if angle>=merge_angle_deg or da>=merge_distance_m or db>=merge_distance_m:continue
   distances,_=trees[i].query(X[b['indices']],k=1,eps=0,distance_upper_bound=merge_gap_m,workers=1);gap=float(distances.min())
   if gap<merge_gap_m:
    parent[root(j)]=root(i);edges.append({'local_plane_a':a['id'],'local_plane_b':b['id'],'normal_angle_deg':angle,'centroid_to_other_plane_a_m':da,'centroid_to_other_plane_b_m':db,'min_point_distance_m':gap})
 groups={}
 for i in range(len(local)):groups.setdefault(root(i),[]).append(i)
 macros=[];labels=np.full(len(X),-1,int)
 for group in groups.values():
  ids=np.concatenate([local[i]['indices'] for i in group]);idx=len(macros);labels[ids]=idx
  macros.append(dict(id=idx,indices=ids,source_plane_ids=[local[i]['id'] for i in group],source_plane_count=len(group),**fit_plane(X[ids],N[ids])))
 kept=[p for p in macros if len(p['indices'])>=min_pixels];fallback=not kept
 if fallback:kept=[max(macros,key=lambda p:len(p['indices']))]
 result={'all_connected_regions':info['all_connected_regions'],'initial_plane_count':len(local),'initial_area_fallback':info['area_threshold_fallback'],'macro_count_before_filter':len(macros),'retained_planes':len(kept),'area_threshold_fallback':fallback,'discarded_pixels':int(len(X)-sum(len(p['indices']) for p in kept)),'merge_edges':edges,'initial_planes':local,'all_macros':macros}
 return kept,labels,result

def adaptive_fov(points,projector,aim,fov_min=10.,fov_max=22.,margin=1.05):
 local=(points-projector)@projector_basis(aim-projector);depth=-local[:,2]
 if np.any(depth<=0):raise ValueError('Macro-plane contains points behind projector')
 tangent=float(np.max(np.abs(local[:,:2])/depth[:,None]));required=float(np.degrees(2*np.arctan(tangent)));padded=required*margin
 fov=float(np.clip(padded,fov_min,fov_max))
 return {'fov_deg':fov,'required_fov_deg':required,'padded_fov_deg':padded,'upper_fov_clipped':bool(padded>fov_max),'lower_fov_clipped':bool(padded<fov_min)}

def select_macro_aim(X,uv,cosine,saliency,planes,projector,alpha=1.,previous_aim=None,hysteresis_relative=0.,fov_min=10.,fov_max=22.,margin=1.05):
 P=np.asarray(projector);records=[]
 for plane in planes:
  ids=plane['indices'];near=ids[np.argmin(((X[ids]-plane['center'])**2).sum(1))];point=X[near].copy();fv=adaptive_fov(X[ids],P,point,fov_min,fov_max,margin)
  field=footprint(X,P,point,fv['fov_deg']);inside=np.zeros(len(X),bool);inside[ids]=True;covered=field&inside
  G=float(cosine[covered].sum());J=float((cosine[covered]*(1+saliency[covered])).sum())
  records.append({'plane_id':plane['id'],'aim':point,'coverage':covered,'footprint':field,'geo_score':G,'joint_score':J,'score':float((cosine[covered]*(1+alpha*saliency[covered])).sum()),'plane_area_pixels':len(ids),'covered_plane_pixels':int(covered.sum()),'spill_fraction':float((field&~inside).sum()/max(1,field.sum())),**fv,**{k:plane[k] for k in ['rmse_m','max_residual_m','normal_std_deg','normal_rms_deg','max_normal_angle_deg','source_plane_count']}})
 best=max(records,key=lambda r:r['score']);held=False
 if previous_aim is not None:
  prev=np.asarray(previous_aim);nearest=int(np.argmin(((X-prev)**2).sum(1)))
  if np.linalg.norm(X[nearest]-prev)<.05:
   match=next((r for r,p in zip(records,planes) if nearest in p['indices']),None)
   if match is not None and match['score']>0 and best['score']<=match['score']*(1+hysteresis_relative):best=match;held=True
 return dict(best,held_by_hysteresis=held),records
