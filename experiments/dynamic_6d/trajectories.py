import numpy as np
CASE_ORDER=['small1','small2','small3','large2','large3']
def rx(a):
 c,s=np.cos(np.deg2rad(a)),np.sin(np.deg2rad(a));return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def ry(a):
 c,s=np.cos(np.deg2rad(a)),np.sin(np.deg2rad(a));return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rz(a):
 c,s=np.cos(np.deg2rad(a)),np.sin(np.deg2rad(a));return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def generate(base):
 R0=np.array(base['R']);t0=np.array(base['t']);ds=np.array([.05,-.04,.06]);dl=np.array([.12,-.08,.10]);offset=np.array([.04,.03,-.04]);cases={}
 for case in CASE_ORDER:
  large=case.startswith('large');scenario=int(case[-1]);n=12 if large else 10;rows=[]
  for k in range(n):
   u=k/(n-1);A=R0@ry(200*u)@rx(10*np.sin(np.pi*u))@rz(8*np.sin(2*np.pi*u)) if large else R0@ry(20*u)@rx(4*u)@rz(-3*u);a=t0+u*(dl if large else ds)
   if scenario==1:R,t,B,b=R0,t0,R0@ry(15*u)@rx(5*u),t0+u*ds
   elif scenario==2:R,t,B,b=A,a,R0,t0
   else:R,t,B,b=A,a,(A@ry(10) if large else A@ry(-10*u)),a+(offset if large else u*offset)
   row=dict(base,name=f'{case}_frame_{k:02d}',case=case,category=case,frame=k,u=u,true_delta_deg=(200 if large else 20)*u if scenario!=1 else 0,R=R.tolist(),t=t.tolist(),target_R=B.tolist(),target_t=b.tolist());rows.append(row)
  cases[case]=rows
 return cases
def translation_metrics(pred,target,gt):
 p=np.asarray(pred,float);q=np.asarray(target,float);g=np.asarray(gt,float);a=p-g;b=q-g;nb=float(np.linalg.norm(b));na=float(np.linalg.norm(a));dot=float(a@b)
 return {'target_translation_m':float(np.linalg.norm(p-q)),'translation_delta_pred':a.tolist(),'translation_delta_target':b.tolist(),'translation_direction_projection_ratio':dot/(nb*nb) if nb>1e-8 else None,'translation_direction_cosine':float(np.clip(dot/(na*nb),-1,1)) if nb>1e-8 and na>1e-8 else None,'translation_direction_defined':nb>1e-8}
def selftest():
 m=translation_metrics([1,0,0],[-1,0,0],[0,0,0]);assert m['target_translation_m']==2 and m['translation_direction_projection_ratio']==-1 and m['translation_direction_cosine']==-1
 m=translation_metrics([0,1,0],[1,0,0],[0,0,0]);assert np.isclose(m['target_translation_m'],2**.5) and m['translation_direction_projection_ratio']==0 and m['translation_direction_cosine']==0
 assert translation_metrics([1,0,0],[0,0,0],[0,0,0])['translation_direction_projection_ratio'] is None
 return {'equal_norm_opposite_vectors_error_is_2_not_0':True,'orthogonal_vectors_direction_checked':True,'zero_target_offset_marked_undefined':True}
