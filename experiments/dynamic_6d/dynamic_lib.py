import driver as d
from driver import *
import copy,shutil
from scipy.spatial import cKDTree
from macro import extract_macros,select_macro_aim,adaptive_fov
from aiming import footprint
ref=json.loads((Path(c['test_root'])/'reference_zero_pose.json').read_text());Rref=np.array(ref['R']);tref=np.array(ref['t'])
def context(method):d.active_method=method;d.active_model='spnv2'
def local_points(X,view):return (np.asarray(X)@Rref.T+tref-np.array(view['t']))@np.array(view['R'])
def world_point(x,view):return (np.asarray(x)@np.array(view['R']).T+np.array(view['t'])-tref)@Rref
def describe(plane,X,view):
 ids=plane['indices'];pts=local_points(X[ids],view);normal=np.asarray(plane['normal'])@Rref.T@np.array(view['R']);return {'points':pts,'center':pts.mean(0),'normal':normal/np.linalg.norm(normal)}
def match_previous(prev,planes,X,view):
 if prev is None:return None
 tree=cKDTree(prev['points']);matches=[]
 for p in planes:
  q=describe(p,X,view);angle=np.degrees(np.arccos(np.clip(abs(q['normal']@prev['normal']),-1,1)));offset=abs((q['center']-prev['center'])@prev['normal']);dist=tree.query(q['points'][::max(1,len(q['points'])//1200)],workers=1)[0];overlap=float(np.mean(dist<.025))
  if angle<12 and offset<c['merge_plane_distance_m'] and overlap>.15:matches.append((overlap,-offset,p))
 return max(matches,key=lambda x:(x[0],x[1]))[2] if matches else None
def score_plane(p,X,cos,S,view,previous=None):
 ids=p['indices'];center=p['center'] if previous is None else world_point(previous['aim_local'],view);point=X[ids[np.argmin(((X[ids]-center)**2).sum(1))]];fv=adaptive_fov(X[ids],np.array(c['projector_location']),point,10,22,1.05);field=footprint(X,np.array(c['projector_location']),point,fv['fov_deg']);inside=np.zeros(len(X),bool);inside[ids]=True;covered=field&inside;score=float((cos[covered]*(1+S[covered])).sum());return dict(plane_id=p['id'],aim=point,score=score,plane_area_pixels=len(ids),covered_plane_pixels=int(covered.sum()),rmse_m=p['rmse_m'],**fv)
def select_aims(view,g,off,previous_ours,previous_cold):
 valid=g['visible']&(g['cosine']>0);X=g['X'][valid];N=g['normal'][valid];uv=g['uv'][valid];cos=g['cosine'][valid];mask=np.zeros((512,512),bool);alluv=g['uv'];mask[alluv[:,1],alluv[:,0]]=True
 x=off.detach().clone().requires_grad_();R,t=models['spnv2'](x);loss=targeted_loss(R,t,torch.tensor(view['R'],device='cuda'),torch.tensor(view['t'],device='cuda'));loss.backward();assert torch.isfinite(x.grad).all();sal=x.grad[0].norm(dim=0).cpu().numpy();q=float(np.percentile(sal[mask],99));assert q>0;sal=np.clip(sal/q,0,1);sal[~mask]=0;S=sal[uv[:,1],uv[:,0]]
 planes,labels,info=extract_macros(X,N,uv,c['normal_angle_deg'],c['plane_distance_m'],c['min_plane_pixels'],c['max_neighbor_jump_m'],c['initial_min_plane_pixels'],c['merge_angle_deg'],c['merge_plane_distance_m'],c['merge_point_gap_m']);scores=[score_plane(p,X,cos,S,view) for p in planes];best=max(scores,key=lambda r:r['score']);matched=match_previous(previous_ours,planes,X,view);retained=None
 if matched is not None:
  trial=score_plane(matched,X,cos,S,view,previous_ours)
  if trial['score']>=.85*best['score']:retained=trial
 ours=retained if retained is not None else best;ours_plane=next(p for p in planes if p['id']==ours['plane_id']);cold_plane=next(p for p in planes if p['id']==best['plane_id']);ours_switched=previous_ours is not None and (matched is None or ours['plane_id']!=matched['id']);cold_match=match_previous(previous_cold,planes,X,view);cold_switched=previous_cold is not None and (cold_match is None or best['plane_id']!=cold_match['id'])
 def pack(selection,plane,previous,switched,prefix):
  desc=describe(plane,X,view);track=(0 if previous is None else previous['track_index']+int(switched));desc.update(track_index=track,aim_local=local_points(np.array(selection['aim'])[None],view)[0]);record={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in selection.items()};record.update(macro_plane_id=prefix+str(track),local_plane_id=selection['plane_id'],plane_switch=switched,held_by_hysteresis=retained is not None if prefix=='ours_' else False,previous_macro_visible=matched is not None if prefix=='ours_' else cold_match is not None);return record,desc
 a,pa=pack(ours,ours_plane,previous_ours,ours_switched,'ours_');b,pb=pack(best,cold_plane,previous_cold,cold_switched,'cold_');a['best_candidate_score']=best['score'];a['keep_score_ratio']=ours['score']/max(best['score'],1e-12)
 return {'Ours':a,'Cold_Start':b,'candidate_count':len(planes)},pa,pb,sal
def aimed(view,record):return dict(view,aim_world=record['aim'],fixed_fov_deg=record['fov_deg'])
def export_mapping(view,folder,geometry_source=None,geometry=False):
 if geometry_source is not None:shutil.copyfile(geometry_source,folder/'geometry.npz')
 render(gray,view,folder,'geometry_selected' if not geometry else 'geometry_raw',42,off=True,geometry=geometry,geometry_only=True)
 return torch.tensor(np.load(folder/'geometry_uv.npy'),device='cuda')[None],torch.tensor(np.load(folder/'geometry_uv_valid.npy'),device='cuda')[None,None]
def full_calibration(view,folder,method,existing_off=None):
 context(method);rng=np.random.default_rng(c['trajectory_seed']+view['frame']);axis=torch.linspace(0,1,40,device='cuda');ramp=axis[None,None,None,:].expand(1,3,40,40);specs=[('off',gray),('gray',gray),('ramp_x',ramp),('ramp_y',ramp.transpose(2,3))]+[(f'random_{i}',feasible(tensor(rng.integers(0,256,(40,40,3),dtype=np.uint8)))) for i in range(6)];images={};patterns={};pairs=[]
 for name,p in specs:
  if name=='off' and existing_off is not None:im=existing_off;actual=gray.clone()
  else:im,actual=render(p,view,folder,name,42,off=name=='off')
  images[name]=im;patterns[name]=actual
  if name not in ['off','random_5']:pairs.append((actual,im))
 grid,valid=export_mapping(view,folder);proxy=OpticalProxy(images);best=None
 with torch.no_grad():
  for sx,sy in [(1,1),(-1,1),(1,-1),(-1,-1)]:
   gg=grid.clone();gg[:,:,:,0]*=sx;gg[:,:,:,1]*=sy;proxy.grid.copy_(gg);error=sum(float(((proxy(patterns[n])-images[n]).square()*proxy.mask).sum()) for n in ['ramp_x','ramp_y'])
   if best is None or error<best[0]:best=(error,gg.clone())
  proxy.grid.copy_(best[1]);proxy.mask.mul_(valid.float())
 proxy.fit(pairs,250);metrics=validation(proxy,patterns['random_5'],images['random_5']);metrics.update(frame=view['frame'],method=method,mode='full_10',independent_validation=True,calibration_seed=42);dump(folder/'calibration_metrics.json',metrics);torch.save(proxy.state_dict(),folder/'initial_seed42.pt');return proxy,pairs,metrics
def transport_proxy(previous,oldgeom,newgeom,oldview,newview,grid,valid,off,warm,pattern):
 proxy=copy.deepcopy(previous);oldX=local_points(oldgeom['X'],oldview);newX=local_points(newgeom['X'],newview);dist,idx=cKDTree(oldX).query(newX,workers=1);oldUV=oldgeom['uv'][idx];newUV=newgeom['uv'];gain=previous.gain.detach()[0].cpu().numpy().transpose(1,2,0);mapped=gain[oldUV[:,1],oldUV[:,0]];ratio=np.clip(newgeom['cosine']/np.maximum(oldgeom['cosine'][idx],.05),.2,3.);mapped*=ratio[:,None];newgain=np.zeros((512,512,3),np.float32);newgain[newUV[:,1],newUV[:,0]]=mapped
 with torch.no_grad():
  proxy.grid.copy_(grid);proxy.mask.copy_(valid.float());proxy.base.copy_(linear(off));features=proxy.features(pattern);transport=torch.tensor(newgain.transpose(2,0,1).copy(),device='cuda')[None];direct=(linear(warm)-linear(off))/features.clamp_min(.02);gain=torch.where(features>.02,direct,transport).clamp(0,5);proxy.gain.copy_(gain);proxy.mask.mul_((gain.sum(1,keepdim=True)>.002).float())
 assert proxy.mask.sum()>250;return proxy
def warm_calibration(view,folder,geometry_source,previous_pure,previous_online,oldgeom,oldview,warm_pattern,pure_reference_geom,pure_reference_view,existing_off=None):
 context('Ours');off=existing_off
 if off is None:off,_=render(gray,view,folder,'off',42,off=True)
 warm,actual=render(warm_pattern,view,folder,'warm',42);grid,valid=export_mapping(view,folder,geometry_source);g=np.load(folder/'geometry.npz');gg={k:g[k] for k in g.files};pairs=[(torch.zeros_like(gray),off),(actual,warm)]
 pure=transport_proxy(previous_pure,pure_reference_geom,gg,pure_reference_view,view,grid,valid,off,warm,actual);online=transport_proxy(previous_online,oldgeom,gg,oldview,view,grid,valid,off,warm,actual);pure.fit(pairs,100);online.fit(pairs,100);metrics=validation(pure,actual,warm);metrics.update(frame=view['frame'],method='Ours',mode='warm_2',independent_validation=False,note='MAE/PSNR is an in-sample warm response check; no extra validation image under two-shot budget',calibration_seed=42,pure_seed42_reference_frame=pure_reference_view['frame']);dump(folder/'calibration_metrics.json',metrics);torch.save(pure.state_dict(),folder/'initial_seed42.pt');return pure,online,pairs,metrics
def optimize(view,folder,method,initial,pairs,start_pattern,outer_rounds):
 context(method);proxy=copy.deepcopy(initial);pool=list(pairs);torch.manual_seed(c['trajectory_seed']+view['frame']);im,actual=render(start_pattern,view,folder,'anchor',91);best=evaluate(im,view,'spnv2','anchor',91,folder);bestp=actual.clone();selected_round=0;history=[];Rt=torch.tensor(view['target_R'],device='cuda');tt=torch.tensor(view['target_t'],device='cuda')
 for outer in range(1,outer_rounds+1):
  anchor=bestp.clone();p=nn.Parameter(anchor.clone());opt=torch.optim.Adam([p],lr=.015)
  with torch.no_grad():R,t=models['spnv2'](proxy(p));before=float(targeted_loss(R,t,Rt,tt))
  trace=[]
  for step in range(35):
   opt.zero_grad();prediction=proxy(p);noisy=(prediction+torch.randn_like(prediction)*.015).clamp(0,1);R,t=models['spnv2'](noisy);loss=targeted_loss(R,t,Rt,tt);assert torch.isfinite(loss);loss.backward();assert p.grad is not None and torch.isfinite(p.grad).all();opt.step()
   with torch.no_grad():p.copy_(trust_project(p,anchor,38/255))
   trace.append({'step':step,'noisy_proxy_J':float(loss.detach())})
  candidate=trust_quantize(trust_project(p,anchor,38/255),anchor)
  with torch.no_grad():R,t=models['spnv2'](proxy(candidate));after=float(targeted_loss(R,t,Rt,tt))
  im,actual=render(candidate,view,folder,f'round_{outer}',91);assert torch.equal(actual,candidate);r=evaluate(im,view,'spnv2',f'round_{outer}',91,folder);old=best['J'];accepted=r['J']<old
  if accepted:best=r;bestp=candidate.clone();selected_round=outer
  row={'frame':view['frame'],'method':method,'round':outer,'proxy_before_clean':before,'proxy_after_clean':after,'real_J':r['J'],'accepted':accepted,'anchor_before_J':old,'best_real_J':best['J'],'trust_linf':float((candidate-anchor).abs().max())};assert row['trust_linf']<=38/255+1e-6;history.append(row);dump(folder/f'inner_{outer}.json',trace);pool.append((candidate,im));proxy.fit(pool+[pool[-1]]*3,100);print('DYNAMIC_ROUND',json.dumps(row),flush=True)
 cv2.imwrite(str(folder/'best_pattern.png'),quantize(bestp)[:,:,::-1]);torch.save(proxy.state_dict(),folder/'online_final.pt');selected={'frame':view['frame'],'method':method,'selected_round':selected_round,'seed91_best_J':best['J'],'pattern_sha256':sha(folder/'best_pattern.png')};dump(folder/'selected.json',selected);return bestp,proxy,history,selected
