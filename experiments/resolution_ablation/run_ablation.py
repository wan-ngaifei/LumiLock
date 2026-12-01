"""Five logical resolutions, identical physical/static protocol and frozen snapshot."""
import driver as d
from driver import *
import copy,shutil
NSET=[10,20,40,50,100];model=models['spnv2'];calrows=[];selected=[];outerrows=[];records=[];geometry_cache={};case_times={}
def state_hash(state):
 h=hashlib.sha256()
 for key in sorted(state):
  v=state[key].detach().cpu().contiguous();h.update(key.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.numpy().tobytes())
 return h.hexdigest()
before=state_hash(model.model.state_dict());dump(OUT/'state_before.json',{'state_dict_sha256':before,'snapshot_sha256':model.checkpoint_sha})
def context(N):d.active_method=f'resolution_{N}';d.active_model='spnv2'
def status(stage,**kw):dump(OUT/'experiment_progress.json',dict(stage=stage,time=time.time(),**kw))
def strict(p,N):
 a=quantize(p);assert a.shape==(N,N,3) and np.array_equal(a.astype(np.int64).sum((0,1)),np.full(3,N*N*255//2));return a
try:
 for N in NSET:
  c['logical_size']=N;gray=tensor(quantize(torch.full((1,3,N,N),.5,device='cuda')));strict(gray,N)
  for vi,view in enumerate(views):
   context(N);status('calibration',resolution=N,view=view['name']);folder=OUT/'cases'/f'N{N}'/view['name'];folder.mkdir(parents=True,exist_ok=False);cal=folder/'calibration';cal.mkdir();rng=np.random.default_rng(c['search_rng_seed']+vi);axis=torch.linspace(0,1,N,device='cuda');rx=axis[None,None,None,:].expand(1,3,N,N)
   specs=[('off',gray),('gray',gray),('ramp_x',rx),('ramp_y',rx.transpose(2,3))]+[(f'random_{i}',feasible(tensor(rng.integers(0,256,(N,N,3),dtype=np.uint8)))) for i in range(6)];images={};patterns={};pairs=[];t0=time.time()
   for name,p in specs:
    im,actual=render(p,view,cal,name,42,off=name=='off');strict(actual,N);images[name]=im;patterns[name]=actual
    if name not in ['off','random_5']:pairs.append((actual,im))
   if view['name'] not in geometry_cache:
    render(gray,view,cal,'geometry',42,off=True,geometry=True,geometry_only=True);geometry_cache[view['name']]=cal
   else:
    for file in ['geometry_uv.npy','geometry_uv_valid.npy','geometry.npz']:
     src=geometry_cache[view['name']]/file
     if src.exists():shutil.copyfile(src,cal/file)
   initial=OpticalProxy(images);grid=torch.tensor(np.load(cal/'geometry_uv.npy'),device='cuda')[None];valid=torch.tensor(np.load(cal/'geometry_uv_valid.npy'),device='cuda')[None,None];best=None
   with torch.no_grad():
    for sx,sy in [(1,1),(-1,1),(1,-1),(-1,-1)]:
     g=grid.clone();g[:,:,:,0]*=sx;g[:,:,:,1]*=sy;initial.grid.copy_(g);err=sum(float(((initial(patterns[n])-images[n]).square()*initial.mask).sum()) for n in ['ramp_x','ramp_y'])
     if best is None or err<best[0]:best=(err,g.clone())
    initial.grid.copy_(best[1]);initial.mask.mul_(valid.float())
   initial.fit(pairs,250);met=validation(initial,patterns['random_5'],images['random_5']);met.update(resolution=N,view=view['name'],independent_validation=True,random_5_excluded_from_fit=True,calibration_seconds=time.time()-t0);calrows.append(met);dump(cal/'surrogate_validation.json',met);torch.save(initial.state_dict(),cal/'initial_proxy.pt');csvwrite(OUT/'calibration_metrics.csv',calrows)
   f=folder/'optimization';f.mkdir();proxy=copy.deepcopy(initial);pool=list(pairs);torch.manual_seed(c['search_rng_seed']+vi);Rt=torch.tensor(view['target_R'],device='cuda');tt=torch.tensor(view['target_t'],device='cuda');im,start=render(gray,view,f,'gray_anchor',91);bestrec=evaluate(im,view,'spnv2','gray_anchor',91,f);bestp=start.clone();best_round=0;opstart=time.time();history=[];status('optimization',resolution=N,view=view['name'])
   for outer in range(1,7):
    anchor=bestp.clone();p=nn.Parameter(anchor.clone());opt=torch.optim.Adam([p],lr=.015)
    with torch.no_grad():R,t=model(proxy(p));pre=float(targeted_loss(R,t,Rt,tt))
    for step in range(35):
     opt.zero_grad();image=(proxy(p)+torch.randn_like(images['off'])*.015).clamp(0,1);R,t=model(image);loss=targeted_loss(R,t,Rt,tt);assert torch.isfinite(loss);loss.backward();assert p.grad is not None and torch.isfinite(p.grad).all();opt.step()
     with torch.no_grad():p.copy_(trust_project(p,anchor,38/255))
    candidate=trust_quantize(trust_project(p,anchor,38/255),anchor);strict(candidate,N);assert float((candidate-anchor).abs().max())<=38/255+1e-6
    with torch.no_grad():R,t=model(proxy(candidate));post=float(targeted_loss(R,t,Rt,tt))
    im,actual=render(candidate,view,f,f'round_{outer}',91);assert torch.equal(candidate,actual);rec=evaluate(im,view,'spnv2',f'round_{outer}',91,f);oldJ=bestrec['J'];accepted=rec['J']<oldJ
    if accepted:bestrec=rec;bestp=candidate.clone();best_round=outer
    row=dict(resolution=N,view=view['name'],round=outer,proxy_before=pre,proxy_after=post,real_J=rec['J'],accepted=accepted,anchor_before_J=oldJ,best_real_J=bestrec['J'],trust_linf=float((candidate-anchor).abs().max()));outerrows.append(row);history.append(row);csvwrite(OUT/'outer_rounds.csv',outerrows);pool.append((candidate,im));proxy.fit(pool+[pool[-1]]*3,100);print('RESOLUTION_ROUND',json.dumps(row),flush=True)
   wall=time.time()-opstart;pattern=strict(bestp,N);cv2.imwrite(str(folder/'best_pattern.png'),pattern[:,:,::-1]);entry={'resolution':N,'view':view['name'],'selected_round':best_round,'seed91_J':bestrec['J'],'seed91_target_rotation_deg':bestrec['target_rotation_deg'],'seed91_target_translation_m':bestrec['target_translation_m'],'pattern_sha256':sha(folder/'best_pattern.png'),'optimization_seconds':wall,'calibration_seconds':met['calibration_seconds'],'ROI_PSNR_dB':met['ROI_PSNR_dB'],'ROI_MAE':met['ROI_MAE']};selected.append(entry);dump(folder/'selected.json',entry)
   jobs=[j for j in d.jobs if j['view']==view['name'] and j['method']==f'resolution_{N}' and j['kind']=='image'];assert len(jobs)==17 and sum(j['seed']==42 for j in jobs)==10 and sum(j['seed']==91 for j in jobs)==7;dump(folder/'query_audit.json',{'selection_optical_images':17,'seed42':10,'seed91':7,'geometry_optical_images':0});print('RESOLUTION_CASE_COMPLETE',json.dumps(entry),flush=True)
   del initial,proxy,pool,images,patterns,pairs,p,opt
   torch.cuda.empty_cache()
 assert len(selected)==15 and not any(j['seed']==123 for j in d.jobs);dump(OUT/'all_patterns_frozen.json',{'count':15,'selected':selected,'seed123_before_freeze':0});d.phase='final';status('final_evaluation')
 for N in NSET:
  c['logical_size']=N;gray=tensor(quantize(torch.full((1,3,N,N),.5,device='cuda')));context(N)
  for view in views:
   folder=OUT/'cases'/f'N{N}'/view['name'];f=folder/'final';f.mkdir();sel=next(x for x in selected if x['resolution']==N and x['view']==view['name']);assert sha(folder/'best_pattern.png')==sel['pattern_sha256'];pattern=cv2.imread(str(folder/'best_pattern.png'))[:,:,::-1].copy();im,_=render(tensor(pattern),view,f,'optimized',123);rec=evaluate(im,view,'spnv2','optimized',123,f);rec.update(resolution=N,seed91_J=sel['seed91_J'],cross_seed_delta_J=rec['J']-sel['seed91_J'],optimization_seconds=sel['optimization_seconds'],ROI_PSNR_dB=sel['ROI_PSNR_dB'],ROI_MAE=sel['ROI_MAE']);records.append(rec);csvwrite(OUT/'per_view_metrics.csv',records)
 audit=model.audit();after=state_hash(model.model.state_dict());assert before==after;guard=json.loads((OUT/'original_static_hashes.json').read_text());assert all(sha(Path(p))==h for p,h in guard.items());assert len([j for j in d.jobs if j['kind']=='image' and j['phase']=='selection'])==255
 dump(OUT/'audit.json',{'model_audit':audit,'state_dict_sha256_before':before,'state_dict_sha256_after':after,'snapshot_sha256_before':model.checkpoint_sha,'snapshot_sha256_after':sha(Path(c['checkpoints']['spnv2'])),'training_directory_written_by_experiment':False,'original_static_files_unchanged':True,'selection_optical_queries':255,'selection_queries_per_case':17,'final_optical_queries':15,'geometry_buffer_jobs':sum(j['kind']=='geometry_buffer' for j in d.jobs),'all_patterns_frozen_before_seed123':True,'all_logical_means_strict_integer127_5':True,'resolutions':NSET});dump(OUT/'results.json',{'config':c,'final':records,'selections':selected,'calibration':calrows,'rounds':outerrows,'elapsed_seconds':time.time()-started});status('optimization_complete');print('RESOLUTION_ALL_COMPLETE',flush=True)
finally:
 if d.proc is not None:(OUT/'worker/job.json').write_text(json.dumps({'id':d.jobid+1,'stop':True}));d.proc.wait(timeout=60)
