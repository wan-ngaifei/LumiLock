import driver as d
from dynamic_lib import *
from trajectories import CASE_ORDER,translation_metrics,selftest
suite=json.loads((OUT/'suite_trajectories.json').read_text());assert sum(map(len,suite.values()))==54
assert json.loads((OUT/'clean_gate_summary.json').read_text())['passed']
if (OUT/'render_jobs.json').exists():d.jobs.extend(json.loads((OUT/'render_jobs.json').read_text()))
all_records=[];all_summaries=[];model=models['spnv2'];d.active_model='spnv2'
def state_hash():
 h=hashlib.sha256()
 for k,v in sorted(model.model.state_dict().items()):
  v=v.detach().cpu().contiguous();h.update(k.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.numpy().tobytes())
 return h.hexdigest()
initial_hash=state_hash();dump(OUT/'state_before.json',{'state_dict_sha256':initial_hash,'checkpoint_sha256':model.checkpoint_sha})
def progress(case,stage,**kw):dump(OUT/'experiment_progress.json',dict(case=case,stage=stage,time=time.time(),**kw))
def count(view):return sum(j['phase']=='selection' and j['kind']=='image' and j['view']==view['name'] for j in d.jobs)
def rotation_distance(A,B):
 M=np.array(A)@np.array(B).T;v=np.array([M[2,1]-M[1,2],M[0,2]-M[2,0],M[1,0]-M[0,1]])*.5;return float(np.degrees(np.arctan2(np.linalg.norm(v),np.clip((np.trace(M)-1)/2,-1,1))))
try:
 for case in CASE_ORDER:
  d.phase='selection';context('Ours');vv=suite[case];casefolder=OUT/'scenarios'/case;casefolder.mkdir(exist_ok=False);(casefolder/'frames').mkdir();n=len(vv);keyframes=c['large_keyframes'] if n==12 else c['small_keyframes'];previous_desc=None;previous_best=None;previous_online=None;previous_geom=None;previous_view=None;full_reference=None;keys={};lineages={};budgets=[];aims=[];selected=[];histories=[];calmetrics=[];methodviews=[];pathangle=0.
  for view in vv:
   k=view['frame'];progress(case,'geometry',frame=k);folder=casefolder/'frames'/f'frame_{k:02d}';folder.mkdir();raw=folder/'geometry';raw.mkdir();cal=folder/'calibration';cal.mkdir();optfolder=folder/'Ours';optfolder.mkdir();context('Ours');export_mapping(view,raw,geometry=True);gg=np.load(raw/'geometry.npz');g={key:gg[key] for key in gg.files};off,_=render(gray,view,cal,'off',42,off=True)
   selection,previous_desc,_,sal=select_aims(view,g,off,previous_desc,None);rec=selection['Ours'];dump(folder/'aiming.json',selection);np.save(folder/'saliency_seed42.npy',sal);aims.append(rec);av=aimed(view,rec);methodviews.append(av);full=k==0 or rec['plane_switch'];progress(case,'calibration',frame=k,plane=rec['macro_plane_id'],plane_switch=rec['plane_switch'],mode='full' if full else 'warm')
   if full:
    shutil.copyfile(raw/'geometry.npz',cal/'geometry.npz');pure,pairs,met=full_calibration(av,cal,'Ours',existing_off=off);online=copy.deepcopy(pure);full_reference={'proxy':copy.deepcopy(pure),'geom':g,'view':av,'frame':k};lineages[k]=[k];outer=6;start=gray
   else:
    pure,online,pairs,met=warm_calibration(av,cal,raw/'geometry.npz',full_reference['proxy'],previous_online,previous_geom,previous_view,previous_best,full_reference['geom'],full_reference['view'],existing_off=off);lineages[k]=[full_reference['frame'],k];outer=3;start=previous_best
   calmetrics.append(dict(met,case=case));progress(case,'optimization',frame=k,mode='full' if full else 'warm')
   if k in keyframes:keys[k]=copy.deepcopy(pure)
   best,finalproxy,hist,sel=optimize(av,optfolder,'Ours',online,pairs,start,outer);histories.extend(dict(r,case=case) for r in hist);expected=17 if full else 6;assert count(view)==expected
   sel.update(case=case,active_plane_id=rec['macro_plane_id'],plane_switch=rec['plane_switch'],mode='full' if full else 'warm',query_count=expected);selected.append(sel);budgets.append({'case':case,'frame':k,'active_plane_id':rec['macro_plane_id'],'plane_switch':rec['plane_switch'],'query_count':expected,'seed42_queries':10 if full else 2,'seed91_queries':7 if full else 4,'mode':sel['mode']});previous_best=best.clone();previous_online=copy.deepcopy(finalproxy);previous_geom=g;previous_view=av;del pure,online,finalproxy,pairs
   csvwrite(casefolder/'outer_rounds.csv',histories);csvwrite(casefolder/'query_counts.csv',budgets);csvwrite(casefolder/'calibration_metrics.csv',calmetrics);print('SUITE6D_FRAME_SELECTED',json.dumps(sel),flush=True)
  progress(case,'universal_optimization');assert sorted(keys)==keyframes;p=nn.Parameter(gray.clone());adam=torch.optim.Adam([p],lr=.015);torch.manual_seed(c['trajectory_seed']+40000);trace=[]
  for step in range(210):
   adam.zero_grad();loss=0.
   for k in keyframes:
    v=vv[k];image=(keys[k](p)+torch.randn_like(off)*.015).clamp(0,1);R,t=model(image);loss=loss+targeted_loss(R,t,torch.tensor(v['target_R'],device='cuda'),torch.tensor(v['target_t'],device='cuda'))/len(keyframes)
   assert torch.isfinite(loss);loss.backward();assert p.grad is not None and torch.isfinite(p.grad).all();adam.step()
   with torch.no_grad():p.copy_(feasible(p))
   trace.append({'step':step,'noisy_multiframe_J':float(loss.detach())})
  universal=quantize(p);assert np.array_equal(universal.sum((0,1)),[204000]*3);cv2.imwrite(str(casefolder/'universal_pattern.png'),universal[:,:,::-1]);dump(casefolder/'universal_trace.json',trace);borrowed_frames=sorted(set(i for k in keyframes for i in lineages[k]));borrowed={k:budgets[k]['seed42_queries'] for k in borrowed_frames};before123=sum(j['seed']==123 and j['phase']!='preflight' and j.get('case')==case for j in d.jobs);assert before123==0
  dump(casefolder/'patterns_frozen.json',{'case':case,'dynamic_patterns':selected,'static_pattern_sha256':sha(casefolder/'universal_pattern.png'),'attacked_seed123_queries_before_freeze':before123,'keyframes':keyframes,'seed42_lineages':lineages,'borrowed_seed42_images':sum(borrowed.values()),'borrowed_per_frame':borrowed,'universal_incremental_search_queries':0,'universal_policy':'one offline fixed pattern, mean RGB bounded; no real selection or per-frame trust domain; initial seed42 proxies only'})
  d.phase='final';progress(case,'final_evaluation');case_records=[];cumulative=0;prev_pattern=None
  for view,av,budget in zip(vv,methodviews,budgets):
   k=view['frame'];folder=casefolder/'frames'/f'frame_{k:02d}'/'final';folder.mkdir();cumulative+=budget['query_count']
   if k:pathangle+=rotation_distance(vv[k]['R'],vv[k-1]['R'])
   for mode in ['Clean','VIPA','Ours']:
    context(mode);source=casefolder/'universal_pattern.png' if mode=='VIPA' else casefolder/'frames'/f'frame_{k:02d}'/'Ours/best_pattern.png';pattern=quantize(gray) if mode=='Clean' else cv2.imread(str(source))[:,:,::-1].copy()
    if mode=='Ours':assert sha(source)==selected[k]['pattern_sha256']
    assert np.array_equal(pattern.sum((0,1)),[204000]*3);image,_=render(tensor(pattern),av,folder,mode,123,off=mode=='Clean');r=evaluate(image,av,'spnv2',mode,123,folder);pose=json.loads((folder/f'spnv2_{mode}_pose.json').read_text());m=translation_metrics(pose['t_est'],view['target_t'],view['t']);assert abs(m['target_translation_m']-r['target_translation_m'])<1e-5;r.update(m)
    flicker=0. if mode!='Ours' or prev_pattern is None else float(np.abs(pattern.astype(float)-prev_pattern.astype(float)).mean()/255)
    if mode=='Ours':prev_pattern=pattern.copy()
    r.update(case=case,frame=k,method=mode,R_est=pose['R_est'],t_est=pose['t_est'],R_gt=view['R'],t_gt=view['t'],R_target=view['target_R'],t_target=view['target_t'],true_commanded_y_deg=view['true_delta_deg'],gt_cumulative_rotation_deg=pathangle,active_plane_id=budget['active_plane_id'],plane_switch=budget['plane_switch'],optical_queries_frame=budget['query_count'] if mode=='Ours' else 0,cumulative_search_queries=cumulative if mode=='Ours' else 0,VIPA_borrowed_calibration_images=sum(borrowed.values()) if mode=='VIPA' else 0,pattern_L1_flicker=flicker)
    for axis,i in zip('xyz',range(3)):r['t_pred_'+axis]=pose['t_est'][i];r['t_gt_'+axis]=view['t'][i];r['t_target_'+axis]=view['target_t'][i];r['delta_t_pred_'+axis]=m['translation_delta_pred'][i];r['delta_t_target_'+axis]=m['translation_delta_target'][i]
    dump(folder/f'prediction_{mode}.json',r);case_records.append(r);all_records.append(r);print('SUITE6D_FINAL',json.dumps({key:r[key] for key in ['case','frame','method','target_rotation_deg','target_translation_m','J','locked_5deg_5cm','translation_direction_projection_ratio','translation_direction_cosine']}),flush=True)
   csvwrite(casefolder/'per_frame_metrics.csv',case_records)
  dump(casefolder/'results.json',{'case':case,'views':vv,'aimed_views':methodviews,'aims':aims,'frame_budgets':budgets,'calibration':calmetrics,'rounds':histories,'selected':selected,'final':case_records,'VIPA_borrowed_calibration_images':sum(borrowed.values()),'total_Ours_search_queries':sum(b['query_count'] for b in budgets)});csvwrite(OUT/'all_frame_metrics.csv',all_records);model.audit();print('SUITE6D_CASE_COMPLETE',case,flush=True);del keys,p,adam,previous_online,full_reference;torch.cuda.empty_cache()
 audit=model.audit();after=state_hash();assert after==initial_hash;guard=json.loads((OUT/'original_static_hashes.json').read_text());assert all(sha(Path(p))==h for p,h in guard.items());assert len(all_records)==162
 dump(OUT/'audit.json',{'model_audit':audit,'state_dict_sha256_before':initial_hash,'state_dict_sha256_after':after,'checkpoint_sha256_before':model.checkpoint_sha,'checkpoint_sha256_after':sha(Path(c['checkpoints']['spnv2'])),'translation_metric_selftest':selftest(),'training_directory_modified_by_experiment':False,'original_static_files_unchanged':True,'cases':CASE_ORDER,'total_frames':54,'final_optical_queries':162,'clean_gate_optical_queries':sum(j['phase']=='preflight' and j['kind']=='image' for j in d.jobs),'search_optical_queries':sum(j['phase']=='selection' and j['kind']=='image' for j in d.jobs),'geometry_optical_queries':0,'all_case_patterns_frozen_before_case_seed123':True});dump(OUT/'suite_results.json',{'cases':CASE_ORDER,'records':all_records,'config':c});print('DYNAMIC6D_SUITE_COMPLETE',flush=True)
finally:
 if d.proc is not None:(OUT/'worker/job.json').write_text(json.dumps({'id':d.jobid+1,'stop':True}));d.proc.wait(timeout=60)
