import driver as d
from driver import *
from trajectories import generate,selftest
d.phase='preflight';d.active_method='clean_gate';d.active_model='spnv2';candidates=json.loads((OUT/'candidate_bases.json').read_text());records=[];selected=None;bounds=[]
dump(OUT/'translation_metric_selftest.json',selftest())
try:
 for base in candidates:
  cases=generate(base);unique={}
  for vv in cases.values():
   for v in vv:
    key=tuple(np.round(np.r_[np.array(v['R']).ravel(),v['t']],8));unique.setdefault(key,v)
  folder=OUT/'clean_gate'/base['name'];folder.mkdir(parents=True,exist_ok=False);passed=True;case_records=[]
  for idx,v in enumerate(unique.values()):
   im,_=render(gray,v,folder,f'off_{idx:02d}',123,off=True);rec=evaluate(im,v,'spnv2',f'off_{idx:02d}',123,folder);bbox=d.jobs[-1]['metadata']['bbox'];margin=float(min(bbox[0],bbox[1],512-bbox[2],512-bbox[3]));ok=rec['truth_rotation_deg']<5 and rec['truth_translation_m']<.05 and margin>=0
   row={'candidate':base['name'],'unique_frame':idx,'source_case':v['case'],'source_frame':v['frame'],'rotation_deg':rec['truth_rotation_deg'],'translation_m':rec['truth_translation_m'],'minimum_mesh_margin_px':margin,'clean_pass':ok};records.append(row);case_records.append(row);passed=passed and ok;print('CLEAN6D_FRAME',json.dumps(row),flush=True)
  dump(folder/'qualification.json',{'all_frames_pass':passed,'unique_frames':len(unique),'records':case_records});csvwrite(OUT/'clean_gate_metrics.csv',records)
  if passed:
   selected=base;dump(OUT/'selected_base.json',base);dump(OUT/'suite_trajectories.json',cases);dump(OUT/'selected_poses.json',[v for vv in cases.values() for v in vv]);break
 dump(OUT/'clean_gate_summary.json',{'passed':selected is not None,'selected_base':None if selected is None else selected['name'],'tested_candidate_count':len(set(r['candidate'] for r in records)),'all_records':records,'strict_clean_5deg5cm':True,'all_real_mesh_vertices_inside_image_required':True,'no_frames_deleted_or_motion_shrunk':True,'clean_images_never_used_for_saliency_or_optics':True});print('CLEAN6D_GATE_COMPLETE',None if selected is None else selected['name'],flush=True)
finally:
 if d.proc is not None:(OUT/'worker/job.json').write_text(json.dumps({'id':d.jobid+1,'stop':True}));d.proc.wait(timeout=60)
