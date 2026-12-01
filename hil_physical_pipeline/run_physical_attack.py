import argparse,datetime,json,logging,time,csv,shutil
from pathlib import Path
import cv2,numpy as np,torch
from patterns import tensor,gray,quantize,project_mean
from projector import Projector,QuitRequested
from camera import Camera
from mock import MockRig
from calibrate import calibrate,load_calibration
from victim import FrozenVictim,rotation_y,rotation_error,targeted_loss
ROOT=Path(__file__).resolve().parent

def parser():
 p=argparse.ArgumentParser(description='Physical projection -> camera -> online surrogate -> targeted pose optimization')
 p.add_argument('--mock',action='store_true');p.add_argument('--mock_real_model',action='store_true',help='Use frozen trained model with software optics; default mock uses analytic fixture')
 p.add_argument('--model',choices=['spnv2','resnet50'],default='spnv2');p.add_argument('--checkpoint');p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
 p.add_argument('--monitor_index',type=int,default=1);p.add_argument('--proj_roi',type=int,nargs=4,default=[420,0,1080,1080]);p.add_argument('--settle_ms',type=int,default=400)
 p.add_argument('--camera_index',type=int,default=0);p.add_argument('--camera_backend',choices=['auto','dshow','msmf','v4l2'],default='auto');p.add_argument('--cam_roi',type=int,nargs=4);p.add_argument('--camera_width',type=int);p.add_argument('--camera_height',type=int)
 p.add_argument('--exposure',type=float);p.add_argument('--gain',type=float);p.add_argument('--white_balance',type=float);p.add_argument('--focus',type=float);p.add_argument('--flush_frames',type=int,default=3);p.add_argument('--avg_frames',type=int,default=3)
 p.add_argument('--target_dy_deg',type=float,default=10.);p.add_argument('--target_pose',help='JSON with R(3x3), t(3,), in camera OpenCV frame and meters')
 p.add_argument('--rounds',type=int,default=8);p.add_argument('--inner_steps',type=int,default=35);p.add_argument('--lr',type=float,default=.015);p.add_argument('--fit_steps',type=int,default=250);p.add_argument('--refine_steps',type=int,default=100)
 p.add_argument('--gray_mode',choices=['paired','single'],default='paired');p.add_argument('--skip_calib',nargs='?',const='AUTO',help='Reuse calibration directory or latest same-mode calibration');p.add_argument('--reuse_max_mae',type=float,default=.04)
 p.add_argument('--response_threshold',type=float,default=.035);p.add_argument('--code_contrast_threshold',type=float,default=.012)
 p.add_argument('--runs_dir',default=str(ROOT/'runs'));p.add_argument('--seed',type=int,default=7);p.add_argument('--no_black_guard',action='store_true',help='Do not keep black projector window on exit')
 return p
def save_json(path,data):Path(path).write_text(json.dumps(data,indent=2),encoding='utf-8')
def save_pattern(path,p):
 assert p.shape==(40,40,3) and np.array_equal(p.sum((0,1)),[204000]*3);cv2.imwrite(str(path),p[:,:,::-1])
def save_csv(path,rows):
 if not rows:return
 with Path(path).open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
 args=parser().parse_args();assert args.rounds>=0 and args.inner_steps>0;torch.set_num_threads(4);torch.manual_seed(args.seed);np.random.seed(args.seed)
 runs=Path(args.runs_dir);runs.mkdir(parents=True,exist_ok=True);run=runs/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');run.mkdir(exist_ok=False);logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(run/'run.log',encoding='utf-8')]);save_json(run/'config.json',vars(args));logging.info('RUN_DIRECTORY %s',run)
 camera=None;projector=None;victim=None;rounds=[];final=[];status='failed';started=time.perf_counter();anchor=None;proxy=None
 profile={k:getattr(args,k) for k in ['mock','proj_roi','camera_index','camera_backend','cam_roi','camera_width','camera_height','exposure','gain','white_balance','focus','flush_frames','avg_frames']}
 def capture(p,folder,name,off=False):
  folder.mkdir(parents=True,exist_ok=True)
  if off:projector.show_black()
  else:projector.show(p);save_pattern(folder/(name+'_pattern_40x40.png'),p)
  raw,rgb=camera.capture(folder,name);return rgb,tensor(rgb,args.device)
 def evaluate(image,folder,name):
  with torch.no_grad():R,t=victim(image);rot=float(rotation_error(R,targetR));trans=float((t-targett).norm())
  result={'name':name,'target_rotation_deg':rot,'target_translation_m':trans,'J':rot/5+trans/.05,'locked_5deg_5cm':rot<5 and trans<.05,'R':R.cpu().tolist(),'t':t.cpu().tolist()};save_json(folder/(name+'_pose.json'),result);return result
 try:
  rig=MockRig(args.seed) if args.mock else None;projector=Projector(args.monitor_index,args.proj_roi,args.settle_ms,rig,not args.no_black_guard)
  camera=Camera(args.camera_index,args.flush_frames,args.avg_frames,args.cam_roi,args.exposure,args.gain,args.white_balance,args.focus,args.camera_width,args.camera_height,args.camera_backend,rig);save_json(run/'camera_settings.json',camera.settings)
  victim=FrozenVictim(args.model,args.checkpoint,args.device,analytic=args.mock and not args.mock_real_model)
  rgb,x=capture(gray(),run/'baseline','off',off=True)
  with torch.no_grad():R0,t0=victim(x)
  targetR=R0@rotation_y(torch.tensor(args.target_dy_deg,device=args.device));targett=t0.clone()
  if args.target_pose:
   target=json.loads(Path(args.target_pose).read_text());targetR=torch.tensor(target['R'],device=args.device,dtype=torch.float32);targett=torch.tensor(target['t'],device=args.device,dtype=torch.float32);assert targetR.shape==(3,3) and targett.shape==(3,) and torch.isfinite(targetR).all() and torch.isfinite(targett).all();assert torch.allclose(targetR.T@targetR,torch.eye(3,device=args.device),atol=1e-4) and abs(float(torch.det(targetR))-1)<1e-4
  save_json(run/'target.json',{'R':targetR.cpu().tolist(),'t':targett.cpu().tolist(),'R0':R0.cpu().tolist(),'t0':t0.cpu().tolist(),'translation_unit':'m','definition':'baseline prediction @ local Ry(delta); no measured ground-truth claim'});evaluate(x,run/'baseline','off')
  if args.skip_calib:
   source=Path(json.loads((runs/f'latest_calibration_{"mock" if args.mock else "real"}.json').read_text())['path']) if args.skip_calib=='AUTO' else Path(args.skip_calib)
   oldprofile=json.loads((source/'hardware_profile.json').read_text())
   if oldprofile!=profile:raise RuntimeError('Calibration hardware/crop/exposure profile differs; recalibrate')
   proxy,pairs,calmetrics=load_calibration(source,args.device);save_json(run/'reused_calibration.json',{'source':str(source.resolve())});logging.info('REUSED_CALIBRATION %s',source)
  else:
   source=run/'calibration';proxy,pairs,calmetrics=calibrate(projector,camera,source,args);save_json(source/'hardware_profile.json',profile);save_json(runs/f'latest_calibration_{"mock" if args.mock else "real"}.json',{'path':str(source.resolve())})
  save_json(run/'calibration_metrics.json',calmetrics);logging.info('CALIBRATION %s',calmetrics)
  anchor=gray();rgb,x=capture(anchor,run/'baseline','gray');best=evaluate(x,run/'baseline','gray');gp=tensor(anchor,args.device);reuse=proxy.validation(gp,x);save_json(run/'current_gray_proxy_validation.json',reuse)
  if args.skip_calib and reuse['ROI_MAE']>args.reuse_max_mae:raise RuntimeError(f'Reused proxy drift MAE={reuse["ROI_MAE"]:.4f}; recalibrate before optimization')
  anchor_folder=run/'baseline';anchor_name='gray';save_pattern(run/'best_pattern.png',anchor)
  for outer in range(1,args.rounds+1):
   projector.poll();folder=run/f'round_{outer:02d}';folder.mkdir();startpattern=anchor.copy();starttensor=tensor(startpattern,args.device);p=torch.nn.Parameter(starttensor.clone());optimizer=torch.optim.Adam([p],lr=args.lr)
   with torch.no_grad():R,t=victim(proxy(p));before=float(targeted_loss(R,t,targetR,targett))
   trace=[]
   for step in range(args.inner_steps):
    projector.poll();optimizer.zero_grad();R,t=victim(proxy(p));loss=targeted_loss(R,t,targetR,targett);assert torch.isfinite(loss);loss.backward();assert p.grad is not None and torch.isfinite(p.grad).all();optimizer.step()
    with torch.no_grad():p.copy_(project_mean(p,starttensor))
    trace.append({'step':step,'J':float(loss.detach())})
   candidate=quantize(p,startpattern);candidate_tensor=tensor(candidate,args.device)
   with torch.no_grad():R,t=victim(proxy(candidate_tensor));after=float(targeted_loss(R,t,targetR,targett))
   save_pattern(folder/'pattern_40x40.png',candidate);rgb,x=capture(candidate,folder,'candidate');real=evaluate(x,folder,'candidate');oldJ=best['J'];accepted=real['J']<oldJ
   if accepted:anchor=candidate.copy();best=real;anchor_folder=folder;anchor_name='candidate';save_pattern(run/'best_pattern.png',anchor)
   else:projector.show(anchor)
   assert abs(candidate.astype(int)-startpattern.astype(int)).max()<=38
   row={'round':outer,'proxy_before':before,'proxy_after':after,'proxy_J':after,'real_J':real['J'],'accepted':accepted,'anchor_before_J':oldJ,'best_real_J':best['J'],'target_rotation_deg':real['target_rotation_deg'],'target_translation_m':real['target_translation_m'],'pattern_linf_8bit':int(abs(candidate.astype(int)-startpattern.astype(int)).max())};rounds.append(row);save_csv(run/'outer_rounds.csv',rounds);save_json(folder/'inner_trace.json',trace)
   pairs.append((candidate_tensor,x));proxy.fit(pairs,args.refine_steps,newest_weight=4);proxy.save(run/'surrogate_online.pt');save_json(run/'best_selection.json',{'round':outer,'accepted':accepted,'best':best,'capture_folder':str(anchor_folder),'capture_stem':anchor_name});logging.info('OUTER_ROUND %s',row)
  save_json(run/'pattern_frozen.json',{'selected':best,'pattern_mean':anchor.mean((0,1)).tolist()})
  for kind,p in [('off',gray()),('gray',gray()),('best',anchor)]:
   rgb,x=capture(p,run/'final',kind,off=kind=='off');record=evaluate(x,run/'final',kind);final.append(record)
  save_json(run/'final_results.json',final);status='complete'
 except (KeyboardInterrupt,QuitRequested):status='interrupted';logging.info('SAFE_INTERRUPT: best completed round retained; blanking projector')
 except Exception:
  logging.exception('RUN_FAILED: blanking projector and preserving completed captures');raise
 finally:
  try:
   if projector is not None:projector.close()
  finally:
   if camera is not None:camera.close()
  if victim is not None:save_json(run/'model_audit.json',victim.audit())
  save_json(run/'status.json',{'status':status,'elapsed_seconds':time.perf_counter()-started,'completed_rounds':len(rounds),'mock':args.mock,'trained_victim':not (args.mock and not args.mock_real_model)})
  from report import report
  report(run,rounds,final)
 if status=='failed':raise RuntimeError(f'Run failed; inspect {run}/run.log')
 print('PHYSICAL_RUN_COMPLETE',run,flush=True);return run
if __name__=='__main__':main()
