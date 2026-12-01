from training_common import *
import argparse,copy,signal,fcntl,math,csv
from concurrent.futures import ThreadPoolExecutor
from torchvision.models import resnet50
ap=argparse.ArgumentParser();ap.add_argument('--model',choices=['spnv2','resnet50'],required=True);ap.add_argument('--probe',action='store_true');ap.add_argument('--resume',type=Path);args=ap.parse_args();run=OUT/'training'/args.model;run.mkdir(exist_ok=True);seed_all(TC['seed']+(args.model=='resnet50'));torch.backends.cudnn.benchmark=False;cv2.setNumThreads(1)
cfgm=TC if args.model=='spnv2' else C['resnet50'];batch_size=cfgm['batch_size'];stop=[False]
for sig in [signal.SIGINT,signal.SIGTERM,signal.SIGUSR1]:signal.signal(sig,lambda *_:stop.__setitem__(0,True))
class ResNetPose(nn.Module):
 def __init__(self,mean,scale):
  super().__init__();self.backbone=resnet50(weights=None);self.backbone.fc=nn.Identity();self.head=nn.Sequential(nn.Linear(2048,512),nn.ReLU(),nn.Linear(512,9));self.register_buffer('translation_mean',torch.tensor(mean,dtype=torch.float32));self.register_buffer('translation_scale',torch.tensor(scale,dtype=torch.float32))
 def forward(self,x):
  p=self.head(self.backbone(x)).float();a=F.normalize(p[:,:3],dim=-1);b=F.normalize(p[:,3:6]-(a*p[:,3:6]).sum(-1,keepdim=True)*a,dim=-1);return torch.stack([a,b,torch.cross(a,b,dim=-1)],dim=-1),p[:,6:]*self.translation_scale+self.translation_mean
def initialize(rows):
 if args.model=='spnv2':
  model,cfg=build(False);checkpoint=Path(TC['initial_checkpoint']);model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict']);initial={'initialization':'transfer from configured compatible SPNv2 EMA; new run only','source':str(checkpoint),'sha256':sha(checkpoint)}
 else:
  ts=np.array([r['t'] for r in rows]);mean=ts.mean(0);scale=ts.std(0).clip(.01);model=ResNetPose(mean,scale);path=OUT/'assets/resnet50-11ad3fa6.pth';assert sha(path).startswith('11ad3fa6');state=torch.load(path,map_location='cpu',weights_only=True);state.pop('fc.weight');state.pop('fc.bias');model.backbone.load_state_dict(state);initial={'initialization':'official ImageNet1K V2 ResNet50 backbone; new 6D rotation/translation head','source':str(path),'sha256':sha(path),'translation_mean':mean.tolist(),'translation_scale':scale.tolist()}
 return model.cuda(),initial
def predict(model,x):
 if args.model=='spnv2':_,_,R,t=decode(model(x,gpu=torch.device('cuda')));return R,t
 return model(x)
def loss_for_model(model,x,Rg,tg,bbox):
 if args.model=='spnv2':return loss_for(model,x,Rg,tg,bbox)[0]
 R,t=model(x)
 with torch.autocast('cuda',enabled=False):
  rot=rotation_error(R,Rg).mean()/5;dist=(t-tg).norm(dim=-1)/.05;translation=F.huber_loss(dist,torch.zeros_like(dist));rp=F.smooth_l1_loss(project(R,t)/5,project(Rg,tg)/5);return rot+2*translation+.1*rp
@torch.inference_mode()
def evaluate(model,rows,cache=None,noise=0):
 model.eval();results=[];generator=torch.Generator(device='cuda').manual_seed(2026112904)
 for start in range(0,len(rows),batch_size):
  part=rows[start:start+batch_size];ims=cache[start:start+len(part)] if cache is not None else [load_rgb(r) for r in part];x,Rg,tg,bbox=tensors(part,ims)
  if noise:x=(x+torch.randn(x.shape,device='cuda',generator=generator)*noise).clamp(0,1)
  R,t=predict(model,normalize(x));re=rotation_error(R,Rg);te=(t-tg).norm(dim=-1)
  for i,r in enumerate(part):results.append({'name':r['name'],'rotation_deg':float(re[i]),'translation_m':float(te[i]),'success_5deg_5cm':bool(re[i]<5 and te[i]<.05),'R_est':R[i].cpu().tolist(),'t_est':t[i].cpu().tolist()})
 return results
if args.probe:
 import faulthandler
 faulthandler.dump_traceback_later(45,repeat=True)
 rows=[json.loads(x) for x in (OUT/'data/train/labels.jsonl').read_text().splitlines()[:batch_size]];assert len(rows)==batch_size;model,initial=initialize(rows);model.train();x,Rg,tg,bbox=tensors(rows,[load_rgb(r) for r in rows]);optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5);scaler=torch.amp.GradScaler('cuda',init_scale=16);saved=next(model.parameters()).detach().clone();timings=[]
 for i in range(3):
  start=time.perf_counter();optimizer.zero_grad(set_to_none=True);print('PROBE_FORWARD_START',i,flush=True)
  with torch.autocast('cuda',dtype=torch.float16):loss=loss_for_model(model,normalize(augment(x,bbox)),Rg,tg,bbox)
  assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(optimizer);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(optimizer);scaler.update();torch.cuda.synchronize();timings.append(time.perf_counter()-start);print('PROBE_STEP',args.model,i,float(loss),float(norm),flush=True)
 assert not torch.equal(saved,next(model.parameters()).detach()) and all(torch.isfinite(p).all() for p in model.parameters());jsonwrite(run/'probe_passed.json',{'model':args.model,'input_shape':list(x.shape),'loss_finite':True,'parameters_updated':True,'seconds_per_step':timings,'peak_gpu_GiB':torch.cuda.max_memory_allocated()/2**30,'initialization':initial});sys.exit(0)
assert (OUT/'DATASET_COMPLETE.json').exists();lock=(run/'train.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert args.resume or not (run/'TRAINING_STARTED.json').exists();jsonwrite(run/'TRAINING_STARTED.json',{'pid':os.getpid(),'time':time.time(),'resume':str(args.resume) if args.resume else None})
train=json.loads((OUT/'data/train/labels.json').read_text());val=json.loads((OUT/'data/val/labels.json').read_text());assert len(train)==C['counts']['train'] and len(val)==C['counts']['val']
with ThreadPoolExecutor(max_workers=8) as pool:images=list(pool.map(load_rgb,train));valimages=list(pool.map(load_rgb,val))
print('RGB_CACHE_READY',args.model,len(images),len(valimages),flush=True);model,initial=initialize(train);jsonwrite(run/'initialization.json',initial);ema=copy.deepcopy(model).eval().requires_grad_(False)
heads=model.heads if args.model=='spnv2' else model.head;opt=torch.optim.AdamW([{'params':model.backbone.parameters(),'lr':cfgm['lr_backbone']},{'params':heads.parameters(),'lr':cfgm['lr_heads']}],weight_decay=1e-4)
epochs=cfgm['max_epochs'];scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda e:.1+.9*(e+1)/3 if e<3 else .005+.995*.5*(1+math.cos(math.pi*(e-3)/max(1,epochs-3))));scaler=torch.amp.GradScaler('cuda',init_scale=16);history=[];best=None;bestepoch=0;stale=0;start_epoch=0;steps=math.ceil(len(train)/batch_size);started=time.time()
if args.resume:
 ck=torch.load(args.resume,map_location='cpu',weights_only=False);assert ck['full_state'] and ck['model_name']==args.model;model.load_state_dict(ck['model']);ema.load_state_dict(ck['ema']);opt.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler']);start_epoch=ck['epoch'];best=ck['best'];bestepoch=ck['best_epoch'];stale=ck['stale'];history=ck['history'];random.setstate(ck['rng_python']);np.random.set_state(ck['rng_numpy']);torch.set_rng_state(ck['rng_torch']);torch.cuda.set_rng_state_all(ck['rng_cuda'])
else:
 best=aggregate(evaluate(ema,val,valimages));atomic_torch_save({'state_dict':ema.state_dict(),'epoch':0,'validation':best,'model_name':args.model,'config':C},run/'best_ema.pt');jsonwrite(run/'best_ema_validation.json',dict(best,epoch=0));print('INITIAL_VALIDATION',args.model,json.dumps(best),flush=True)
for epoch in range(start_epoch,epochs):
 et=time.time();model.train()
 for module in model.modules():
  if isinstance(module,nn.modules.batchnorm._BatchNorm):
   module.momentum=.01
   if epoch<3:module.eval()
 order=np.random.permutation(len(train));losses=[];skipped=0;consecutive=0
 for step,start in enumerate(range(0,len(train),batch_size)):
  ix=order[start:start+batch_size];rows=[train[i] for i in ix];x,Rg,tg,bbox=tensors(rows,[images[i] for i in ix]);opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.float16):loss=loss_for_model(model,normalize(augment(x,bbox)),Rg,tg,bbox)
  assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(opt);scaler.update();finite=bool(torch.isfinite(norm));skipped+=not finite;consecutive=0 if finite else consecutive+1;assert consecutive<20,'Repeated nonfinite gradients';losses.append(float(loss.detach()))
  with torch.no_grad():
   decay=min(.999,(1+epoch*steps+step)/(10+epoch*steps+step));state=model.state_dict()
   for k,v in ema.state_dict().items():
    if v.is_floating_point() and not k.endswith(('.anchors','.strides','.running_mean','.running_var')):v.mul_(decay).add_(state[k],alpha=1-decay)
    else:v.copy_(state[k])
  if step%100==0:print('TRAIN_STEP',args.model,epoch+1,step,steps,float(loss.detach()),flush=True)
 scheduler.step();validation=aggregate(evaluate(ema,val,valimages));improved=validation['success_rate']>best['success_rate'] or (validation['success_rate']==best['success_rate'] and validation['score']<best['score'])
 if improved:
  best=validation;bestepoch=epoch+1;stale=0;atomic_torch_save({'state_dict':ema.state_dict(),'epoch':epoch+1,'validation':best,'model_name':args.model,'config':C},run/'best_ema.pt');jsonwrite(run/'best_ema_validation.json',dict(best,epoch=epoch+1))
 else:stale+=1
 assert skipped<max(5,steps*.1),'Too many nonfinite optimizer steps';row={'epoch':epoch+1,'train_loss':float(np.mean(losses)),'val_rotation_mean_deg':validation['rotation_mean_deg'],'val_translation_mean_m':validation['translation_mean_m'],'val_success_rate':validation['success_rate'],'val_score':validation['score'],'best_epoch':bestepoch,'amp_skipped_steps':skipped,'epoch_seconds':time.time()-et,'elapsed_seconds':time.time()-started};history.append(row)
 with (run/'training.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(history)
 torch.cuda.synchronize();atomic_torch_save({'full_state':True,'model_name':args.model,'epoch':epoch+1,'model':model.state_dict(),'ema':ema.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'best':best,'best_epoch':bestepoch,'stale':stale,'history':history,'rng_python':random.getstate(),'rng_numpy':np.random.get_state(),'rng_torch':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),'config':C},run/'resume_latest.pt');jsonwrite(run/'checkpoint_status.json',dict(row,full_state=True));print('EPOCH_CHECKPOINT_SAVED',args.model,json.dumps(row),flush=True)
 if stop[0] or (run/'STOP_AFTER_EPOCH').exists():jsonwrite(run/'PAUSED.json',{'epoch':epoch+1});sys.exit(0)
 if epoch+1>=60 and stale>=30:break
jsonwrite(run/'TRAINING_COMPLETE.json',{'epochs':epoch+1,'best_epoch':bestepoch,'best_validation':best,'best_ema_sha256':sha(run/'best_ema.pt'),'test_opened':False});print('TRAINING_COMPLETE',args.model,flush=True)
