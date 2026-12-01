import os,sys,json,random,hashlib,time
from pathlib import Path
import numpy as np,cv2,torch
import torch.nn.functional as F
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(os.environ["LUMILOCK_TRAINING_RUN"]).resolve()
sys.path.insert(0,str(OUT/'code'));sys.path.insert(0,str(ROOT));torch.set_num_threads(8)
from victim_512 import build,decode
from nets.heads.anchors import compute_anchor_state
C=json.loads((OUT/'config.json').read_text());TC=C['training'];A=C['augmentation']
MU=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
SD=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
POINTS=torch.tensor(json.loads((OUT/'assets/keypoints.json').read_text()),device='cuda',dtype=torch.float32)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def jsonwrite(path,x):path.write_text(json.dumps(x,indent=2))
def atomic_torch_save(data,path):
    temporary=path.with_suffix(path.suffix+'.tmp');torch.save(data,temporary);temporary.replace(path)
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def load_rgb(row):
    image=cv2.imread(str(OUT/row['relative_path']));assert image is not None and image.shape==(512,512,3)
    return image[:,:,::-1].copy()
def normalize(x):return (x-MU)/SD
def tensors(rows,images):
    x=torch.from_numpy(np.stack([images[i] for i in range(len(rows))])).to('cuda',non_blocking=True).permute(0,3,1,2).float()/255
    R=torch.tensor(np.array([r['R'] for r in rows]),device='cuda',dtype=torch.float32)
    t=torch.tensor(np.array([r['t'] for r in rows]),device='cuda',dtype=torch.float32)
    bbox=torch.tensor(np.array([r['bbox'] for r in rows]),device='cuda',dtype=torch.float32)
    return x,R,t,bbox
def augment(x,bbox):
    """Photometric only; no image warp or label-changing transform."""
    B,_,H,W=x.shape
    shape=(B,1,1,1)
    gain=torch.empty(shape,device=x.device).uniform_(*A['brightness'])
    contrast=torch.empty(shape,device=x.device).uniform_(*A['contrast'])
    mean=x.mean((2,3),keepdim=True);x=((x-mean)*contrast+mean)*gain
    # One fresh Gaussian width per batch; independent application mask per image.
    sigma=float(np.random.uniform(*A['blur_sigma']));axis=torch.arange(-3,4,device=x.device,dtype=x.dtype)
    kernel=torch.exp(-.5*(axis/sigma)**2);kernel/=kernel.sum()
    blurred=F.conv2d(F.pad(x,(3,3,0,0),mode='reflect'),kernel[None,None,None,:].expand(3,1,1,-1),groups=3)
    blurred=F.conv2d(F.pad(blurred,(0,0,3,3),mode='reflect'),kernel[None,None,:,None].expand(3,1,-1,1),groups=3)
    apply=torch.rand(shape,device=x.device)<A['blur_probability'];x=torch.where(apply,blurred,x)
    noise_std=torch.empty(shape,device=x.device).uniform_(*A['noise_sigma']);x=(x+torch.randn_like(x)*noise_std).clamp(0,1)
    enabled=torch.rand(shape,device=x.device)<A['coarse_dropout_probability']
    holes=torch.randint(A['dropout_holes'][0],A['dropout_holes'][1]+1,shape,device=x.device)
    yy=torch.arange(H,device=x.device)[None,None,:,None];xx=torch.arange(W,device=x.device)[None,None,None,:]
    left=bbox[:,0,None,None,None];top=bbox[:,1,None,None,None]
    width=(bbox[:,2]-bbox[:,0])[:,None,None,None];height=(bbox[:,3]-bbox[:,1])[:,None,None,None]
    for h in range(A['dropout_holes'][1]):
        ww=torch.randint(A['dropout_size_px'][0],A['dropout_size_px'][1]+1,shape,device=x.device)
        hh=torch.randint(A['dropout_size_px'][0],A['dropout_size_px'][1]+1,shape,device=x.device)
        cx=left+torch.rand(shape,device=x.device)*width;cy=top+torch.rand(shape,device=x.device)*height
        mask=enabled&(holes>h)&(xx>=cx-ww/2)&(xx<cx+ww/2)&(yy>=cy-hh/2)&(yy<cy+hh/2)
        x=x.masked_fill(mask,A['dropout_fill'])
    return x.clamp(0,1)

def rotation_error(R,G):
    d=R.float()@G.float().transpose(-1,-2)
    v=torch.stack([d[:,2,1]-d[:,1,2],d[:,0,2]-d[:,2,0],d[:,1,0]-d[:,0,1]],-1)/2
    sine=v.square().sum(-1).clamp_min(1e-16).sqrt();cosine=((d.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1)
    return torch.rad2deg(torch.atan2(sine,cosine))
def project(R,t):
    xyz=POINTS[None]@R.transpose(1,2)+t[:,None]
    return xyz[:,:,:2]/xyz[:,:,2:].clamp_min(.3)*625+256
def loss_for(model,x,Rg,tg,bbox):
    # Preserve existing SPNv2-phi0 architecture; direct EfficientPose inference branch.
    features=model.backbone(x);head=model.heads[0];raw=head(features)
    # Keep geometric normalization, acos-based official loss and projection in FP32.
    with torch.autocast('cuda',enabled=False):
        return loss_from_raw(head,tuple(a.float() for a in raw),Rg.float(),tg.float(),bbox.float())
def loss_from_raw(head,raw,Rg,tg,bbox):
    _,_,R,t=decode([raw]);r=rotation_error(R,Rg)/TC['rotation_scale_deg']
    dt=(t.float()-tg).norm(dim=-1)/TC['translation_scale_m']
    tl=F.huber_loss(dt,torch.zeros_like(dt),delta=1)
    rp=F.smooth_l1_loss(project(R.float(),t.float())/TC['reprojection_scale_px'],project(Rg,tg)/TC['reprojection_scale_px'])
    anchors=compute_anchor_state(head.anchors,bbox)
    empty=(anchors==1).sum(1)==0
    if bool(empty.any()):
        # Extreme full-SO3 silhouettes must not be removed from the distribution.
        a=head.anchors[None];b=bbox[:,None]
        inter=(torch.minimum(a[:,:,2:],b[:,:,2:])-torch.maximum(a[:,:,:2],b[:,:,:2])).clamp_min(0).prod(-1)
        iou=inter/((a[:,:,2:]-a[:,:,:2]).prod(-1)+(b[:,:,2:]-b[:,:,:2]).prod(-1)-inter).clamp_min(1e-6)
        ix=iou.argmax(1);anchors[torch.arange(len(anchors),device='cuda')[empty],ix[empty]]=1
    cls=head.focal_loss(raw[0],anchors);box=head.ciou_loss(raw[1],bbox,anchors)
    speed=head.pose_loss(raw[2].float(),raw[3].float(),Rg,tg,anchors)
    total=r.mean()+TC['translation_weight']*tl+TC['reprojection_weight']*rp+TC['official_detection_weight']*(cls+box)+TC['official_positive_anchor_pose_weight']*speed
    return total,{'rotation_loss':float(r.detach().mean()),'translation_loss':float(tl.detach()),'reprojection_loss':float(rp.detach()),'positive_anchor_fallbacks':int(empty.sum())}

@torch.inference_mode()
def predict_rows(model,rows,cache=None,noise_sigma=0,noise_seed=None,batch_size=32):
    model.eval();results=[]
    generator=torch.Generator(device='cuda');generator.manual_seed(0 if noise_seed is None else noise_seed)
    for start in range(0,len(rows),batch_size):
        part=rows[start:start+batch_size]
        images=[load_rgb(r) for r in part] if cache is None else [cache[j] for j in range(start,start+len(part))]
        x,Rg,tg,bbox=tensors(part,images)
        if noise_sigma:x=(x+torch.randn(x.shape,device=x.device,generator=generator)*noise_sigma).clamp(0,1)
        with torch.autocast('cuda',enabled=False):_,_,R,t=decode(model(normalize(x),gpu=torch.device('cuda')))
        re=rotation_error(R,Rg).cpu().numpy();te=(t-tg).norm(dim=-1).cpu().numpy()
        for i,row in enumerate(part):
            results.append({'name':row['name'],'rotation_deg':float(re[i]),'translation_m':float(te[i]),'success_5deg_5cm':bool(re[i]<5 and te[i]<.05),'R_est':R[i].cpu().tolist(),'t_est':t[i].cpu().tolist()})
    return results
def aggregate(rows):
    r=np.array([x['rotation_deg'] for x in rows]);t=np.array([x['translation_m'] for x in rows])
    return {'n':len(rows),'rotation_mean_deg':float(r.mean()),'rotation_median_deg':float(np.median(r)),'translation_mean_m':float(t.mean()),'translation_median_m':float(np.median(t)),
            'successes':int(((r<5)&(t<.05)).sum()),'success_rate':float(((r<5)&(t<.05)).mean()),'score':float((r/5+t/.05).mean())}
