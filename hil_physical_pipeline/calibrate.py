import time,json
from pathlib import Path
import cv2,numpy as np,torch
from patterns import gray,random_pattern,tensor
from surrogate import OpticalProxy

def binary_to_gray(values):return values^(values>>1)
def gray_to_binary(values):
 result=values.copy();shift=1
 while shift<64:result^=result>>shift;shift<<=1
 return result
def decode_gray(images,black,white,paired=True,min_response=.035,min_bit_contrast=.012):
 """Six MSB-first Gray bits per axis. Paired=24 images, single=12."""
 reference=(black.mean(2)+white.mean(2))*.5;valid=(white-black).mean(2)>min_response;coords=[];k=0
 for axis in range(2):
  code=np.zeros(black.shape[:2],np.uint8)
  for bit in range(5,-1,-1):
   positive=images[k].mean(2);k+=1
   if paired:negative=images[k].mean(2);k+=1;diff=positive-negative;valid&=abs(diff)>min_bit_contrast;flag=diff>0
   else:valid&=abs(positive-reference)>min_bit_contrast*.5;flag=positive>reference
   code|=flag.astype(np.uint8)<<bit
  decoded=gray_to_binary(code);valid&=decoded<40;coords.append((decoded.astype(np.float32)+.5)/40)
 return np.stack(coords,-1),valid

def calibrate(projector,camera,folder,args):
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=False);start=time.perf_counter();device=args.device;captures=[]
 def acquire(pattern,name,raw=False):
  if raw:projector.show_black()
  else:projector.show_roi(pattern)
  _,rgb=camera.capture(folder,name);cv2.imwrite(str(folder/f'{name}_pattern.png'),cv2.cvtColor(pattern,cv2.COLOR_RGB2BGR));im=rgb.astype(np.float32)/255;captures.append(name);return im
 levels=[0,32,64,96,128,160,192,224,255];uniform=[acquire(np.full((40,40,3),level,np.uint8),f'gamma_{level:03d}') for level in levels];black,white=uniform[0],uniform[-1];response=(white-black).mean(2);mask=response>args.response_threshold
 if mask.sum()<250:raise RuntimeError('Too few responding pixels: check projector ROI, camera exposure and framing')
 curves=[];gammas=[];x=np.array(levels)/255
 for ch in range(3):
  gain=white[:,:,ch]-black[:,:,ch];good=mask&(gain>.03)&(white[:,:,ch]<.995)
  if good.sum()<100:good=mask&(gain>.03)
  if good.sum()<100:raise RuntimeError(f'Insufficient unsaturated channel {ch} response')
  curve=np.array([np.median(((im[:,:,ch]-black[:,:,ch])/(gain+1e-6))[good]) for im in uniform]).clip(0,1);candidates=np.linspace(.5,4,701);gamma=float(candidates[np.argmin(((x[None]**candidates[:,None]-curve)**2).mean(1))]);curves.append(curve.tolist());gammas.append(gamma)
 np.savez_compressed(folder/'gamma_response.npz',levels=levels,curves=curves,gamma=gammas)
 codeimgs=[];paired=args.gray_mode=='paired';xx,yy=np.meshgrid(np.arange(40,dtype=np.uint8),np.arange(40,dtype=np.uint8))
 for axis,coords in [('x',xx),('y',yy)]:
  codes=binary_to_gray(coords)
  for bit in range(5,-1,-1):
   p=np.repeat((((codes>>bit)&1)*255)[:,:,None],3,2);codeimgs.append(acquire(p,f'code_{axis}_{bit}_pos'))
   if paired:codeimgs.append(acquire(255-p,f'code_{axis}_{bit}_neg'))
 uv,valid=decode_gray(codeimgs,black,white,paired,args.response_threshold,args.code_contrast_threshold);valid&=mask
 if valid.sum()<250:raise RuntimeError('Gray-code decode produced too few valid pixels; use paired mode or improve focus/exposure')
 off=acquire(np.zeros((40,40,3),np.uint8),'off',raw=True);gp=gray();grayimage=acquire(gp,'gray');gain=(grayimage-off)/np.power(.5,np.array(gammas))[None,None];proxy=OpticalProxy(off,gain.clip(0,8),uv,valid,gammas,device);pairs=[(tensor(gp,device),tensor(np.rint(grayimage*255).astype(np.uint8),device))];rng=np.random.default_rng(52);held=None
 for i in range(6):
  p=random_pattern(rng);image=acquire(p,f'random_{i}');pair=(tensor(p,device),tensor(np.rint(image*255).astype(np.uint8),device))
  if i==5:held=pair
  else:pairs.append(pair)
 proxy.fit(pairs,args.fit_steps);metrics=proxy.validation(*held);metrics.update(gamma=gammas,gray_mode=args.gray_mode,structured_light_frame_count=len(codeimgs),capture_count=len(captures),seconds=time.perf_counter()-start,random_5_excluded_from_fit=True,projector_roi=list(projector.roi));proxy.save(folder/'surrogate.pt');np.savez_compressed(folder/'mapping.npz',uv=uv,valid_mask=valid);torch.save({'patterns':[p.cpu() for p,im in pairs],'images':[im.cpu() for p,im in pairs]},folder/'fit_pairs.pt');(folder/'calibration_metrics.json').write_text(json.dumps(metrics,indent=2))
 with torch.no_grad():pred=proxy(held[0])[0].cpu().numpy().transpose(1,2,0);real=held[1][0].cpu().numpy().transpose(1,2,0)
 uv_vis=np.dstack([uv[:,:,0],uv[:,:,1],np.zeros_like(valid)]).clip(0,1);uv_vis[~valid]=0;res=np.abs(pred-real).mean(2);resvis=cv2.applyColorMap(np.uint8(np.minimum(res/.1,1)*255),cv2.COLORMAP_TURBO)[:,:,::-1];panels=[np.repeat(valid[:,:,None],3,2)*255,np.uint8(uv_vis*255),np.uint8(pred*255),resvis];debug=np.concatenate(panels,1).astype(np.uint8);cv2.imwrite(str(folder/'calibration_debug.png'),debug[:,:,::-1]);return proxy,pairs,metrics

def load_calibration(folder,device):
 folder=Path(folder);proxy=OpticalProxy.load(folder/'surrogate.pt',device);d=torch.load(folder/'fit_pairs.pt',map_location=device,weights_only=True);pairs=list(zip(d['patterns'],d['images']));return proxy,pairs,json.loads((folder/'calibration_metrics.json').read_text())
