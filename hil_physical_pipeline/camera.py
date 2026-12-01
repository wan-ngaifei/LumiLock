import json,logging
from abc import ABC,abstractmethod
from pathlib import Path
import cv2,numpy as np

def preprocess(rgb,roi=None):
 h,w=rgb.shape[:2]
 if roi is None:n=min(h,w);x=(w-n)//2;y=(h-n)//2;roi=(x,y,n,n)
 x,y,rw,rh=map(int,roi)
 if x<0 or y<0 or rw<=0 or rh<=0 or x+rw>w or y+rh>h:raise ValueError(f'camera ROI {roi} outside image {(w,h)}')
 return cv2.resize(rgb[y:y+rh,x:x+rw],(512,512),interpolation=cv2.INTER_LINEAR)
class CameraBase(ABC):
 @abstractmethod
 def capture(self,folder=None,stem='capture'):pass
class Camera(CameraBase):
 def __init__(self,index=0,flush_frames=3,avg_frames=3,roi=None,exposure=None,gain=None,white_balance=None,focus=None,width=None,height=None,backend='auto',rig=None):
  self.rig=rig;self.roi=roi;self.flush_frames=flush_frames;self.avg_frames=avg_frames;assert avg_frames>0 and flush_frames>=0;self.settings=[];self.cap=None
  if rig is not None:return
  api={'auto':cv2.CAP_ANY,'dshow':cv2.CAP_DSHOW,'msmf':cv2.CAP_MSMF,'v4l2':cv2.CAP_V4L2}[backend];self.cap=cv2.VideoCapture(index,api)
  if not self.cap.isOpened():raise RuntimeError(f'Cannot open camera {index} / {backend}')
  def setprop(name,value):
   prop=getattr(cv2,'CAP_PROP_'+name,None)
   if prop is None:return
   accepted=bool(self.cap.set(prop,value));actual=float(self.cap.get(prop));row={'property':name,'requested':value,'driver_accepted':accepted,'readback':actual};self.settings.append(row);logging.info('CAMERA_PROPERTY %s',row)
  # AUTO_EXPOSURE values are backend-specific. Probe manual conventions,
  # record readback, and never claim a failed driver setting was effective.
  setprop('AUTO_EXPOSURE',1 if backend=='v4l2' else .25);setprop('AUTO_WB',0);setprop('AUTOFOCUS',0)
  for name,value in [('EXPOSURE',exposure),('GAIN',gain),('WB_TEMPERATURE',white_balance),('FOCUS',focus),('FRAME_WIDTH',width),('FRAME_HEIGHT',height)]:
   if value is not None:setprop(name,value)
  # OpenCV has no portable CAP_PROP_AUTO_GAIN. Industrial backends should
  # implement it in this interface; a manual gain request is logged above.
  self.settings.append({'property':'AUTO_GAIN','driver_accepted':False,'readback':None,'note':'No portable OpenCV auto-gain switch; disable in camera driver/SDK if exposed.'});logging.warning('AUTO_GAIN: disable and verify manually in camera driver/SDK; OpenCV provides no portable switch');setprop('BUFFERSIZE',1)
 def _read(self):
  if self.rig is not None:return self.rig.capture()
  ok,bgr=self.cap.read()
  if not ok:raise RuntimeError('Camera frame read failed')
  return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
 def capture(self,folder=None,stem='capture'):
  for _ in range(self.flush_frames):self._read()
  frames=[self._read().astype(np.float32) for _ in range(self.avg_frames)];raw=np.rint(np.mean(frames,0)).clip(0,255).astype(np.uint8);image=preprocess(raw,self.roi)
  if folder is not None:
   folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
   for suffix,im in [('raw',raw),('512',image)]:
    path=folder/f'{stem}_{suffix}.png'
    if path.exists():raise FileExistsError(path)
    cv2.imwrite(str(path),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
  return raw,image
 def close(self):
  if self.cap is not None:self.cap.release()
