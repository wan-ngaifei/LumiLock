import os,time,sys,subprocess,argparse,logging
from abc import ABC,abstractmethod
import cv2,numpy as np

class QuitRequested(Exception):pass
class ProjectorBase(ABC):
 @abstractmethod
 def show_raw(self,img):pass
 def show(self,pattern):
  assert np.shape(pattern)==(40,40,3);self.show_roi(pattern)
 def show_roi(self,img):
  x,y,w,h=self.roi;frame=np.zeros((1080,1920,3),np.uint8);frame[y:y+h,x:x+w]=cv2.resize(np.asarray(img,dtype=np.uint8),(w,h),interpolation=cv2.INTER_NEAREST);self.show_raw(frame)
 def show_black(self):self.show_raw(np.zeros((1080,1920,3),np.uint8))

class Projector(ProjectorBase):
 def __init__(self,monitor_index=1,roi=(420,0,1080,1080),settle_ms=400,rig=None,guard_on_exit=True,borderless_only=False):
  self.roi=tuple(roi);x,y,w,h=self.roi;assert x>=0 and y>=0 and w>0 and h>0 and x+w<=1920 and y+h<=1080
  self.settle_ms=settle_ms;self.rig=rig;self.monitor_index=monitor_index;self.guard_on_exit=guard_on_exit;self.opened=False
  if rig is None:
   import pygame
   self.pg=pygame;pygame.display.init();sizes=pygame.display.get_desktop_sizes()
   if not 0<=monitor_index<len(sizes):raise RuntimeError(f'monitor_index={monitor_index}; available displays={sizes}; enable extended desktop or use --mock')
   flags=pygame.NOFRAME if borderless_only else pygame.FULLSCREEN|pygame.NOFRAME
   self.screen=pygame.display.set_mode((1920,1080),flags,display=monitor_index);pygame.mouse.set_visible(False);self.opened=True
 def poll(self):
  if self.rig is None:
   for e in self.pg.event.get():
    if e.type==self.pg.QUIT or (e.type==self.pg.KEYDOWN and e.key in [self.pg.K_q,self.pg.K_ESCAPE]):raise QuitRequested()
 def show_raw(self,img):
  img=np.asarray(img);assert img.shape==(1080,1920,3) and img.dtype==np.uint8
  if self.rig is not None:self.rig.frame=img.copy();return
  self.poll();self.screen.blit(self.pg.surfarray.make_surface(img.transpose(1,0,2)),(0,0));self.pg.display.flip();deadline=time.monotonic()+self.settle_ms/1000
  while time.monotonic()<deadline:self.poll();time.sleep(.005)
 def close(self):
  if self.rig is not None:self.rig.frame[:]=0;return
  if not self.opened:return
  # Bypass quit-event handling while blanking. A guardian keeps output black
  # after this process exits; otherwise the bright desktop would reappear.
  try:self.screen.fill((0,0,0));self.pg.display.flip();time.sleep(.1)
  except self.pg.error:logging.exception('Projector display was lost while blanking')
  finally:self.pg.quit();self.opened=False
  if self.guard_on_exit:
   kw={'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {'start_new_session':True}
   try:subprocess.Popen([sys.executable,__file__,'--black_guard','--monitor_index',str(self.monitor_index)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,**kw)
   except OSError:logging.exception('Could not start black guardian; blank projector output manually')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--black_guard',action='store_true');p.add_argument('--monitor_index',type=int,default=1);a=p.parse_args();proj=Projector(a.monitor_index,settle_ms=0,guard_on_exit=False,borderless_only=True)
 try:
  proj.show_black()
  while True:proj.poll();time.sleep(.02)
 except (QuitRequested,KeyboardInterrupt):pass
 finally:proj.close()
