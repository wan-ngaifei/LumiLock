import cv2,numpy as np
class MockRig:
 """Gamma+affine+spatial gain/noise responder; no real-hardware claim."""
 def __init__(self,seed=7):
  self.rng=np.random.default_rng(seed);self.frame=np.zeros((1080,1920,3),np.uint8)
  y,x=np.mgrid[:600,:800];self.mask=(((x-400)/230)**2+((y-300)/220)**2<1)|((abs(y-300)<75)&(abs(x-400)<310));self.gain=(.35+.25*(x/800))[...,None]*self.mask[...,None];self.base=np.stack([.025+.008*x/800,.03+.01*y/600,.045+0*x],-1)*self.mask[...,None]
  self.H=np.array([[.29,.018,100],[-.008,.37,100],[0,0,1]],np.float32)
 def capture(self):
  projected=cv2.warpPerspective(self.frame.astype(np.float32)/255,self.H,(800,600),flags=cv2.INTER_LINEAR)
  response=self.base+self.gain*np.maximum(projected,0)**2.05;response+=self.rng.normal(0,.0015,response.shape)
  return np.rint(response.clip(0,1)*255).astype(np.uint8)
