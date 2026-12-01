import bpy,sys,json,time,math
import numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
from mathutils.bvhtree import BVHTree
sys.path.insert(0,str(Path(__file__).resolve().parent))
from location import ROOT as R, RUN as O
sys.path.insert(0,str(R))
from simulation.projector import create
from simulation.build_scene import aim
c=json.loads((O/'config.json').read_text());s=bpy.context.scene;cam=s.camera;target=bpy.data.objects['HIL_Satellite'];sun=bpy.data.objects['DistantSun']
meshes=[o for o in s.objects if o.type=='MESH'];assert all(o.parent==target for o in meshes)
canonical=np.array([list(o.matrix_local@v.co) for o in meshes for v in o.data.vertices],float)
proj,texture=create({'projector':{'location':c['projector_location'],'look_at':[0,0,0],'fov_deg':c['fov_deg'],'power':c['power']}});proj.data.shadow_soft_size=.008;texture.interpolation='Linear';proj.hide_render=True
s.render.use_persistent_data=True;s.cycles.samples=16;s.cycles.use_adaptive_sampling=False;s.cycles.use_denoising=False
pref=bpy.context.preferences.addons['cycles'].preferences;pref.compute_device_type='OPTIX';pref.get_devices()
for dev in pref.devices:dev.use=dev.type=='OPTIX'
s.cycles.device='GPU'
C=Matrix.Diagonal((1,-1,-1,1));last=-1;active_fov=float(c['fov_deg'])
def geometry(row,folder):
 start=time.perf_counter();verts=[];polys=[];materials=[]
 for obj in meshes:
  mesh=obj.data;mesh.calc_loop_triangles();offset=len(verts);verts.extend([obj.matrix_world@v.co for v in mesh.vertices])
  for tri in mesh.loop_triangles:
   polys.append(tuple(offset+i for i in tri.vertices));name=mesh.materials[tri.material_index].name if len(mesh.materials) else '';materials.append(name)
 bvh=BVHTree.FromPolygons(verts,polys,all_triangles=True);P=Vector(c['projector_location']);eps=c['ray_epsilon_m'];K=np.array(row['K']);X=[];N=[];UV=[];vis=[];cos=[];mat=[]
 box=row['bbox'];axes=cam.matrix_world.to_3x3();origin=cam.matrix_world.translation
 for y in range(max(0,int(box[1])-2),min(512,int(math.ceil(box[3]))+3)):
  for x in range(max(0,int(box[0])-2),min(512,int(math.ceil(box[2]))+3)):
   direction=axes@Vector(((x+.5-K[0,2])/K[0,0],-(y+.5-K[1,2])/K[1,1],-1));loc,n,face,d=bvh.ray_cast(origin,direction.normalized(),100)
   if loc is None:continue
   if n.dot(origin-loc)<0:n=-n
   delta=loc-P;distance=delta.length;hit,_,_,hd=bvh.ray_cast(P,delta.normalized(),distance+eps)
   clear=hit is not None and hd>=distance-eps
   incidence=max(0.,n.dot((P-loc).normalized()));X.append(list(loc));N.append(list(n));UV.append([x,y]);vis.append(clear);cos.append(incidence);mat.append(materials[face])
 np.savez_compressed(folder/'geometry.npz',X=np.array(X),normal=np.array(N),uv=np.array(UV),visible=np.array(vis),cosine=np.array(cos),material=np.array(mat))
 return {'geometry_seconds':time.perf_counter()-start,'camera_surface_pixels':len(X),'covisible_pixels':int(np.sum(np.array(vis)&(np.array(cos)>0))),'normal_rule':'geometric triangle normal oriented toward camera-side for two-sided CAD surfaces'}
while True:
 try:j=json.loads((O/'worker/job.json').read_text())
 except (FileNotFoundError,json.JSONDecodeError):time.sleep(.05);continue
 if j['id']==last:time.sleep(.05);continue
 if j.get('stop'):break
 last=j['id'];row=j['row'];T=Matrix.Identity(4)
 for a in range(3):
  for b in range(3):T[a][b]=row['R'][a][b]
  T[a][3]=row['t'][a]
 target.matrix_world=cam.matrix_world@C@T;sun.location=Vector(row['light']['toward_sun_world'])*10;aim(sun,[0,0,0]);sun.data.energy=row['light']['energy'];bpy.context.view_layer.update()
 if j.get('auto_bbox'):
  xyz=canonical@np.array(row['R']).T+np.array(row['t']);K=np.array(row['K']);uvs=xyz[:,:2]/xyz[:,2:]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]];row['bbox']=[float(uvs[:,0].min()),float(uvs[:,1].min()),float(uvs[:,0].max()),float(uvs[:,1].max())]
 folder=O/j['folder'];meta={'bbox':row['bbox']}
 if j.get('geometry'):meta.update(geometry(row,folder))
 requested_fov=float(j.get('fov_deg',c['fov_deg']))
 if abs(requested_fov-active_fov)>1e-7:
  bpy.data.objects.remove(proj,do_unlink=True)
  proj,texture=create({'projector':{'location':c['projector_location'],'look_at':j.get('aim') or [0,0,0],'fov_deg':requested_fov,'power':c['power']}})
  proj.data.shadow_soft_size=.008;texture.interpolation='Linear';active_fov=requested_fov
 if j.get('aim') is not None:aim(proj,j['aim'])
 meta.update(effective_fov_deg=active_fov,outer_spot_deg=math.degrees(proj.data.spot_size),power=proj.data.energy)
 if j.get('uv_output'):
  uv_start=time.perf_counter()
  geom=np.load(folder/'geometry.npz');uv=geom['uv'];inverse=np.array(proj.matrix_world.inverted());local=geom['X']@inverse[:3,:3].T+inverse[:3,3];tan=math.tan(math.radians(active_fov)/2)
  u=.5+local[:,0]/local[:,2]/(2*tan);v=.5+local[:,1]/local[:,2]/(2*tan);grid=np.full((512,512,2),3.,np.float32);grid[uv[:,1],uv[:,0]]=np.stack([2*u-1,1-2*v],-1)
  good=geom['visible']&(geom['cosine']>0)&(local[:,2]<0)&(u>=0)&(u<=1)&(v>=0)&(v<=1);valid=np.zeros((512,512),bool);valid[uv[:,1],uv[:,0]]=good;np.save(j['uv_output'],grid);np.save(j['uv_output'].replace('.npy','_valid.npy'),valid)
 if j.get('uv_output'):meta['uv_export_seconds']=time.perf_counter()-uv_start
 proj.data.energy=float(j.get('power',c['power']));meta['power']=proj.data.energy
 if j.get('geometry_only'):
  meta.update(render_seconds=0.,geometry_only=True)
  (O/'worker/done.json').write_text(json.dumps({'id':last,'metadata':meta}))
  continue
 proj.hide_render=j.get('off',False);texture.image=bpy.data.images.load(str(O/'patterns'/j.get('pattern','gray_slide.png')),check_existing=False)
 s.cycles.seed=row['render_seed'];s.render.filepath=str(O/j['output']);start=time.perf_counter();bpy.ops.render.render(write_still=True);meta['render_seconds']=time.perf_counter()-start;bpy.data.images.remove(texture.image)
 (O/'worker/done.json').write_text(json.dumps({'id':last,'metadata':meta}))
