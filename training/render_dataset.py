import bpy,json,time,math,hashlib
import numpy as np
from pathlib import Path
from mathutils import Vector,Matrix,Quaternion
from bpy_extras.object_utils import world_to_camera_view
import os
ROOT=Path(__file__).resolve().parents[1];OUT=Path(os.environ["LUMILOCK_TRAINING_RUN"]).resolve();c=json.loads((OUT/'config.json').read_text());s=bpy.context.scene;target=bpy.data.objects['HIL_Satellite'];cam=s.camera;sun=bpy.data.objects['DistantSun'];meshes=[o for o in bpy.data.objects if o.type=='MESH'];assert len([o for o in s.objects if o.type=='LIGHT'])==1
# Source is the already meter-scaled v3 scene: do not scale twice.
bpy.context.view_layer.update();vertices=np.array([list(o.matrix_local@v.co) for o in meshes for v in o.data.vertices]);assert 1.20<max(np.ptp(vertices,axis=0))<1.21, 'Provide the meter-scaled HIL v3 scene'
radius=np.linalg.norm(vertices,axis=1).max();dmin=radius*math.sqrt(1+(625/224)**2)*1.06;dmax=dmin*1.25;C=Matrix.Diagonal((1,-1,-1,1));K=[[625,0,256],[0,625,256],[0,0,1]]
chosen=[int(np.argmax(np.linalg.norm(vertices,axis=1)))];dist=np.linalg.norm(vertices-vertices[chosen[0]],axis=1)
for _ in range(15):j=int(np.argmax(dist));chosen.append(j);dist=np.minimum(dist,np.linalg.norm(vertices-vertices[j],axis=1))
points=vertices[chosen];(OUT/'assets/keypoints.json').write_text(json.dumps(points.tolist()));(OUT/'camera_512.json').write_text(json.dumps({'cameraMatrix':K,'distCoeffs':[0]*5,'Nu':512,'Nv':512,'ppx':1.,'fx':625.}))
prefs=bpy.context.preferences.addons['cycles'].preferences;prefs.compute_device_type='OPTIX';prefs.get_devices()
for d in prefs.devices:d.use=d.type=='OPTIX'
s.cycles.device='GPU';s.cycles.samples=16;s.render.use_persistent_data=True;assert any(d.use and d.type=='OPTIX' for d in prefs.devices);assert not (OUT/'clean_scene.blend').exists();bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'clean_scene.blend'))
(OUT/'scene_audit.json').write_text(json.dumps({'source_scene':c['source_scene'],'scale_to_m':.001,'dimensions_m':np.ptp(vertices,axis=0).tolist(),'distance_range_m':[dmin,dmax],'K':K,'unit':'m','material':'v3 unchanged','world_rgb':[0,0,0],'mesh_count':len(meshes),'samples':16,'backend':'OPTIX'},indent=2))
baseR=np.array((C@cam.matrix_world.inverted()@target.matrix_world).to_3x3());base_t=np.array((C@cam.matrix_world.inverted()@target.matrix_world).translation);(OUT/'reference_zero_pose.json').write_text(json.dumps({'R':baseR.tolist(),'t':base_t.tolist(),'K':K}))
axis=np.array([.5,-.3,1.]);axis/=np.linalg.norm(axis);v=np.cross(axis,[0,0,1]);v/=np.linalg.norm(v);w=np.cross(axis,v);streams=np.random.SeedSequence(c['seed']).spawn(4);seen=set();imagehash=set();total=0;start=time.time();audit={}
def setpose(R,t,direction,energy):
 T=Matrix.Identity(4)
 for a in range(3):
  for b in range(3):T[a][b]=float(R[a,b])
  T[a][3]=float(t[a])
 target.matrix_world=cam.matrix_world@C@T;sun.location=Vector(direction.tolist())*10;sun.rotation_euler=(-sun.location).to_track_quat('-Z','Y').to_euler();sun.data.energy=float(energy);bpy.context.view_layer.update()
for split,child in zip(['train','val','test'],streams):
 rng=np.random.default_rng(child);folder=OUT/'data'/split;rows=[];n=c['counts'][split]
 for i in range(n):
  u1,u2,u3=rng.random(3);q=[math.sqrt(1-u1)*math.sin(2*math.pi*u2),math.sqrt(1-u1)*math.cos(2*math.pi*u2),math.sqrt(u1)*math.sin(2*math.pi*u3),math.sqrt(u1)*math.cos(2*math.pi*u3)];R=np.array(Quaternion((q[3],*q[:3])).to_matrix())
  for attempt in range(100):
   z=rng.uniform(dmin,dmax);cx,cy=rng.uniform(248,264,2);t=np.array([(cx-256)*z/625,(cy-256)*z/625,z]);xyz=vertices@R.T+t;uv=xyz[:,:2]/xyz[:,2:]*625+256
   if uv.min()>=24 and uv.max()<=488:break
  else:raise RuntimeError('Cannot fit translation; rotations must not be rejected')
  cost=rng.uniform(math.cos(math.radians(20)),1);phi=rng.uniform(0,2*math.pi);direction=axis*cost+math.sqrt(1-cost**2)*(v*math.cos(phi)+w*math.sin(phi));energy=rng.uniform(2.4,3.6);setpose(R,t,direction,energy)
  posehash=hashlib.sha256(np.r_[R.ravel(),t].round(8).tobytes()).hexdigest();assert posehash not in seen;seen.add(posehash);seed={'train':710000,'val':810000,'test':910000}[split]+i;name=f'{split}_{i:05d}';path=folder/(name+'.png');assert not path.exists();s.cycles.seed=seed;s.render.filepath=str(path);rt=time.time();bpy.ops.render.render(write_still=True);render_s=time.time()-rt;ih=hashlib.sha256(path.read_bytes()).hexdigest();assert ih not in imagehash;imagehash.add(ih)
  kp=points@R.T+t;kp=kp[:,:2]/kp[:,2:]*625+256
  row={'name':name,'relative_path':str(path.relative_to(OUT)),'split':split,'pose_id':name,'R':R.tolist(),'t':t.tolist(),'K':K,'keypoints':kp.tolist(),'bbox':[float(uv[:,0].min()),float(uv[:,1].min()),float(uv[:,0].max()),float(uv[:,1].max())],'quaternion_xyzw':q,'light':{'toward_sun_world':direction.tolist(),'energy':float(energy)},'render_seed':seed,'render_seconds':render_s,'pose_hash':posehash,'image_sha256':ih,'unit':'m'};rows.append(row);total+=1
  with (folder/'labels.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  if total%50==0 or i+1==n:(OUT/'render_progress.json').write_text(json.dumps({'split':split,'split_completed':i+1,'total_completed':total,'total':sum(c['counts'].values()),'elapsed_seconds':time.time()-start,'seconds_per_frame':(time.time()-start)/total},indent=2));print('RENDER_PROGRESS',total,flush=True)
 (folder/'labels.json').write_text(json.dumps(rows));audit[split]={'count':len(rows),'spawn_key':list(child.spawn_key)}
pitch=[]
for deg in []:
 a=math.radians(deg);Ry=np.array([[math.cos(a),0,math.sin(a)],[0,1,0],[-math.sin(a),0,math.cos(a)]]);R=baseR@Ry;t=base_t;setpose(R,t,axis,3);xyz=vertices@R.T+t;uv=xyz[:,:2]/xyz[:,2:]*625+256;name=f'pitch_{deg:02d}_off';s.render.filepath=str(OUT/'data/pitch'/(name+'.png'));s.cycles.seed=123;bpy.ops.render.render(write_still=True);pitch.append({'name':name,'pitch_deg':deg,'R':R.tolist(),'t':t.tolist(),'K':K,'relative_path':f'data/pitch/{name}.png','bbox':[float(uv[:,0].min()),float(uv[:,1].min()),float(uv[:,0].max()),float(uv[:,1].max())]})
(OUT/'data/pitch/labels.json').write_text(json.dumps(pitch));result={'counts':c['counts'],'split_streams':audit,'unique_poses':len(seen),'unique_images':len(imagehash),'pose_overlap':False,'image_overlap':False,'smoke_excluded':True,'scale_to_m':.001,'unit':'m','minimum_margin_px':24,'elapsed_seconds':time.time()-start};(OUT/'dataset_audit.json').write_text(json.dumps(result,indent=2));(OUT/'DATASET_COMPLETE.json').write_text(json.dumps(result,indent=2));print('DATASET_COMPLETE',flush=True)
