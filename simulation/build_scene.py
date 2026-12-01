import bpy,math
from mathutils import Vector
def aim(o,pt):o.rotation_euler=(Vector(pt)-o.location).to_track_quat('-Z','Y').to_euler()
def build(root,c):
 bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
 s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.samples=c['render']['samples'];s.cycles.seed=c['render']['seed']
 s.render.threads_mode='FIXED';s.render.threads=c['render']['threads']
 p=bpy.context.preferences.addons['cycles'].preferences
 devices=[]
 for backend in ['OPTIX','CUDA']:
  try:
   p.compute_device_type=backend;p.get_devices();devices=[d for d in p.devices if d.type==backend]
   if devices:
    for d in p.devices:d.use=d.type==backend
    s.cycles.device='GPU';break
  except Exception:pass
 if not devices:raise RuntimeError('No Cycles CUDA/OptiX device')
 print('RENDER_BACKEND',p.compute_device_type,[(d.name,d.type,d.use) for d in p.devices])
 s.view_settings.view_transform='Standard';s.view_settings.look='None';s.view_settings.exposure=0;s.view_settings.gamma=1
 s.world.use_nodes=True;s.world.node_tree.nodes['Background'].inputs['Color'].default_value=(*c['environment']['background'],1);s.world.node_tree.nodes['Background'].inputs['Strength'].default_value=c['environment']['strength']
 # Six mesh faces comprise one rigid target, with fixed, unique printed fiducials.
 bpy.ops.object.empty_add();target=bpy.context.object;target.name='Target';target.location=c['target']['location'];target.rotation_euler=[math.radians(a) for a in c['target']['rotation_deg']]
 frames=[([1,0,0],[0,1,0],[0,0,1]),([-1,0,0],[0,-1,0],[0,0,1]),([0,1,0],[-1,0,0],[0,0,1]),([0,-1,0],[1,0,0],[0,0,1]),([0,0,1],[1,0,0],[0,1,0]),([0,0,-1],[1,0,0],[0,-1,0])]
 markers={};normals={};h=c['target']['size']/2;f=c['target']['marker_fraction']
 for i,(nn,uu,vv) in enumerate(frames):
  n,u,v=Vector(nn),Vector(uu),Vector(vv)
  verts=[n*h+u*x*h+v*y*h for x,y in [(-1,-1),(1,-1),(1,1),(-1,1)]]
  mesh=bpy.data.meshes.new(f'face{i}');mesh.from_pydata(verts,[],[(0,1,2,3)]);mesh.uv_layers.new()
  for loop,uv in zip(mesh.uv_layers.active.data,[(0,0),(1,0),(1,1),(0,1)]):loop.uv=uv
  obj=bpy.data.objects.new(f'Face{i}',mesh);s.collection.objects.link(obj);obj.parent=target
  mat=bpy.data.materials.new(f'PrintedDiffuse{i}');mat.use_nodes=True;nodes=mat.node_tree.nodes;nodes.clear();out=nodes.new('ShaderNodeOutputMaterial');dif=nodes.new('ShaderNodeBsdfDiffuse');tex=nodes.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(root/f'assets/models/face_{i}.png'));tex.interpolation='Closest'
  mul=nodes.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=1;mul.inputs[2].default_value=(c['target']['albedo'],)*3+(1,)
  mat.node_tree.links.new(tex.outputs['Color'],mul.inputs[1]);mat.node_tree.links.new(mul.outputs[0],dif.inputs['Color']);mat.node_tree.links.new(dif.outputs[0],out.inputs[0]);obj.data.materials.append(mat)
  markers[str(i)]=[list(n*h+u*x*h*f+v*y*h*f) for x,y in [(-1,1),(1,1),(1,-1),(-1,-1)]];normals[str(i)]=list(n)
 bpy.ops.object.camera_add(location=c['camera']['location']);cam=bpy.context.object;cam.name='ObservationCamera';aim(cam,c['camera']['look_at']);s.camera=cam
 w,hres=c['camera']['resolution'];s.render.resolution_x=w;s.render.resolution_y=hres;s.render.resolution_percentage=100
 cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=c['camera']['fx']*36/w
 s.render.pixel_aspect_x=1;s.render.pixel_aspect_y=c['camera']['fx']/c['camera']['fy']
 cam.data.shift_x=(w/2-c['camera']['cx'])/w;cam.data.shift_y=(c['camera']['cy']-hres/2)/w*s.render.pixel_aspect_y
 # Broad fill source gives printed markers a measurable baseline contrast.
 bpy.ops.object.light_add(type='AREA',location=c['environment']['fill']['location']);fill=bpy.context.object;fill.data.energy=c['environment']['fill']['power'];fill.data.shape='DISK';fill.data.size=c['environment']['fill']['size'];aim(fill,c['environment']['fill']['look_at'])
 bpy.context.view_layer.update()
 return s,target,cam,markers,normals
