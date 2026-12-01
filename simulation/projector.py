import bpy,math
from .build_scene import aim
def create(c):
 p=c['projector'];bpy.ops.object.light_add(type='SPOT',location=p['location']);o=bpy.context.object;o.name='OpticalProjector';aim(o,p['look_at']);o.data.energy=p['power'];o.data.shadow_soft_size=0;o.data.spot_size=math.radians(p['fov_deg'])*1.5;o.data.spot_blend=0;o.data.use_nodes=True
 n=o.data.node_tree.nodes;n.clear();links=o.data.node_tree.links
 out=n.new('ShaderNodeOutputLight');em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1;links.new(em.outputs[0],out.inputs[0])
 tc=n.new('ShaderNodeTexCoord');sep=n.new('ShaderNodeSeparateXYZ');links.new(tc.outputs['Normal'],sep.inputs[0]);comb=n.new('ShaderNodeCombineXYZ')
 # Local ray slope -> perspective slide coordinates. This shader belongs only to the light.
 for axis in ['X','Y']:
  div=n.new('ShaderNodeMath');div.operation='DIVIDE';links.new(sep.outputs[axis],div.inputs[0]);links.new(sep.outputs['Z'],div.inputs[1])
  scale=n.new('ShaderNodeMath');scale.operation='MULTIPLY_ADD';scale.inputs[1].default_value=1/(2*math.tan(math.radians(p['fov_deg'])/2));scale.inputs[2].default_value=.5;links.new(div.outputs[0],scale.inputs[0]);links.new(scale.outputs[0],comb.inputs[axis])
 tex=n.new('ShaderNodeTexImage');tex.extension='CLIP';tex.interpolation='Closest';links.new(comb.outputs[0],tex.inputs['Vector']);links.new(tex.outputs['Color'],em.inputs['Color'])
 return o,tex
