# Builds a small demo .blend procedurally (instancing, materials, lights, camera).
#   blender -b --factory-startup --python examples/make_demo_scene.py -- demo.blend
import bpy
import math
import random
import sys

out = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "demo.blend"
random.seed(7)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def mat(name, color, rough=0.5, metal=0.0, emission=None, strength=0.0, transmission=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Transmission Weight"].default_value = transmission
    if emission:
        b.inputs["Emission Color"].default_value = (*emission, 1)
        b.inputs["Emission Strength"].default_value = strength
    return m


ground = mat("Ground", (0.35, 0.33, 0.3), 0.8)
ramp_mat = bpy.data.materials.new("Ramp")
ramp_mat.use_nodes = True
nt = ramp_mat.node_tree
ramp = nt.nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].color = (0.8, 0.25, 0.05, 1)
ramp.color_ramp.elements[1].color = (0.95, 0.75, 0.2, 1)
nt.links.new(ramp.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
mats = [
    mat("Red plastic", (0.7, 0.05, 0.04), 0.35),
    mat("Gold", (1.0, 0.76, 0.33), 0.25, 1.0),
    mat("Chrome", (0.9, 0.9, 0.9), 0.05, 1.0),
    mat("Blue", (0.05, 0.2, 0.7), 0.5),
    ramp_mat,
    mat("Glass", (0.95, 0.98, 1.0), 0.0, transmission=1.0),
]
neon = mat("Neon", (0, 0, 0), 0.5, emission=(0.2, 0.9, 1.0), strength=8.0)

bpy.ops.mesh.primitive_plane_add(size=80)
bpy.context.object.data.materials.append(ground)

# A collection of "buildings" instanced many times (instancing is preserved by the converter).
coll = bpy.data.collections.new("Block")
bpy.ops.mesh.primitive_cube_add(size=1)
cube = bpy.context.object
cube.scale = (1.5, 1.5, 4)
cube.location = (0, 0, 2)
bpy.ops.object.transform_apply(scale=True, location=True)
cube.data.materials.append(mats[3])
bpy.context.scene.collection.objects.unlink(cube)
coll.objects.link(cube)
for i in range(-6, 7):
    for j in range(-6, 7):
        if abs(i) < 3 and abs(j) < 3:
            continue
        inst = bpy.data.objects.new(f"Block {i},{j}", None)
        inst.instance_type = "COLLECTION"
        inst.instance_collection = coll
        inst.location = (i * 5.5, j * 5.5, 0)
        s = random.uniform(0.6, 2.2)
        inst.scale = (1, 1, s)
        scene.collection.objects.link(inst)

# Hero objects
for k, (x, y) in enumerate([(-4, -2), (0, -3), (4, -2), (-2, 2), (2.5, 2.5), (6, 1)]):
    bpy.ops.mesh.primitive_monkey_add(location=(x, y, 1.1))
    o = bpy.context.object
    o.rotation_euler = (0, 0, math.radians(-90 + random.uniform(-30, 30)))
    sub = o.modifiers.new("sub", "SUBSURF")
    sub.levels = 2
    sub.render_levels = 2
    bpy.ops.object.shade_smooth()
    o.data.materials.append(mats[k % len(mats)])
bpy.ops.mesh.primitive_torus_add(location=(0, 6, 1.5), rotation=(math.radians(90), 0, 0), major_radius=1.4, minor_radius=0.12)
bpy.context.object.data.materials.append(neon)

# Lights and camera
bpy.ops.object.light_add(type="SUN", rotation=(math.radians(50), math.radians(10), math.radians(35)))
bpy.context.object.data.energy = 3.5
bpy.context.object.data.angle = math.radians(2)
bpy.ops.object.light_add(type="AREA", location=(-6, 4, 5))
bpy.context.object.data.energy = 600
bpy.context.object.data.size = 2.5
bpy.context.object.data.color = (1.0, 0.7, 0.45)
bpy.ops.object.camera_add(location=(11, -14, 6.5))
cam = bpy.context.object
cam.rotation_euler = (math.radians(73), 0, math.radians(38))
cam.data.lens = 32
scene.camera = cam

world = bpy.data.worlds.new("World")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.42, 0.55, 0.8, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8
scene.world = world
scene.render.resolution_x = 1280
scene.render.resolution_y = 720
scene.render.engine = "CYCLES"
scene.cycles.samples = 128
bpy.ops.wm.save_as_mainfile(filepath=out)
print("saved", out)
