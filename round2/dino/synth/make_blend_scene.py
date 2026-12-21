"""Blender scene with three things only: the webcam (Blender's default camera), one printed card at real size,
and a light. Run:  blender -b --python make_blend_scene.py -- 03
Saves scene/card_scene.blend next to this file. Units are metres; the card is 9.6 x 8.0 cm (the cut paper).

Camera numbers come from the real captures: the card shows ~45 px per cm at 640 x 480, so the webcam sees ~14 cm
across at the card; with a 48 degree horizontal view that puts it ~16 cm above the card.
"""
import math, os, sys
import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
CARD = (sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "03")
CARD_W, CARD_H = 0.096, 0.080        # cut paper, metres
CAM_H = 0.16                         # webcam height above the card
CAM_TILT = 10                        # degrees off straight-down
HFOV = 48                            # webcam horizontal view at 640 x 480

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.unit_settings.length_unit = "CENTIMETERS"
scene.render.resolution_x, scene.render.resolution_y = 640, 480

# 1) the card: a plane at real size with the printed picture on it
bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, 0))
card = bpy.context.object
card.name = f"Card_{CARD}"
card.scale = (CARD_W, CARD_H, 1)
bpy.ops.object.transform_apply(scale=True)
mat = bpy.data.materials.new(f"Card_{CARD}")
mat.use_nodes = True
nt = mat.node_tree
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = bpy.data.images.load(os.path.join(HERE, "cards", f"{CARD}.png"))
bsdf = nt.nodes.get("Principled BSDF")
nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
bsdf.inputs["Roughness"].default_value = 0.6
card.data.materials.append(mat)

# 2) the webcam: Blender's default camera, looking down at the card
cam_data = bpy.data.cameras.new("Webcam")
cam_data.sensor_fit = "HORIZONTAL"
cam_data.angle = math.radians(HFOV)
cam_data.clip_start = 0.01
cam = bpy.data.objects.new("Webcam", cam_data)
scene.collection.objects.link(cam)
t = math.radians(CAM_TILT)
cam.location = (0, -CAM_H * math.sin(t), CAM_H * math.cos(t))
cam.rotation_euler = (t, 0, 0)
scene.camera = cam

# 3) the light: a coloured spot lamp from the side, aimed at the card
light_data = bpy.data.lights.new("Lamp", type="SPOT")
light_data.color = (0.1, 1.0, 0.15)
light_data.energy = 5.0                     # watts
light_data.spot_size = math.radians(45)
light_data.spot_blend = 0.3
light_data.shadow_soft_size = 0.01
lamp = bpy.data.objects.new("Lamp", light_data)
scene.collection.objects.link(lamp)
lamp.location = (0.18, -0.10, 0.22)
aim = lamp.constraints.new("TRACK_TO")
aim.target = card
aim.track_axis = "TRACK_NEGATIVE_Z"
aim.up_axis = "UP_Y"

# grey world like Blender's default
world = bpy.data.worlds.new("World")
world.color = (0.05, 0.05, 0.05)
scene.world = world
scene.render.engine = "BLENDER_EEVEE" if "BLENDER_EEVEE" in [e.identifier for e in
                                                               bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items] else scene.render.engine

out = os.path.join(HERE, "scene")
os.makedirs(out, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "card_scene.blend"))
print("saved", os.path.join(out, "card_scene.blend"))
