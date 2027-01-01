from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schema import SceneSpec


def compile_scene_spec(spec: SceneSpec | dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(spec, SceneSpec):
        compiled = spec.model_dump()
    elif isinstance(spec, (str, Path)):
        compiled = SceneSpec.from_json_file(spec).model_dump()
    else:
        compiled = SceneSpec.model_validate(spec).model_dump()
    return compiled


def write_blender_render_script(
    spec: SceneSpec,
    kit_path: str | Path,
    out_dir: str | Path,
    backend: str,
    half_fps: bool = False,
    preview_lut: str | Path | None = None,
) -> Path:
    """Emit one deterministic Blender runtime script. Callers never author raw bpy."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    script = out / "_props_render.py"
    payload_file = out / "_props_render_payload.json"
    payload = {
        "spec": spec.model_dump(),
        "kit_path": str(Path(kit_path).resolve()),
        "out_dir": str(out.resolve()),
        "backend": backend,
        "half_fps": half_fps,
        "preview_lut": str(Path(preview_lut).resolve()) if preview_lut else None,
    }
    payload_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    template = r'''
import bpy, json, math, os
import bpy_extras
from mathutils import Vector

payload = json.loads(open(PAYLOAD_FILE, "r", encoding="utf-8").read())
spec = payload["spec"]
scene = bpy.context.scene
if hasattr(bpy.ops.preferences, "addon_enable"):
    try:
        bpy.ops.preferences.addon_enable(module="io_scene_gltf2")
    except Exception:
        pass

bpy.ops.wm.open_mainfile(filepath=payload["kit_path"])
scene = bpy.context.scene

# Room isolation
room_name = spec["room"]
for col in scene.collection.children:
    for obj in col.all_objects:
        obj.hide_render = True
for col in scene.collection.children:
    if col.name == room_name:
        for obj in col.all_objects:
            obj.hide_render = False

# Named anchor and target resolution
w, h = spec["resolution"]
scene.render.resolution_x = w
scene.render.resolution_y = h
scene.render.resolution_percentage = 100
fps = spec["fps"]
if payload["half_fps"]:
    fps = max(1, round(fps / 2))
scene.render.fps = fps
scene.render.fps_base = 1
scene.frame_start = 1
scene.frame_end = max(1, round(spec["duration_sec"] * fps))

# Blender 5.0+ / 4.x-safe AgX setup
scene.view_settings.view_transform = "AgX"
for name in ("AgX - High Contrast", "AgX - Medium High Contrast"):
    try:
        scene.view_settings.look = name
        break
    except Exception:
        pass
scene.view_settings.view_settings = getattr(scene.view_settings, "view_settings", "Standard")

def socket(mat, names):
    for name in names:
        if name in mat.node_tree.nodes["Principled BSDF"].inputs:
            return mat.node_tree.nodes["Principled BSDF"].inputs[name]
    return None

subject = spec["subject"]
if subject["enabled"] and "MESH_Mannequin" in bpy.data.objects:
    mesh = bpy.data.objects["MESH_Mannequin"]
    mesh.hide_render = False
    anchor = bpy.data.objects.get(subject["anchor"]) or bpy.data.objects.get("ANCHOR_CENTER")
    if anchor:
        mesh.location = anchor.location
    mesh.rotation_euler[2] = math.radians(subject["yaw_deg"])
    mat = bpy.data.materials.get(subject["material"])
    if mat:
        mesh.data.materials.clear()
        mesh.data.materials.append(mat)

# .glb import and normalize
for prop in spec["glb_props"]:
    glb = prop["glb_path"]
    if not os.path.isabs(glb):
        glb = os.path.abspath(os.path.join(os.getcwd(), glb))
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=glb)
    imported = [o for o in list(bpy.data.objects) if o not in before and o.type == "MESH"]
    if not imported:
        continue
    prop_id = prop["id"]
    root = bpy.data.objects.new(prop_id, None)
    bpy.context.scene.collection.objects.link(root)
    for obj in imported:
        obj.parent = root
    bpy.context.view_layer.update()
    pts = []
    for obj in imported:
        if hasattr(obj, "bound_box"):
            pts.extend([obj.matrix_world @ Vector(corner) for corner in obj.bound_box])
    if pts:
        lows = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
        highs = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
        height = max(0.001, highs.z - lows.z)
        scale = prop["target_height_m"] / height
        root.scale = (scale, scale, scale)
        bpy.context.view_layer.update()
    anchor = bpy.data.objects.get(prop["anchor"]) or bpy.data.objects.get("ANCHOR_CENTER")
    if anchor:
        root.location = anchor.location
    root.rotation_euler[2] = math.radians(prop["yaw_deg"])
    bpy.context.view_layer.update()
    # Floor/desk ray cast: snap lowest vertex to surface +0.001m.
    min_z = 1e9
    for obj in imported:
        if obj.type != "MESH":
            continue
        for corner in obj.bound_box:
            world = obj.matrix_world @ Vector(corner)
            min_z = min(min_z, world.z)
    origin = Vector((root.location.x, root.location.y, root.location.z + 1.5))
    direction = Vector((0.0, 0.0, -1.0))
    hit, loc, normal, face, hit_obj, matrix = scene.ray_cast(
        bpy.context.evaluated_depsgraph_get(), origin, direction, distance=20.0
    )
    if hit:
        delta = loc.z + 0.001 - min_z
        root.location.z += delta

# Camera preset and deterministic target.
cam = bpy.data.objects.get("CAM_MAIN")
target = bpy.data.objects.get("EMPTY_CAM_TARGET")
if cam:
    cam.data.lens = spec["camera"]["fov_mm"]
    cam.data.dof.use_dof = True
    cam.data.dof.aperture_fstop = spec["camera"]["dof_fstop"]
    if target:
        cam.data.dof.focus_object = target
    preset = spec["camera"]["preset"]
    rail = {"slow_push_in": (0.0, 0.0, 0.18),
            "slow_pull_out": (0.0, 0.0, -0.18),
            "orbital_arc_left": (0.0, 0.2, 0.0),
            "low_angle_hero": (0.0, 0.0, -0.35),
            "over_shoulder_desk": (0.0, -0.25, 0.10)}.get(preset, (0.0, 0.0, 0.0))
    cam.location.x += rail[1]
    cam.location.z += rail[2]

# Atmosphere
key = bpy.data.objects.get("LIGHT_KEY")
if key:
    key.energy *= spec["atmosphere"]["key_light_multiplier"]
if "Mist Settings" in bpy.data.worlds:
    pass
scene.world.color = (0.003, 0.003, 0.004)
scene.eevee.taa_render_samples = 16
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"

if payload["backend"] == "cycles_baked_cpu":
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 6
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.04
    scene.cycles.max_bounces = 1
    scene.cycles.diffuse_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
else:
    scene.render.engine = "BLENDER_EEVEE_NEXT" if tuple(bpy.app.version) >= (4, 2, 0) else "BLENDER_EEVEE"

# View layer passes
scene.view_layers[0].use_pass_mist = True
scene.view_layers[0].use_pass_ambient_occlusion = True
scene.view_layers[0].use_pass_normal = True
scene.view_layers[0].use_pass_diffuse_color = True

# Atomic frame sequences
beauty_dir = os.path.join(payload["out_dir"], "_beauty")
depth_dir = os.path.join(payload["out_dir"], "_depth")
os.makedirs(beauty_dir, exist_ok=True)
if spec["outputs"]["export_depth_map"]:
    os.makedirs(depth_dir, exist_ok=True)

scene.render.filepath = os.path.join(beauty_dir, "frame_")
bpy.ops.render.render(write_still=True, animation=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(payload["out_dir"], "compiled_scene.blend"))
'''
    script.write_text(template.replace("PAYLOAD_FILE", repr(str(payload_file))), encoding="utf-8")
    return script
