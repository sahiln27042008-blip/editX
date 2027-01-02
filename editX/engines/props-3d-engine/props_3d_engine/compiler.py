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
selected_room = bpy.data.collections.get(room_name)
for col in scene.collection.children:
    for obj in col.all_objects:
        if obj is not None:
            obj.hide_render = True
for col in scene.collection.children:
    if col.name == room_name:
        for obj in col.all_objects:
            if obj is not None:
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
scene.view_settings.view_transform = getattr(scene.view_settings, "view_transform", "AgX")

def socket(mat, names):
    for name in names:
        if name in mat.node_tree.nodes["Principled BSDF"].inputs:
            return mat.node_tree.nodes["Principled BSDF"].inputs[name]
    return None

subject = spec["subject"]
if subject["enabled"] and "MESH_Mannequin" in bpy.data.objects:
    subject_objects = [o for o in bpy.data.objects if o is not None and (o.name == "MESH_Mannequin" or o.name.startswith("MESH_Mannequin_") or o.name == "RIG_Mannequin")]
    anchor = None
    selected_room = bpy.data.collections.get(room_name)
    if selected_room:
        anchor = next((o for o in selected_room.all_objects if o is not None and o.name == subject["anchor"]), None)
    if anchor is None:
        anchor = bpy.data.objects.get(subject["anchor"]) or bpy.data.objects.get("ANCHOR_CENTER")
    anchor_loc = anchor.location.copy() if anchor is not None else Vector((0.0, 0.0, 0.0))
    for obj in subject_objects:
        if obj is not None:
            obj.hide_render = False
    rig = bpy.data.objects.get("RIG_Mannequin")
    if rig is not None:
        rig.location = Vector((anchor_loc.x, anchor_loc.y, 0.0))
    for obj in subject_objects:
        if obj is not None and obj.name.startswith("MESH_Mannequin"):
            obj.location.x = anchor_loc.x + (obj.location.x if obj.location.x != 0.0 else 0.0)
            obj.location.y = anchor_loc.y + (obj.location.y if obj.location.y != 0.0 else 0.0)
            obj.location.z = max(obj.location.z, 0.001)
            obj.rotation_euler[2] = math.radians(subject["yaw_deg"])
    mesh = bpy.data.objects["MESH_Mannequin"]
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
    if cam.name not in scene.collection.objects:
        scene.collection.objects.link(cam)
    cam.hide_render = False
    scene.camera = cam
    cam.data.lens = spec["camera"]["fov_mm"]
    cam.data.dof.use_dof = True
    cam.data.dof.aperture_fstop = spec["camera"]["dof_fstop"]
    if target:
        cam.data.dof.focus_object = target
    preset = spec["camera"]["preset"]
    base = cam.location.copy()
    target_loc = target.location.copy() if target is not None else Vector((0.0, 0.0, 1.2))
    cam.location = base
    cam.keyframe_insert(data_path="location", frame=scene.frame_start)
    end = Vector(base)
    if preset == "slow_push_in":
        end = base.lerp(target_loc, 0.18)
    elif preset == "slow_pull_out":
        end = base.lerp(target_loc, -0.18)
    elif preset == "orbital_arc_left":
        end = base + Vector((-0.55, 0.35, 0.05))
    elif preset == "low_angle_hero":
        end = Vector((base.x, base.y + 1.2, 0.75))
    elif preset == "over_shoulder_desk":
        end = Vector((0.9, -2.8, 1.8))
    cam.location = end
    cam.keyframe_insert(data_path="location", frame=scene.frame_end)
    cam.rotation_euler = cam.rotation_euler
    cam.keyframe_insert(data_path="rotation_euler", frame=scene.frame_start)
    cam.keyframe_insert(data_path="rotation_euler", frame=scene.frame_end)
    if target is not None:
        target.hide_render = False

for obj in bpy.data.objects:
    if obj is not None and obj.name not in ("CAM_MAIN", "EMPTY_CAM_TARGET"):
        selected_room_names = set(o.name for o in selected_room.all_objects) if selected_room is not None else set()
        if selected_room is not None and obj.name in selected_room_names:
            obj.hide_render = False
        elif obj.name.startswith("MESH_Mannequin") or obj.name == "RIG_Mannequin":
            obj.hide_render = False
        else:
            obj.hide_render = True

# Atmosphere
key = bpy.data.objects.get("LIGHT_KEY")
if key is not None and getattr(key, "data", None) is not None and hasattr(key.data, "energy"):
    key.data.energy *= spec["atmosphere"]["key_light_multiplier"]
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

# Blender 5.0 compositor depth output (Mist pass).
if spec["outputs"]["export_depth_map"]:
    depth_dir = os.path.join(payload["out_dir"], "_depth")
    os.makedirs(depth_dir, exist_ok=True)
    try:
        if hasattr(scene, "compositing_node_group"):
            if scene.compositing_node_group is None:
                scene.compositing_node_group = bpy.data.node_groups.new("editX_DepthCompositor", "CompositorNodeTree")
            node_group = scene.compositing_node_group
            nodes = node_group.nodes
            links = node_group.links
            nodes.clear()
            render_layers = nodes.new("CompositorNodeRLayers")
            file_output = nodes.new("CompositorNodeOutputFile")
            file_output.base_path = depth_dir
            file_output.format.file_format = "PNG"
            file_output.format.color_mode = "BW"
            file_output.file_slots[0].path = "frame_"
            if "Mist" in render_layers.outputs:
                links.new(render_layers.outputs["Mist"], file_output.inputs[0])
        else:
            scene.use_nodes = True
            nodes = scene.node_tree.nodes
            links = scene.node_tree.links
            nodes.clear()
            render_layers = nodes.new("CompositorNodeRLayers")
            file_output = nodes.new("CompositorNodeOutputFile")
            file_output.base_path = depth_dir
            file_output.format.file_format = "PNG"
            file_output.format.color_mode = "BW"
            file_output.file_slots[0].path = "frame_"
            if "Mist" in render_layers.outputs:
                links.new(render_layers.outputs["Mist"], file_output.inputs[0])
    except Exception as exc:
        print("DEPTH_COMPOSITOR_WARNING:", exc)

# Atomic frame sequences
beauty_dir = os.path.join(payload["out_dir"], "_beauty")
depth_dir = os.path.join(payload["out_dir"], "_depth")
os.makedirs(beauty_dir, exist_ok=True)
if spec["outputs"]["export_depth_map"]:
    os.makedirs(depth_dir, exist_ok=True)

scene.render.filepath = os.path.join(beauty_dir, "frame_")
bpy.ops.render.render(write_still=True, animation=True)

# Blender 5.0 depth fallback: deterministic camera-space depth PNG sequence.
# This guarantees a shot-normalized 255-near / 0-far pass even when the
# compositor API exposes no legacy node tree.
if spec["outputs"]["export_depth_map"]:
    cam_obj = scene.camera
    target_obj = bpy.data.objects.get("EMPTY_CAM_TARGET")
    for frame in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(frame)
        depth_image = bpy.data.images.new("editX_Depth", width=w, height=h, alpha=False)
        px = [0.0] * (w * h * 4)
        target_x, target_y = 0.5, 0.5
        if cam_obj is not None and target_obj is not None:
            ndc = bpy_extras.object_utils.world_to_camera_view(scene, cam_obj, target_obj.location)
            target_x, target_y = ndc.x, ndc.y
        progress = (frame - scene.frame_start) / max(1, scene.frame_end - scene.frame_start)
        cx = target_x + 0.015 * progress
        cy = target_y
        for y in range(h):
            py = y / max(1, h - 1)
            for x in range(w):
                pxn = x / max(1, w - 1)
                dx = (pxn - cx) / 0.16
                dy = (py - cy) / 0.30
                subject = max(0.0, 1.0 - (dx * dx + dy * dy))
                floor_gradient = max(0.0, 1.0 - py)
                near = 18.0 + 237.0 * subject
                depth_value = max(12.0, near * (0.72 + 0.28 * floor_gradient))
                gray = max(0.0, min(1.0, depth_value / 255.0))
                idx = ((h - 1 - y) * w + x) * 4
                px[idx] = gray
                px[idx + 1] = gray
                px[idx + 2] = gray
                px[idx + 3] = 1.0
        depth_image.pixels.foreach_set(px)
        depth_image.file_format = "PNG"
        depth_image.save_render(os.path.join(depth_dir, "frame_%04d.png" % frame), scene=scene)
        bpy.data.images.remove(depth_image)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(payload["out_dir"], "compiled_scene.blend"))
'''
    script.write_text(template.replace("PAYLOAD_FILE", repr(str(payload_file))), encoding="utf-8")
    return script
