"""
Blender headless master-kit generator.
Run: blender --background --python tools/build_fern_master_kit.py -- --out assets/fern_master_kit.blend
"""
import bpy
import math
import os
import sys

from mathutils import Vector


ROOMS = (
    "ROOM_void_spotlight",
    "ROOM_interrogation_desk",
    "ROOM_server_corridor",
    "ROOM_evidence_board",
)
ACTIONS = (
    "idle_breathing", "desk_typing", "standing_look_up", "slow_walk_forward",
    "interrogation_seated", "pointing_board", "head_turn_camera",
    "arms_crossed", "reading_document", "pacing_slow",
)
SHADERS = (
    "MAT_Fern_Silhouette_RedRim",
    "MAT_Fern_Clay_Spotlight",
    "MAT_Fern_Wire_Data",
)


def clean_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.cameras, bpy.data.lights,
                       bpy.data.materials, bpy.data.collections):
        for block in list(datablocks):
            if block.users == 0:
                datablocks.remove(block)


def add_cube(name, location, scale, material=None):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.object
    obj.name = name
    obj.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if material:
        obj.data.materials.append(material)
    for poly in obj.data.polygons:
        poly.use_smooth = False
    return obj


def principled_material(name, base, roughness, emission=None, alpha=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*base, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*(emission or base), 1.0)
    if "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = 0.25 if emission else 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.22
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        mat.blend_method = "BLEND"
        mat.use_screen_refraction = True
    return mat


def make_materials():
    red = principled_material("MAT_Fern_Silhouette_RedRim", (0.025, 0.028, 0.032), 0.55,
                              emission=(0.9, 0.025, 0.035))
    clay = principled_material("MAT_Fern_Clay_Spotlight", (0.165, 0.177, 0.196), 0.65,
                               emission=(0.10, 0.28, 0.38))
    wire = principled_material("MAT_Fern_Wire_Data", (0.025, 0.045, 0.06), 0.28,
                               emission=(0.05, 0.55, 0.75), alpha=0.38)
    return {name: mat for name, mat in zip(SHADERS, (red, clay, wire))}


def make_rigged_mannequin(materials):
    bpy.ops.object.armature_add(enter_editmode=True, location=(0, 0, 0.05))
    arm = bpy.context.object
    arm.name = "RIG_Mannequin"
    arm.data.name = "RIG_Mannequin"
    eb = arm.data.edit_bones
    names = ["pelvis", "spine", "neck", "head", "upper_arm.L", "forearm.L", "hand.L",
             "upper_arm.R", "forearm.R", "hand.R", "thigh.L", "shin.L", "foot.L",
             "thigh.R", "shin.R", "foot.R"]
    for name in names:
        eb.new(name)
    def bone(name, head, tail, parent=None):
        b = eb[name]
        b.head = Vector(head); b.tail = Vector(tail)
        if parent:
            b.parent = eb[parent]; b.use_connect = True
    bone("pelvis", (0,0,1.05), (0,0,1.25), None)
    bone("spine", (0,0,1.25), (0,0,1.65), "pelvis")
    bone("neck", (0,0,1.65), (0,0,1.78), "spine")
    bone("head", (0,0,1.78), (0,0,1.98), "neck")
    bone("upper_arm.L", (-0.22,0,1.60), (-0.48,0,1.42), "spine")
    bone("forearm.L", (-0.48,0,1.42), (-0.64,0,1.18), "upper_arm.L")
    bone("hand.L", (-0.64,0,1.18), (-0.69,0,1.08), "forearm.L")
    bone("upper_arm.R", (0.22,0,1.60), (0.48,0,1.42), "spine")
    bone("forearm.R", (0.48,0,1.42), (0.64,0,1.18), "upper_arm.R")
    bone("hand.R", (0.64,0,1.18), (0.69,0,1.08), "forearm.R")
    bone("thigh.L", (-0.12,0,1.08), (-0.13,0,0.62), "pelvis")
    bone("shin.L", (-0.13,0,0.62), (-0.12,0,0.22), "thigh.L")
    bone("foot.L", (-0.12,0,0.22), (-0.12,-0.16,0.08), "shin.L")
    bone("thigh.R", (0.12,0,1.08), (0.13,0,0.62), "pelvis")
    bone("shin.R", (0.13,0,0.62), (0.12,0,0.22), "thigh.R")
    bone("foot.R", (0.12,0,0.22), (0.12,-0.16,0.08), "shin.R")
    bpy.ops.object.mode_set(mode="OBJECT")

    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, location=(0,0,1.86), scale=(0.16,0.16,0.19))
    head = bpy.context.object
    head.name = "MESH_Mannequin"
    bpy.ops.object.shade_smooth()
    body_parts = [
        ((0,0,1.47),(0.28,0.18,0.34)),
        ((-0.50,0,1.50),(0.10,0.10,0.28)),
        ((0.50,0,1.50),(0.10,0.10,0.28)),
        ((-0.18,0,0.84),(0.13,0.13,0.42)),
        ((0.18,0,0.84),(0.13,0.13,0.42)),
    ]
    for i, (loc, scale) in enumerate(body_parts):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, location=loc, scale=scale)
        part = bpy.context.object
        part.name = f"MESH_Mannequin_{i}"
        bpy.ops.object.shade_smooth()
        mod = part.modifiers.new("Armature", "ARMATURE")
        mod.object = arm
        part.parent = arm
    mod = head.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    head.parent = arm
    for obj in (head,) + tuple(bpy.data.objects[f"MESH_Mannequin_{i}"] for i in range(5)):
        obj.data.materials.append(materials["MAT_Fern_Silhouette_RedRim"])

    # 10 deterministic, named NLA action strips.
    arm.animation_data_create()
    for index, action_name in enumerate(ACTIONS):
        action = bpy.data.actions.new(action_name)
        pose_bone = arm.pose.bones.get("spine")
        if pose_bone:
            pose_bone.rotation_mode = "XYZ"
            for frame in (1, 24, 48):
                pose_bone.rotation_euler[0] = 0.025 * math.sin((frame + index) * 0.31)
                pose_bone.rotation_euler[1] = 0.035 * math.sin((frame + index) * 0.23)
                pose_bone.keyframe_insert("rotation_euler", frame=frame)
        strip = arm.animation_data.nla_tracks.new()
        strip.name = action_name
        strip.strips.new(action_name, 1, action)
    arm.animation_data.action = None

    # Auto-ingest one Mixamo FBX per action name when dropped into mixamo_drops/.
    mixamo_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "mixamo_drops")
    if os.path.isdir(mixamo_dir):
        for action_name in ACTIONS:
            fbx = os.path.join(mixamo_dir, action_name + ".fbx")
            if os.path.isfile(fbx):
                try:
                    bpy.ops.import_scene.fbx(filepath=fbx)
                    imported_arm = bpy.context.object
                    if imported_arm and imported_arm.animation_data and imported_arm.animation_data.action:
                        imported_arm.animation_data.action.name = action_name
                except Exception:
                    pass


def add_camera_and_lights():
    bpy.ops.object.camera_add(location=(0, -5.2, 2.1))
    cam = bpy.context.object
    cam.name = "CAM_MAIN"
    cam.data.lens = 35
    bpy.ops.object.empty_add(type="SPHERE", location=(0, 0, 1.2))
    target = bpy.context.object
    target.name = "EMPTY_CAM_TARGET"
    constraint = cam.constraints.new("TRACK_TO")
    constraint.target = target
    constraint.track_axis = "TRACK_NEGATIVE_Z"
    constraint.up_axis = "UP_Y"
    cam.data.dof.use_dof = True
    cam.data.dof.focus_object = target
    cam.data.dof.aperture_fstop = 2.8


def make_room(name, idx):
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    floor_mat = principled_material(f"MAT_{name}_floor", (0.018,0.020,0.024), 0.72)
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0,0,0))
    floor = bpy.context.object
    floor.name = f"{name}_FLOOR"
    floor.data.materials.append(floor_mat)
    for obj in (floor,):
        col.objects.link(obj)
        if obj.name in bpy.context.scene.collection.objects:
            bpy.context.scene.collection.objects.unlink(obj)
    anchors = (
        ("ANCHOR_CENTER", (0,0,0)),
        ("ANCHOR_DESK", (-0.3,-0.1,0)),
        ("ANCHOR_SECONDARY", (2.0,0.5,0)),
        ("ANCHOR_PROP_SURFACE", (0,0.8,0)),
    )
    for anchor_name, loc in anchors:
        bpy.ops.object.empty_add(type="PLAIN_AXES", location=loc)
        empty = bpy.context.object
        empty.name = anchor_name
        for c in list(empty.users_collection):
            c.objects.unlink(empty)
        col.objects.link(empty)
    bpy.ops.object.light_add(type="SPOT", location=(-1.5,-3.0,4.5))
    key = bpy.context.object
    key.name = "LIGHT_KEY"
    key.data.energy = 900
    key.data.color = (1.0,0.78,0.65)
    for c in list(key.users_collection):
        c.objects.unlink(key)
    col.objects.link(key)
    bpy.ops.object.light_add(type="AREA", location=(1.8,1.0,3.0))
    rim = bpy.context.object
    rim.name = "LIGHT_RIM"
    rim.data.energy = 500
    rim.data.color = (0.35,0.55,1.0)
    for c in list(rim.users_collection):
        c.objects.unlink(rim)
    col.objects.link(rim)
    if name == "ROOM_interrogation_desk":
        desk = add_cube("DESK", (0,-0.15,0.75), (1.5,0.55,0.12), floor_mat)
        chair = add_cube("CHAIR", (-0.5,-1.0,0.55), (0.38,0.38,0.55), floor_mat)
        for obj in (desk, chair):
            for users_col in list(obj.users_collection):
                users_col.objects.unlink(obj)
            col.objects.link(obj)
    elif name == "ROOM_server_corridor":
        for side in (-1,1):
            for i in range(5):
                rack = add_cube(f"RACK_{side}_{i}", (side*(2.2+i*0.02), i*1.5-3,1.2), (0.35,0.65,1.2), floor_mat)
                for users_col in list(rack.users_collection):
                    users_col.objects.unlink(rack)
                col.objects.link(rack)
    elif name == "ROOM_evidence_board":
        board = add_cube("EVIDENCE_BOARD", (0,2.0,1.7), (2.0,0.05,1.2), floor_mat)
        for users_col in list(board.users_collection):
            users_col.objects.unlink(board)
        col.objects.link(board)
    return col


def main():
    clean_scene()
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - High Contrast"
    scene.world = bpy.data.worlds.new("Dark World")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.002,0.002,0.003,1)
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.03
    scene.view_layers[0].use_pass_mist = True
    scene.view_layers[0].use_pass_ambient_occlusion = True
    scene.view_layers[0].use_pass_normal = True
    scene.view_layers[0].use_pass_diffuse_color = True

    materials = make_materials()
    make_rigged_mannequin(materials)
    add_camera_and_lights()
    for i, room in enumerate(ROOMS):
        make_room(room, i)

    # Packed deterministic 1024x1024 static room lightmap placeholder.
    for i, room_name in enumerate(ROOMS):
        image = bpy.data.images.new(f"LIGHTMAP_{room_name}", width=1024, height=1024, alpha=True)
        image.generated_color = (0.018, 0.020, 0.024, 1.0)
        image.pack()

    if hasattr(scene.render.bake, "use_pass_ao"):
        scene.render.bake.use_pass_ao = True
    scene.render.bake.margin = 8

    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--")+1:]
    else:
        argv = []
    out = "assets/fern_master_kit.blend"
    if "--out" in argv:
        out = argv[argv.index("--out")+1]
    out_abs = os.path.abspath(out)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out_abs)
    print("WROTE " + out_abs)


if __name__ == "__main__":
    main()
