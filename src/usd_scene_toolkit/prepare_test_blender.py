"""Prepare Blender scenes for USD export from the 3D View sidebar or F3."""

bl_info = {
    "name": "USD 场景准备",
    "author": "tuqiangnihao",
    "version": (1, 5, 6),
    "blender": (5, 2, 0),
    "location": "3D 视图 > 侧栏 > USD 准备",
    "description": "分步转换机械动画、整理场景并写入 USD 导出标签",
    "category": "Import-Export",
}

from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
import tempfile
import traceback
import unicodedata

import bmesh
import bpy
from bpy_extras import anim_utils
from mathutils import Matrix, Quaternion, Vector
import numpy as np

EPS = 0.001
IDENT = Matrix.Identity(4)
MOTION_PROPS = ("location", "rotation_quaternion", "scale")
ONE = (1.0, 1.0, 1.0)
SIMREADY_NAMESPACE = "userProperties:simready:"
TRANSFORM_PATHS = {
    *MOTION_PROPS, "rotation_euler", "rotation_axis_angle", "delta_location",
    "delta_rotation_euler", "delta_rotation_quaternion", "delta_scale",
    "matrix_basis", "matrix_local", "matrix_parent_inverse", "matrix_world", "rotation_mode",
}
stat = Counter()
details = defaultdict(list)


# Rigid transform sampling and geometry preparation


def flatten(matrix):
    return tuple(x for row in matrix for x in row)


def mat(values):
    return Matrix(tuple(values[i : i + 4] for i in range(0, 16, 4)))


def render_collections(scene):
    layer = bpy.context.view_layer
    if scene != bpy.context.scene:
        raise ValueError("请在当前场景运行")
    pending = [layer.layer_collection]
    while pending:
        branch = pending.pop()
        if branch.exclude or branch.collection.hide_render:
            continue
        yield branch.collection
        pending.extend(branch.children)


def render_objects(scene):
    # A second, enabled collection path makes a multiply linked object eligible.
    members = {o for c in render_collections(scene) for o in c.objects if not o.hide_render}
    return [o for o in scene.objects if o in members]


def materials_of(objects):
    return list(dict.fromkeys(s.material for o in objects for s in o.material_slots if s.material))


def scope_ids():
    scene = bpy.context.scene
    objs = render_objects(scene)
    ids = set(objs)
    ids.update(o.data for o in objs if o.data)
    ids.update(o.data.shape_keys for o in objs if getattr(o.data, "shape_keys", None))
    mats = materials_of(objs)
    ids.update(mats)
    ids.update(render_collections(scene))
    ids.add(scene)
    trees = shader_trees(mats)
    ids.update(t for t in trees if not t.is_embedded_data)
    # Never rename images also referenced by out-of-scope materials.
    other = shader_trees(set(bpy.data.materials).difference(mats))
    def images(trees):
        return {n.image for t in trees for n in t.nodes if getattr(n, "image", None)}
    ids.update(images(trees) - images(other))
    for owner in list(ids):
        ad = getattr(owner, "animation_data", None)
        if ad:
            if ad.action:
                ids.add(ad.action)
            ids.update(s.action for t in ad.nla_tracks for s in t.strips if s.action)
    return ids


def scoped(name):
    ids = scope_ids()
    return [v for v in getattr(bpy.data,name) if v in ids]


def isolate_render_data(scene, step):
    # Keep sharing within the export set, detach only across its boundary.
    objs = render_objects(scene)
    outside = set(bpy.data.objects).difference(objs)
    data_out = {o.data for o in outside if o.data}
    mats_out = set(materials_of(outside))
    copies = {}
    def local(id):
        if id not in copies:
            copies[id] = id.copy()
        return copies[id]
    if step in (1, 2, 3, 4, 5, 6):
        for o in objs:
            if not o.is_editable:
                continue
            if o.data in data_out and (step in (4,5,6) or
                    (step in (2,3) and getattr(o.data, "shape_keys", None)) or any(
                    s.link=='DATA' and s.material in mats_out for s in o.material_slots)):
                o.data = local(o.data)
            if step in (2,3):
                continue
            for s in o.material_slots:
                if s.material in mats_out and (s.link=='OBJECT' or o.data.is_editable):
                    s.material = local(s.material)
    if step in (4,5,6):
        shared = shader_trees(mats_out)
        seen = set()
        def detach(tree):
            if not tree or tree in seen or not tree.is_editable:
                return
            seen.add(tree)
            for n in tree.nodes:
                if n.type=='GROUP' and n.node_tree:
                    if n.node_tree in shared:
                        n.node_tree = local(n.node_tree)
                    detach(n.node_tree)
        for m in materials_of(objs):
            detach(m.node_tree)
    if step in (2,4,5):
        def action_refs(objects):
            for o in objects:
                for owner in (o,getattr(o.data,'shape_keys',None)):
                    ad = owner and owner.animation_data
                    if ad:
                        if ad.action:
                            yield ad
                        for t in ad.nla_tracks:
                            yield from (s for s in t.strips if s.action)
        external = {a.action for a in action_refs(outside)}
        for ref in action_refs(objs):
            if ref.action in external:
                slot = ref.action_slot
                ref.action = local(ref.action)
                if slot:
                    ref.action_slot = next(s for s in ref.action.slots if s.identifier == slot.identifier)
    print(f"USD 准备 · 当前视图层渲染范围 {len(objs)} 个物体，隔离 {len(copies)} 个共享数据块",flush=True)


def bind_rig(scene):
    rigs = {o.name: o for o in render_objects(scene) if o.type == "ARMATURE"}
    bindings = {}
    for obj in render_objects(scene):
        mods = [m for m in obj.modifiers if m.type == "ARMATURE"]
        if mods:
            assert len(mods) == 1, obj.name
            arm = mods[0]
            rig = arm.object
            if rig and rig.name not in rigs:
                raise ValueError(f"{obj.name} 依赖渲染范围外的骨架 {rig.name}，请启用该骨架的渲染后再转换")
            assert (
                rig
                and rig.name in rigs
                and obj.parent == rig
                and obj.parent_type == "OBJECT"
            ), obj.name
            assert (
                not arm.vertex_group
                and not arm.use_bone_envelopes
                and arm.use_vertex_groups
                and not arm.use_deform_preserve_volume
            ), obj.name
            names = {
                g.index: g.name
                for g in obj.vertex_groups
                if rig.data.bones.get(g.name) and rig.data.bones[g.name].use_deform
            }
            used = set()
            for v in obj.data.vertices:
                w = [g.group for g in v.groups if g.weight > 1e-7 and g.group in names]
                assert len(w) == 1, obj.name
                used.add(names[w[0]])
            assert len(used) == 1, obj.name
            bone = next(iter(used))
            bindings[obj.name] = (
                rig.name,
                bone,
                "skin",
                arm.name,
                flatten(
                    rig.data.bones[bone].matrix_local.inverted()
                    @ obj.matrix_parent_inverse
                ),
            )
        elif obj.parent and obj.parent.name in rigs:
            rig = obj.parent
            assert rig.type == "ARMATURE", obj.name
            if obj.parent_type == "BONE":
                b = rig.data.bones[obj.parent_bone]
                offset = (
                    b.matrix_local.inverted()
                    if b.use_relative_parent
                    else Matrix.Translation(
                        (0, b.length * obj.parent_bone_head_tail_factor, 0)
                    )
                )
                inv = offset @ obj.matrix_parent_inverse
                bindings[obj.name] = (rig.name, b.name, "bone", None, flatten(inv))
            else:
                assert obj.parent_type == "OBJECT", obj.name
                bindings[obj.name] = (
                    rig.name,
                    "",
                    "root",
                    None,
                    flatten(obj.matrix_parent_inverse),
                )
    return rigs, bindings


def curves(action):
    for layer in action.layers:
        for strip in layer.strips:
            for group in strip.channelbags:
                yield from group.fcurves


def numeric_zero(x):
    return abs(x) < 1e-10


def clamp_static_scale(obj):
    result = 0
    for prop in ("scale", "delta_scale") if obj.type != "POSE_BONE" else ("scale",):
        axis = getattr(obj, prop)
        for i in range(3):
            if numeric_zero(axis[i]):
                axis[i] = EPS
                result += 1
    return result


def patch_scale(scene):
    counts = Counter()
    for obj in render_objects(scene):
        counts["static_axes"] += clamp_static_scale(obj)
        if obj.type == "ARMATURE":
            for b in obj.pose.bones:
                for i in range(3):
                    if numeric_zero(b.scale[i]):
                        b.scale[i] = EPS
                        counts["pose_axes"] += 1
    for a in scoped("actions"):
        for fc in curves(a):
            if fc.data_path.rsplit(".", 1)[-1] not in {"scale", "delta_scale"}:
                continue
            points = list(fc.keyframe_points)
            if not points:
                continue
            signs = [1 if k.co.y > 0 else -1 if k.co.y < 0 else 0 for k in points]
            for i, k in enumerate(points):
                if numeric_zero(k.co.y):
                    nearby = next((v for v in reversed(signs[:i]) if v), 0) or next(
                        (v for v in signs[i + 1 :] if v), 1
                    )
                    k.co.y = nearby * EPS
                    k.handle_left.y = k.co.y
                    k.handle_right.y = k.co.y
                    counts["zero_keys"] += 1
            for left, right in zip(points, points[1:]):
                a_sign = math.copysign(1.0, left.co.y)
                if a_sign * right.co.y < 0:
                    left.interpolation = "CONSTANT"
                    counts["sign_steps"] += 1
                elif left.interpolation == "BEZIER":
                    if a_sign * left.handle_right.y <= 0:
                        left.handle_right_type = "FREE"
                        left.handle_right.y = a_sign * EPS
                        counts["handles"] += 1
                    if a_sign * right.handle_left.y <= 0:
                        right.handle_left_type = "FREE"
                        right.handle_left.y = a_sign * EPS
                        counts["handles"] += 1
            if fc.extrapolation == "LINEAR":
                fc.extrapolation = "CONSTANT"
                counts["extrapolation"] += 1
            fc.update()
    return dict(counts)


def motion_frames(scene):
    start = min(0, scene.frame_start)
    end = max(scene.frame_end, scene.frame_current)
    extra = set()
    animation_ids = list(render_objects(scene)) + scoped("shape_keys")
    for o in animation_ids:
        ad = o.animation_data
        if not ad:
            continue
        if ad.action:
            end = max(end, math.ceil(ad.action.frame_range[1]))
            start = min(start, math.floor(ad.action.frame_range[0]))
            for fc in curves(ad.action):
                for k in fc.keyframe_points:
                    extra.add(round(float(k.co.x), 5))
        for t in ad.nla_tracks:
            if t.mute:
                continue
            for strip in t.strips:
                end = max(end, math.ceil(strip.frame_end))
                start = min(start, math.floor(strip.frame_start))
                extra.update((round(strip.frame_start, 5), round(strip.frame_end, 5)))
                if (
                    strip.action
                    and not strip.use_animated_time
                    and not strip.use_reverse
                    and abs(strip.repeat - 1) < 1e-6
                ):
                    for fc in curves(strip.action):
                        for k in fc.keyframe_points:
                            f = (
                                strip.frame_start
                                + (k.co.x - strip.action_frame_start) * strip.scale
                            )
                            if strip.frame_start - 1e-5 <= f <= strip.frame_end + 1e-5:
                                extra.add(round(f, 5))
    return sorted(
        set(range(start, end + 1)).union(
            f for f in extra if start <= f <= end and abs(f - round(f)) > 1e-4
        )
    )


def set_frame(scene, f):
    floor = math.floor(f)
    scene.frame_set(floor, subframe=f - floor)


def sample_indices(mesh):
    return (
        sorted({0, len(mesh.vertices) // 2, len(mesh.vertices) - 1})
        if len(mesh.vertices)
        else []
    )


def mesh_sample(e):
    if e.type != "MESH" or not e.data:
        return None
    return (
        len(e.data.vertices),
        len(e.data.polygons),
        [tuple(e.matrix_world @ e.data.vertices[i].co) for i in sample_indices(e.data)],
    )


@contextmanager
def evaluate_members(scene, objects):
    objs = list(dict.fromkeys(objects))
    forced = [o for o in objs if not o.visible_get()]
    if not forced:
        yield
        return
    col = bpy.data.collections.new("Temporary motion evaluation")
    scene.collection.children.link(col)
    view = bpy.context.view_layer
    states = []
    for o in forced:
        states.append((o, o.hide_viewport, o.hide_get(view_layer=view)))
        col.objects.link(o)
        o.hide_viewport = False
        o.hide_set(False, view_layer=view)
    view.update()
    try:
        yield
    finally:
        for o, hide_viewport, hide in states:
            o.hide_set(hide, view_layer=view)
            o.hide_viewport = hide_viewport
        bpy.data.collections.remove(col)
        view.update()


def capture(scene, rigs, bindings, live_geometry):
    initial = scene.frame_current_final
    bone_parents = {}
    frames = motion_frames(scene)
    checks = {}
    check_frames = set(
        frames[::39]
        + [frames[-1], 0, 210, 281, 395, 415, 689, 900, 915, 994, 995, 1130, 1189]
    )
    for r in rigs.values():
        bp = {b.name: b.parent.name if b.parent else "" for b in r.data.bones}
        for bone, parent in bp.items():
            bone_parents[(r.name, bone)] = (r.name, parent)
        bone_parents[(r.name, "")] = None
    tracks = {tag: [] for tag in bone_parents}
    for i, f in enumerate(frames):
        set_frame(scene, f)
        dg = bpy.context.evaluated_depsgraph_get()
        for r in rigs.values():
            e = r.evaluated_get(dg)
            tracks[(r.name, "")].append(flatten(e.matrix_world))
            pb = e.pose.bones
            for b in pb:
                inverse = b.parent.matrix.inverted() if b.parent else IDENT
                tracks[(r.name, b.name)].append(flatten(inverse @ b.matrix))
        if f in check_frames:
            expected = {}
            for n, row in bindings.items():
                o = bpy.data.objects[n]
                e = o.evaluated_get(dg)
                if row[2] == "skin":
                    # The undeformed mesh remains the same rigid object after the skin stack is replaced.
                    expected[n] = mesh_sample(e)
                elif o.type == "MESH" and o not in live_geometry:
                    expected[n] = mesh_sample(e)
                else:
                    expected[n] = ("matrix", flatten(e.matrix_world))
            checks[f] = expected
        if i % 250 == 0:
            print("SAMPLED", i, len(frames), f, flush=True)
    set_frame(scene, initial)
    return dict(
        frames=frames,
        tracks=tracks,
        parents=bone_parents,
        bindings=bindings,
        checks=checks,
    )


def decomposition(M, fallback=None):
    if sum(M.col[i].to_3d().length < 1e-9 for i in range(3)) == 3:
        return (
            M.translation.copy(),
            (fallback.copy() if fallback is not None else Quaternion()),
            Vector((EPS,) * 3),
            False,
        )
    t, q, s = M.decompose()
    diag = Matrix.LocRotScale(t, q, s)
    width = max(1.0e-5, max(M.col[j].to_3d().length for j in range(3)))
    residual = (
        max(abs(M[i][j] - diag[i][j]) for i in range(3) for j in range(3)) / width
    )
    for i in range(3):
        if numeric_zero(s[i]):
            s[i] = EPS
    return t, q, s, residual > 1.0e-4


def motion(values):
    matrices = [mat(r) for r in values]
    default_q = next(
        (
            M.to_quaternion()
            for M in matrices
            if min(M.col[i].to_3d().length for i in range(3)) > 1e-9
        ),
        Quaternion(),
    )
    first = []
    shear = False
    for M in matrices:
        t, q, s, bad = decomposition(M, default_q)
        shear |= bad
        if min(M.col[i].to_3d().length for i in range(3)) > 1e-9:
            default_q = q
        first.append((t, q, s))
    if not shear:
        return first, None
    first = []
    second = []
    # A pair of transforms exactly represents a static or animated shear.
    for M in matrices:
        A = np.array(M.to_3x3(), dtype=float)
        U, D, Vt = np.linalg.svd(A)
        if np.linalg.det(U) < 0:
            U[:, -1] *= -1
            D[-1] *= -1
        if np.linalg.det(Vt) < 0:
            Vt[-1, :] *= -1
            D[-1] *= -1
        first.append(
            (
                M.translation.copy(),
                Matrix(U.tolist()).to_quaternion(),
                Vector([x if not numeric_zero(x) else EPS for x in D]),
            )
        )
        second.append(
            (
                Vector((0.0, 0.0, 0.0)),
                Matrix(Vt.tolist()).to_quaternion(),
                Vector((1.0, 1.0, 1.0)),
            )
        )
    return first, second


def key_channel(bag, path, index, frames, values):
    data = np.array(values, dtype=np.float64)
    # Keep endpoints and points that change within a channel.
    diff = np.abs(np.diff(data))
    if np.max(np.abs(data - data[0]), initial=0.0) < 1e-8:
        return
    keep = np.zeros(len(data), dtype=bool)
    keep[[0, -1]] = True
    masks = diff > 1e-9
    keep[:-1] |= masks
    keep[1:] |= masks
    ti = np.flatnonzero(keep)
    fcurve = bag.fcurves.new(path, index=index)
    points = fcurve.keyframe_points
    points.add(len(ti))
    points.foreach_set(
        "co",
        np.column_stack((np.asarray(frames)[ti], data[ti])).astype(np.float32).ravel(),
    )
    for idx, key in enumerate(points):
        if (
            path == "scale"
            and idx + 1 < len(ti)
            and data[ti[idx]] * data[ti[idx + 1]] < 0
        ):
            key.interpolation = "CONSTANT"
        else:
            key.interpolation = "LINEAR"
    fcurve.update()


def assign_motion(obj, frames, series):
    obj.rotation_mode = "QUATERNION"
    channels = defaultdict(list)
    previous = None
    for t, q, s in series:
        q = q.normalized()
        if previous is not None:
            q.make_compatible(previous)
        previous = q.copy()
        for path, data in zip(MOTION_PROPS, (t, q, s)):
            for i, x in enumerate(data):
                channels[(path, i)].append(x)
    obj.location, obj.rotation_quaternion, obj.scale = series[0]
    if not any(max(vals) - min(vals) > 1e-8 for vals in channels.values()):
        return
    action = bpy.data.actions.new(obj.name + " Xform")
    ad = obj.animation_data_create()
    ad.action = action
    ad.action_slot = action.slots.new(id_type="OBJECT", name=obj.name)
    bag = anim_utils.action_ensure_channelbag_for_slot(action, ad.action_slot)
    for (path, index), values in channels.items():
        key_channel(bag, path, index, frames, values)


def link_like(obj, source):
    enabled = set(render_collections(bpy.context.scene))
    for col in source.users_collection:
        if col in enabled:
            col.objects.link(obj)
    assert obj.users_collection, source.name


def empty(name, source):
    o = bpy.data.objects.new(name, None)
    link_like(o, source)
    o.empty_display_type = "PLAIN_AXES"
    o.empty_display_size = 0.035
    o.hide_render = source.hide_render
    o.hide_viewport = source.hide_viewport
    return o


def animate_with_parent(obj, frames, values, parent, source):
    one, two = motion(values)
    if two is None:
        obj.parent = parent
        assign_motion(obj, frames, one)
        return 0
    carrier = empty(obj.name + " Scale Axes", source)
    carrier.parent = parent
    obj.parent = carrier
    assign_motion(carrier, frames, one)
    assign_motion(obj, frames, two)
    return 1


def bake_shape_modifiers(obj, scene):
    shape = obj.data.shape_keys
    assert shape and shape.use_relative, obj.name
    block_defs = [
        dict(
            name=k.name,
            relative=k.relative_key.name,
            value=k.value,
            slider_min=k.slider_min,
            slider_max=k.slider_max,
            mute=k.mute,
            vertex_group=k.vertex_group,
            interpolation=k.interpolation,
        )
        for k in shape.key_blocks
    ]
    ad = shape.animation_data
    assert not ad or (not ad.nla_tracks and not ad.drivers), obj.name
    saved_action = ad.action if ad else None
    slot = ad.action_slot if ad else None
    old_show = obj.show_only_shape_key
    old_active = obj.active_shape_key_index
    base = None
    positions = []
    try:
        obj.show_only_shape_key = True
        for i in range(len(block_defs)):
            obj.active_shape_key_index = i
            obj.update_tag()
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            e = obj.evaluated_get(dg)
            assert e.is_evaluated
            if i == 0:
                base = bpy.data.meshes.new_from_object(
                    e, preserve_all_data_layers=True, depsgraph=dg
                )
            assert len(e.data.vertices) == len(base.vertices) and len(
                e.data.polygons
            ) == len(base.polygons), obj.name
            data = np.empty(len(e.data.vertices) * 3, dtype=np.float32)
            e.data.vertices.foreach_get("co", data)
            positions.append(data)
    finally:
        obj.show_only_shape_key = old_show
        obj.active_shape_key_index = old_active
    obj.modifiers.clear()
    obj.data = base
    for props, coords in zip(block_defs, positions):
        key = obj.shape_key_add(name=props["name"], from_mix=False)
        key.data.foreach_set("co", coords)
        for n in (
            "slider_min",
            "slider_max",
            "value",
            "mute",
            "vertex_group",
            "interpolation",
        ):
            setattr(key, n, props[n])
    replacement = obj.data.shape_keys
    for props in block_defs:
        replacement.key_blocks[props["name"]].relative_key = replacement.key_blocks[
            props["relative"]
        ]
    if saved_action:
        new = replacement.animation_data_create()
        new.action = saved_action
        new.action_slot = slot
    obj.show_only_shape_key = old_show
    obj.active_shape_key_index = old_active
    obj.update_tag()


def verify(scene, cache, preserved_modifiers):
    initial = scene.frame_current_final
    max_errors = defaultdict(lambda: [0.0, None])
    trouble = []
    for frame, checks in cache["checks"].items():
        set_frame(scene, frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for name, expected in checks.items():
            e = bpy.data.objects[name].evaluated_get(depsgraph)
            if expected is None:
                continue
            if expected[0] == "matrix":
                now = flatten(e.matrix_world)
                err = max(abs(a - b) for a, b in zip(expected[1], now))
                kind = "parent_matrix"
            else:
                actual = mesh_sample(e)
                if actual[:2] != expected[:2]:
                    trouble.append((name, frame, "topology", expected[:2], actual[:2]))
                    continue
                err = max(
                    (
                        (Vector(x) - Vector(y)).length
                        for x, y in zip(expected[2], actual[2])
                    ),
                    default=0.0,
                )
                kind = cache["bindings"][name][2]
            if err > max_errors[kind][0]:
                max_errors[kind] = [err, (name, frame)]
    set_frame(scene, initial)
    assert not trouble, trouble[:12]
    assert not any(
        o.type == "ARMATURE" or (o.modifiers and o not in preserved_modifiers)
        for o in render_objects(scene)
    )
    assert not any(
        numeric_zero(axis) for o in render_objects(scene) for axis in (*o.scale, *o.delta_scale)
    )
    return dict(max_errors)


def apply_rig_motion(scene, rigs, bindings, cache):
    assert bindings == cache["bindings"], "Bindings changed since the snapshot"
    stats = Counter()
    current = scene.frame_current_final
    frames = cache["frames"]
    before_objs = {r.name: r for r in rigs.values()}
    generated = {}
    for tag in cache["tracks"]:
        rig, bone = tag
        source = before_objs[rig]
        generated[tag] = empty("MOTION " + rig + (" " + bone if bone else ""), source)
    for tag, values in cache["tracks"].items():
        o = generated[tag]
        par = cache["parents"][tag]
        stats["shear_helpers"] += animate_with_parent(
            o, frames, values, generated[par] if par else None, o
        )
        stats["empties"] += 1
    for n, (rig, bone, style, modifier, parent_inverse) in bindings.items():
        obj = bpy.data.objects[n]
        obj.parent = generated[(rig, bone)]
        obj.parent_type = "OBJECT"
        obj.parent_bone = ""
        obj.matrix_parent_inverse = mat(parent_inverse)
        if modifier:
            obj.modifiers.remove(obj.modifiers[modifier])
            stats["rigid_skin_to_xform"] += 1
        else:
            stats["bone_children"] += 1
    for name, original in before_objs.items():
        if original.children or len(original.users_scene)>1:
            original.hide_render = True
            continue
        replacement = generated[(name, "")]
        # Redirect object references and leave the replacement at the original root name.
        original.user_remap(replacement)
        bpy.data.objects.remove(original, do_unlink=True)
        replacement.name = name
        stats["rigs"] += 1
    bpy.context.view_layer.update()
    set_frame(scene, current)
    return dict(stats)


def instance_generators(objects):
    # A GN result may contain instances without a mesh component. Converting
    # that result via new_from_object would silently discard the instances.
    candidates = {o for o in objects if any(m.type == "NODES" for m in o.modifiers)}
    if not candidates:
        return set()
    dg = bpy.context.evaluated_depsgraph_get()
    return {i.parent.original for i in dg.object_instances
            if i.is_instance and i.parent and i.parent.original in candidates}


def apply_geometry(scene, preserved_modifiers):
    stats = Counter()
    dg = bpy.context.evaluated_depsgraph_get()
    meshes = {}
    special = []
    for o in list(render_objects(scene)):
        if not o.modifiers or o in preserved_modifiers:
            continue
        assert o.type == "MESH", (o.name, o.type)
        e = o.evaluated_get(dg)
        stats["direct_apply"] += len(o.modifiers)
        if o.data.shape_keys:
            special.append(o)
        else:
            fallback = None
            if not e.is_evaluated:
                # Hidden collection members still need their modifier stack baked.
                scratch = bpy.data.collections.new("Modifier evaluation")
                scene.collection.children.link(scratch)
                scratch.objects.link(o)
                bpy.context.view_layer.update()
                dg = bpy.context.evaluated_depsgraph_get()
                e = o.evaluated_get(dg)
                fallback = scratch
            m = bpy.data.meshes.new_from_object(
                e, preserve_all_data_layers=True, depsgraph=dg
            )
            assert m and len(m.vertices) > 0, o.name
            meshes[o.name] = m
            if fallback:
                bpy.data.collections.remove(fallback)
    for obj in special:
        bake_shape_modifiers(obj, scene)
        stats["shape_key_mesh"] += 1
    for name, geo in meshes.items():
        obj = bpy.data.objects[name]
        obj.data = geo
        obj.modifiers.clear()
    bpy.context.view_layer.update()
    return dict(stats)


def change_empty_parents():
    context = bpy.context
    scene = context.scene
    view = context.view_layer
    assert context.mode == "OBJECT", context.mode
    included = set(render_objects(scene))
    objects = [
        o
        for o in render_objects(scene)
        if o.type == "MESH" and not o.modifiers and not o.data.vertices and o.children and included.issuperset(o.children_recursive)
    ]
    for obj in objects:
        d = obj.animation_data
        assert (
            not obj.library
            and not obj.constraints
            and obj.instance_type == "NONE"
        ), obj.name
        assert not d or (not d.drivers and not d.nla_tracks), obj.name
    if not objects:
        print("NO_EMPTY_MESH_PARENTS", flush=True)
        return

    frame0 = scene.frame_current
    sub0 = scene.frame_subframe
    sample_frames = sorted(
        {scene.frame_start, scene.frame_end, frame0, 180, 281, 415, 689, 915, 994, 1130}
    )
    active = view.objects.active.name if view.objects.active else None
    targets = {
        o.name: dict(
            original=o,
            parent=o.parent.name if o.parent else None,
            children=sorted(x.name for x in o.children),
            collections=sorted(c.name for c in o.users_collection),
            hidden=o.hide_get(view_layer=view),
            selected=o.select_get(view_layer=view),
            action=o.animation_data.action if o.animation_data else None,
            names=sorted({o.name, *[x.name for x in o.children_recursive]}),
        )
        for o in objects
    }

    def sample():
        result = {}
        try:
            for frame in sample_frames:
                scene.frame_set(frame)
                result[frame] = {
                    name: bpy.data.objects[name].matrix_world.copy()
                    for data in targets.values()
                    for name in data["names"]
                }
        finally:
            scene.frame_set(frame0, subframe=sub0)
        return result

    original_matrices = sample()
    mapped = {}
    try:
        for name, meta in targets.items():
            o = meta["original"]
            n = bpy.data.objects.new(name, None)
            mapped[name] = [n, False]
            n.empty_display_type = "PLAIN_AXES"
            n.empty_display_size = 0.025
            n.parent = o.parent
            n.parent_type = o.parent_type
            if o.parent_type == "BONE":
                n.parent_bone = o.parent_bone
                n.parent_bone_head_tail_factor = o.parent_bone_head_tail_factor
            if o.parent_type in {"VERTEX", "VERTEX_3"}:
                n.parent_vertices = o.parent_vertices
            n.matrix_parent_inverse = o.matrix_parent_inverse.copy()
            for attr in (
                "rotation_mode",
                "location",
                "rotation_euler",
                "rotation_quaternion",
                "rotation_axis_angle",
                "scale",
                "delta_location",
                "delta_rotation_euler",
                "delta_rotation_quaternion",
                "delta_scale",
                "hide_viewport",
                "hide_render",
                "hide_select",
                "show_name",
                "show_in_front",
                "color",
                "lock_location",
                "lock_rotation",
                "lock_scale",
                "lock_rotation_w",
                "lock_rotations_4d",
            ):
                setattr(n, attr, getattr(o, attr))
            for prop in o.keys():
                n[prop] = o[prop]
            ad = o.animation_data
            if ad and ad.action:
                new = n.animation_data_create()
                new.action = ad.action
                new.action_slot = ad.action_slot
                new.action_blend_type = ad.action_blend_type
                new.action_extrapolation = ad.action_extrapolation
                new.action_influence = ad.action_influence
                new.use_nla = ad.use_nla
            o.user_remap(n)
            mapped[name][1] = True
            o.name = name + " (source mesh)"
            n.name = name
        view.update()
        for name, meta in targets.items():
            n = mapped[name][0]
            assert n.name == name and n.type == "EMPTY" and not n.data
            assert sorted(x.name for x in n.children) == meta["children"], name
            assert (n.parent.name if n.parent else None) == meta["parent"], name
            assert sorted(c.name for c in n.users_collection) == meta["collections"], (
                name
            )
            assert (n.animation_data.action if n.animation_data else None) == meta[
                "action"
            ], name
            if n.name in view.objects:
                n.hide_set(meta["hidden"], view_layer=view)
                n.select_set(meta["selected"], view_layer=view)
        if active and active in view.objects:
            view.objects.active = view.objects[active]
        actual_matrices = sample()
        error = max(
            abs(prior[i][j] - actual_matrices[frame][name][i][j])
            for frame, values in original_matrices.items()
            for name, prior in values.items()
            for i in range(4)
            for j in range(4)
        )
        assert error < 1e-5, error
    except Exception:
        for name, (n, remapped) in reversed(list(mapped.items())):
            o = targets[name]["original"]
            if remapped:
                n.user_remap(o)
            bpy.data.objects.remove(n, do_unlink=True)
            o.name = name
        view.update()
        scene.frame_set(frame0, subframe=sub0)
        raise
    for meta in targets.values():
        bpy.data.objects.remove(meta["original"], do_unlink=True)
    view.update()
    assert not any(
        o.type == "MESH" and not o.modifiers and not o.data.vertices and o.children and included.issuperset(o.children_recursive)
        for o in render_objects(scene)
    )
    print(
        json.dumps(
            {
                "converted": {n: len(m["children"]) for n, m in targets.items()},
                "sample_frames": len(sample_frames),
                "matrix_error": error,
                "file": bpy.data.filepath,
                "dirty": bpy.data.is_dirty,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


# Static scale and texture coordinate compensation


def animated_axes(obj):
    axes = set()
    ad = obj.animation_data
    if not ad:
        return axes
    action_slots = []
    if ad.action:
        action_slots.append((ad.action, ad.action_slot))
    for track in ad.nla_tracks:
        for strip in track.strips:
            if strip.action:
                action_slots.append((strip.action, strip.action_slot))
    for action, slot in action_slots:
        if not slot:
            continue
        for ly in action.layers:
            for strip in ly.strips:
                bag = strip.channelbag(slot)
                if bag:
                    axes.update(
                        f.array_index
                        for f in bag.fcurves
                        if f.data_path in {"scale", "delta_scale"}
                    )
    axes.update(
        f.array_index for f in ad.drivers if f.data_path in {"scale", "delta_scale"}
    )
    return axes


def scale_matrix(v):
    return Matrix.Diagonal((*v, 1.0))


def check_targets(scene, live_geometry):
    objs = list(render_objects(scene))
    masks = {o: animated_axes(o) for o in objs}
    factors = {}
    for o in objs:
        s = tuple(
            1.0 if i in masks[o] else float(o.scale[i]) * float(o.delta_scale[i])
            for i in range(3)
        )
        assert all(math.isfinite(x) and abs(x) > 1e-10 for x in s), (o.name, s)
        if o not in live_geometry and extreme_scale(s) and any(
            i not in masks[o] and (o.scale[i] != 1.0 or o.delta_scale[i] != 1.0)
            for i in range(3)
        ):
            assert (
                o.type in {"MESH", "EMPTY", "LIGHT", "CAMERA"}
                and not o.library
                and not o.modifiers
            ), (o.name, o.type)
            assert o.instance_type == "NONE", o.name
            assert not o.constraints or (
                o.type == "CAMERA"
                and all(x.type == "DAMPED_TRACK" for x in o.constraints)
            ), o.name
            factors[o] = s
        if o.parent:
            assert o.parent_type == "OBJECT", (o.name, o.parent_type)
    return objs, masks, factors


def action_signatures():
    data = []
    for action in scoped("actions"):
        for ly in action.layers:
            for strip in ly.strips:
                for bag in strip.channelbags:
                    for f in bag.fcurves:
                        if f.data_path.rsplit(".", 1)[-1] not in {
                            "scale",
                            "delta_scale",
                        }:
                            continue
                        keys = tuple(
                            (
                                tuple(k.co),
                                tuple(k.handle_left),
                                tuple(k.handle_right),
                                k.handle_left_type,
                                k.handle_right_type,
                                k.interpolation,
                                k.easing,
                                k.back,
                                k.amplitude,
                                k.period,
                            )
                            for k in f.keyframe_points
                        )
                        data.append(
                            (
                                action.name,
                                bag.slot_handle,
                                f.data_path,
                                f.array_index,
                                f.extrapolation,
                                keys,
                            )
                        )
    payload = json.dumps(
        data, separators=(",", ":"), sort_keys=True, ensure_ascii=False
    )
    return len(data), hashlib.sha256(payload.encode()).hexdigest()


def corner_snapshot(mesh):
    # A polygon and its vertex identify a corner independent of handedness.
    normals = mesh.corner_normals
    return {
        (p.index, mesh.loops[i].vertex_index): normals[i].vector.copy()
        for p in mesh.polygons
        for i in p.loop_indices
    }


def triangulate_mesh(mesh):
    normals = np.empty((len(mesh.loops), 3), dtype=np.float32)
    mesh.corner_normals.foreach_get("vector", normals.ravel())
    # Triangulate copies corner attributes onto the new faces. Use that
    # correspondence to restore the normal belonging to each original corner.
    source_corner = mesh.attributes.new(".simready_triangle_source", "INT", "CORNER")
    name = source_corner.name
    bm = bmesh.new()
    try:
        source_corner.data.foreach_set("value", np.arange(len(normals), dtype=np.int32))
        bm.from_mesh(mesh)
        bmesh.ops.triangulate(
            bm,
            faces=[face for face in bm.faces if len(face.verts) > 3],
            quad_method="BEAUTY",
            ngon_method="BEAUTY",
        )
        bm.to_mesh(mesh)
        source_indices = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.attributes[name].data.foreach_get("value", source_indices)
    finally:
        bm.free()
        attribute = mesh.attributes.get(name)
        if attribute is not None:
            mesh.attributes.remove(attribute)

    mesh.update()
    mesh.normals_split_custom_set(normals[source_indices].tolist())
    mesh.update()


def transform_mesh(mesh, factors):
    if factors == ONE:
        return
    D = scale_matrix(factors)
    sign = math.prod(factors) < 0
    width = max(abs(x) for x in factors)
    nonuniform = (
        max(abs(x) for x in factors) - min(abs(x) for x in factors) > width * 1e-6
    )
    preserve = (mesh.has_custom_normals or sign or nonuniform) and bool(mesh.polygons)
    normals = corner_snapshot(mesh) if preserve else {}
    if not mesh.use_auto_texspace:
        loc = mesh.texspace_location.copy()
        size = mesh.texspace_size.copy()
    mesh.transform(D, shape_keys=True)
    if sign:
        mesh.flip_normals()
    mesh.update()
    if normals:
        N = D.to_3x3().inverted().transposed()
        new_normals = [(0.0, 0.0, 0.0)] * len(mesh.loops)
        for poly in mesh.polygons:
            for i in poly.loop_indices:
                key = (poly.index, mesh.loops[i].vertex_index)
                new_normals[i] = tuple((N @ normals[key]).normalized())
        mesh.normals_split_custom_set(new_normals)
        mesh.update()
    if not mesh.use_auto_texspace:
        mesh.texspace_location = tuple(x * y for x, y in zip(loc, factors))
        mesh.texspace_size = tuple(x * abs(y) for x, y in zip(size, factors))


def apply_area_light(obj, s):
    if s == ONE or obj.type != "LIGHT":
        return
    l = obj.data
    if l.type != "AREA":
        # Point, spot and sun scale is not part of their emitted dimensions.
        return
    assert not l.animation_data, obj.name
    if l.users > 1:
        obj.data = l.copy()
        obj.data.name = l.name[:49].rstrip("_") + "_BakedScale"
        l = obj.data
    x, y = abs(s[0]), abs(s[1])
    old_x = l.size
    old_y = l.size if l.shape in {"DISK", "SQUARE"} else l.size_y
    if abs(x - y) > 1e-8:
        if l.shape == "DISK":
            l.shape = "ELLIPSE"
        elif l.shape == "SQUARE":
            l.shape = "RECTANGLE"
    l.size = old_x * x
    if l.shape in {"RECTANGLE", "ELLIPSE"}:
        l.size_y = old_y * y
    stat["area_sizes_compensated"] += 1


@contextmanager
def evaluation(scene, objs):
    hidden = [o for o in objs if not o.visible_get()]
    if not hidden:
        yield
        return
    view = bpy.context.view_layer
    temp = bpy.data.collections.new("Temporary Scale Evaluation")
    scene.collection.children.link(temp)
    original = []
    for o in hidden:
        original.append((o, o.hide_viewport, o.hide_get(view_layer=view)))
        temp.objects.link(o)
        o.hide_viewport = False
        o.hide_set(False, view_layer=view)
    view.update()
    try:
        yield
    finally:
        for o, global_hide, local_hide in original:
            o.hide_set(local_hide, view_layer=view)
            o.hide_viewport = global_hide
        bpy.data.collections.remove(temp)
        view.update()


def state_sample(scene, objs, masks, frames):
    result = {}
    current, sub = scene.frame_current, scene.frame_subframe
    try:
        for f in frames:
            a = math.floor(f)
            scene.frame_set(a, subframe=f - a)
            dg = bpy.context.evaluated_depsgraph_get()
            state = {}
            for o in objs:
                e = o.evaluated_get(dg)
                M = e.matrix_world.copy()
                vertices = []
                if e.type == "MESH" and len(e.data.vertices):
                    vertices = [
                        M @ e.data.vertices[i].co
                        for i in sorted(
                            {
                                0,
                                len(e.data.vertices) // 3,
                                len(e.data.vertices) // 2,
                                len(e.data.vertices) - 1,
                            }
                        )
                    ]
                scales = tuple(
                    (i, float(e.scale[i]), float(e.delta_scale[i]))
                    for i in sorted(masks[o])
                )
                dims = None
                if o.type == "LIGHT" and o.data.type == "AREA":
                    l = e.data
                    size_y = l.size if l.shape in {"DISK", "SQUARE"} else l.size_y
                    dims = (
                        M.col[0].to_3d().length * l.size,
                        M.col[1].to_3d().length * size_y,
                    )
                state[o] = (M, vertices, scales, dims)
            result[f] = state
    finally:
        scene.frame_set(current, subframe=sub)
    return result


def error_check(pre, post, factors):
    max_xyz = [0.0, None]
    max_transform = [0.0, None]
    for frame, state in pre.items():
        for obj, (M, points, scales, dims) in state.items():
            new, points_after, scales_after, dims_after = post[frame][obj]
            assert scales == scales_after, (obj.name, frame, scales, scales_after)
            err_t = max(
                abs((new @ scale_matrix(factors.get(obj, ONE)))[i][j] - M[i][j])
                for i in range(4)
                for j in range(4)
            )
            if err_t > max_transform[0]:
                max_transform = [err_t, (obj.name, frame)]
            if dims:
                assert max(abs(x - y) for x, y in zip(dims, dims_after)) < 1e-5, (
                    obj.name,
                    frame,
                    dims,
                    dims_after,
                )
            assert len(points) == len(points_after), obj.name
            if points:
                err = max((a - b).length for a, b in zip(points, points_after))
                if err > max_xyz[0]:
                    max_xyz = [err, (obj.name, frame)]
                tolerance = max(0.0001, 5e-7 * max(a.length for a in points))
                assert err <= tolerance, (obj.name, frame, err, tolerance)
            else:
                assert err_t < 1e-4, (obj.name, frame, err_t)
    return {"vertex_error": max_xyz, "transform_error": max_transform}


def hierarchy_plan(objs, local, live_geometry):
    factors = {}
    units = {}
    matrices = {}

    included = set(objs)
    def solve(o):
        if o not in included:
            return ONE
        if o in factors:
            return factors[o]
        basis = (
            scale_matrix(solve(o.parent)) @ o.matrix_parent_inverse
            if o.parent
            else IDENT
        )
        # Keep the evaluation space of live nodes while their parents are rescaled.
        if o in live_geometry:
            factors[o], units[o], matrices[o] = ONE, 1.0, basis
            return ONE
        determinant = basis.to_3x3().determinant()
        assert math.isfinite(determinant) and determinant != 0.0, o.name
        q = math.copysign(abs(determinant) ** (1.0 / 3.0), determinant)
        # Transfer extreme uniform unit conversions through neutral Empty chains.
        if not extreme_scale((q,)) or any(
            abs(basis.col[i].to_3d().length / abs(q) - 1.0) > 1e-5 for i in range(3)
        ):
            q = 1.0
        Q = scale_matrix((1 / q,) * 3)
        units[o] = q
        matrices[o] = basis @ Q
        factors[o] = tuple(q * x for x in local.get(o, ONE))
        return factors[o]

    for o in objs:
        solve(o)
    return factors, units, matrices


def translate_channels(objs, units):
    slots = defaultdict(list)
    for o in objs:
        ad = o.animation_data
        if not ad:
            continue
        if units[o] != 1.0:
            assert not ad.nla_tracks and not ad.drivers, o.name
        if ad.action and ad.action_slot:
            slots[(ad.action, ad.action_slot.handle)].append((o, ad.action_slot))
    for (a, handle), members in slots.items():
        q = units[members[0][0]]
        assert all(units[o] == q for o, slot in members), a.name
        if q == 1.0:
            continue
        slot = members[0][1]
        for ly in a.layers:
            for strip in ly.strips:
                bag = strip.channelbag(slot)
                if not bag:
                    continue
                for f in bag.fcurves:
                    if f.data_path not in {"location", "delta_location"}:
                        continue
                    assert not f.modifiers and not f.sampled_points, (
                        a.name,
                        f.data_path,
                    )
                    for k in f.keyframe_points:
                        point = k.co.y
                        left = k.handle_left.y
                        right = k.handle_right.y
                        k.co.y = point * q
                        k.handle_left.y = left * q
                        k.handle_right.y = right * q
                    f.update()
                    stat["position_curves_unit_converted"] += 1
    for o, q in units.items():
        if q == 1.0:
            continue
        o.location = Vector(o.location) * q
        o.delta_location = Vector(o.delta_location) * q


def near_eq(a, b):
    return all(abs(x - y) <= 1e-7 * max(abs(x), abs(y), 1e-12) for x, y in zip(a, b))


def transform_shared_meshes(objs, factors, mesh_flags):
    plans = defaultdict(lambda: defaultdict(list))
    for o in objs:
        if o.type == "MESH":
            scale = factors[o]
            group = plans[o.data]
            # Transform-identical copies continue to share the same post-bake mesh.
            if scale not in group:
                previous = next((x for x in group if near_eq(x, scale)), None)
                if previous is not None:
                    scale = previous
            group[scale].append(o)
    compiler = None
    for original, groups in plans.items():
        flags = mesh_flags.get(original, set())
        if not flags and set(groups) == {ONE}:
            continue
        inplace = len(groups) == 1 and original.users == sum(map(len, groups.values()))
        for scale, parts in groups.items():
            if not flags and scale == ONE:
                continue
            dest = original if inplace else original.copy()
            if not inplace:
                suffix = hashlib.blake2s(
                    repr(scale).encode(), digest_size=4
                ).hexdigest()
                proposed = original.name[:43].rstrip("_") + "_Scale_" + suffix
                dest.name = proposed
                assert dest.name == proposed, dest.name
                stat["mesh_groups_split_for_different_geometry"] += 1
            maps = []
            if extreme_scale(scale) and dest.uv_layers.get("USDPreviewUV"):
                if compiler is None:
                    compiler = runpy.run_path(str(Path(__file__).resolve().with_name("usd_preview_materials.py")))
                maps = compiler["previous_box_maps"](dest)
            transform_mesh(dest, scale)
            if maps:
                stat["box_uv_regions"] += compiler["refresh_box_maps"](dest, maps)
            for o in parts:
                if o.data != dest:
                    o.data = dest
                if scale != ONE:
                    stat["mesh_geometry_baked"] += 1


def node_snapshot():
    out = {}
    for m in scoped("materials"):
        t = m.node_tree
        if t:
            out[m.name] = (
                tuple((n.name, n.bl_idname, n.label) for n in t.nodes),
                tuple(
                    (
                        l.from_node.name,
                        l.from_socket.identifier,
                        l.to_node.name,
                        l.to_socket.identifier,
                        l.is_muted,
                    )
                    for l in t.links
                ),
            )
    return out


def object_mappings(material):
    if not material.node_tree:
        return
    for node in material.node_tree.nodes:
        if node.type != "MAPPING":
            continue
        links = valid_links(node.inputs["Vector"])
        seen = set()
        while links and links[0].from_node.type == "REROUTE":
            reroute = links[0].from_node
            if reroute in seen:
                links = []
                break
            seen.add(reroute)
            links = valid_links(reroute.inputs[0])
        if links:
            src = links[0]
            if (src.from_node.type == "TEX_COORD" and src.from_socket.name == "Object"
                    and not src.from_node.object and not src.from_node.from_instancer):
                yield node


def mapping_groups(objs, factors):
    # One compensation per shared material, irrespective of mesh variants.
    # Count each affected object once. Break ties by object name.
    groups = defaultdict(lambda: defaultdict(list))
    for obj in sorted(objs, key=lambda o: o.name):
        factor = factors[obj]
        if obj.type != "MESH" or near_eq(factor, ONE):
            continue
        key = tuple(float(f"{v:.6g}") for v in factor)
        for mat in materials_of([obj]):
            groups[mat][key].append(obj)
    for mat, variants in groups.items():
        if not mat.is_editable or not mat.node_tree:
            continue
        representative = max(variants.values(), key=len)[0]
        yield mat, representative, factors[representative]


def extreme_scale(scale):
    return any(abs(v) > 10 or abs(v) < 0.1 for v in scale)


def can_apply_scale(o):
    return (o.type in {"MESH", "EMPTY"} and not o.modifiers and not o.constraints
            and o.is_editable and not o.library and o.instance_type == "NONE")


def mapping_scales(objs, factors):
    changes = {}
    for material, obj, factors_xyz in mapping_groups(objs, factors):
        tree = material.node_tree
        for node in list(object_mappings(material)):
            scale = node.inputs["Scale"]
            links = valid_links(scale)
            if links:
                multiplier = tuple(1 / factor for factor in factors_xyz)
                source_socket = links[0].from_socket
                correction = add_node(tree, "ShaderNodeVectorMath", node, -200, 0)
                correction.operation = "MULTIPLY"
                correction.label = "Mapping Scale Compensation"
                give(tree, correction.inputs[0], source_socket)
                give(tree, correction.inputs[1], multiplier)
                give(tree, scale, correction.outputs["Vector"])
                values = dict(scale_multiplier=multiplier)
            else:
                before = tuple(scale.default_value)
                expected = tuple(value / factor for value, factor in zip(before, factors_xyz))
                scale.default_value = expected
                after = tuple(scale.default_value)
                assert near_eq(expected, after), (material.name, node.name, expected, after)
                values = dict(before=before, after=after)
            changes.setdefault(material.name, []).append(
                dict(node=node.name, object=obj.name, factor=factors_xyz, **values)
            )
    return changes


def apply_static_scale(scene):
    assert bpy.context.mode == "OBJECT"
    included = set(render_objects(scene))
    live_geometry = (wafer_geometry_objects(scene) | modifier_animation_objects(scene)
                     | instance_generators(included))
    live_geometry.update(o for o in included if any(c not in included for c in o.children))
    # Steps 4 and 6 share the same inclusive keep interval [0.1, 10].
    live_geometry.update(o for o in included if not can_apply_scale(o))
    if included <= live_geometry:
        return dict(stat)
    objs, masks, local = check_targets(scene, live_geometry)
    factors, units, matrices = hierarchy_plan(objs, local, live_geometry)
    if not local and all(q == 1.0 for q in units.values()):
        return dict(stat)
    before_uv = {
        o: tuple(x.name for x in o.data.uv_layers) for o in objs if o.type == "MESH"
    }
    signs = action_signatures()
    frames = sorted(
        {
            0,
            scene.frame_start,
            150,
            210,
            211,
            223,
            281,
            395,
            415,
            689,
            915,
            994,
            994.5,
            995,
            1130,
            scene.frame_end,
            1189,
            1214,
            scene.frame_current + scene.frame_subframe,
        }
    )
    with evaluation(scene, objs):
        pre = state_sample(scene, objs, masks, frames)
    transform_shared_meshes(objs, factors, {})
    mapped = mapping_scales(objs, factors)
    before_slots = {
        o: tuple((x.link, x.material) for x in o.material_slots) for o in objs
    }
    compensated_graph = node_snapshot()
    translate_channels(objs, units)
    for o in objs:
        if o.parent:
            o.matrix_parent_inverse = matrices[o]
        if o not in local and units[o] == 1.0:
            continue
        apply_area_light(o, factors[o])
        for i in range(3):
            if o in local and i not in masks[o]:
                o.scale[i] = o.delta_scale[i] = 1.0
        stat["objects_" + o.type.lower()] += 1
        if o.type == "EMPTY" and o in local:
            stat["empty_static_scales_applied"] += 1
    bpy.context.view_layer.update()
    with evaluation(scene, objs):
        post = state_sample(scene, objs, masks, frames)
    errors = error_check(pre, post, factors)
    assert signs == action_signatures(), "Scale animation changed"
    assert compensated_graph == node_snapshot(), "Material nodes or connections changed after Mapping compensation"
    assert all(
        before_slots[o] == tuple((s.link, s.material) for s in o.material_slots)
        for o in objs
    )
    assert all(
        before_uv[o] == tuple(v.name for v in o.data.uv_layers) for o in before_uv
    )
    assert all(
        o.scale[i] == 1.0 and o.delta_scale[i] == 1.0
        for o in objs
        for i in range(3)
        if o in local and i not in masks[o]
    )
    assert all(
        abs(M.col[i].to_3d().length - 1.0) <= 1e-4
        for o, M in matrices.items()
        if o.parent and units[o] != 1.0
        for i in range(3)
    ), "Residual static parent scale"
    report = dict(
        stats=dict(stat),
        mapping=mapped,
        scale_curves=signs[0],
        sampled=len(frames),
        errors=errors,
    )
    print("Static scale check:", report, flush=True)
    return dict(stat)


# USD-safe names and portable material graphs


VALID = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
HAN = re.compile(r"[\u3400-\u9fff]+")
VISIBLE_NAMES = {
    "扩晶组件": "Wafer_Expander",
    "测试晶片": "Test_Wafer",
    "晶片": "Wafer",
    "蓝膜钢圈": "Blue_Tape_Ring",
    "射光": "Masked_Emission",
    "线框": "Wireframe",
    "托盘": "Tray",
    "距离": "Distance",
    "12寸": "Wafer_12in",
    "支架": "Bracket",
    "平面": "Plane",
    "相机": "Camera",
    "光源": "Light",
    "面光": "Area_Light",
}

PINYIN = {
    "上": "Shang",
    "产": "Chan",
    "件": "Jian",
    "伺": "Ci",
    "位": "Wei",
    "体": "Ti",
    "侧": "Ce",
    "光": "Guang",
    "力": "Li",
    "加": "Jia",
    "动": "Dong",
    "升": "Sheng",
    "压": "Ya",
    "双": "Shuang",
    "取": "Qu",
    "变": "Bian",
    "品": "Pin",
    "圆": "Yuan",
    "圈": "Quan",
    "头": "Tou",
    "寸": "Cun",
    "对": "Dui",
    "射": "She",
    "尖": "Jian",
    "工": "Gong",
    "带": "Dai",
    "平": "Ping",
    "店": "Dian",
    "度": "Du",
    "性": "Xing",
    "手": "Shou",
    "托": "Tuo",
    "扩": "Kuo",
    "找": "Zhao",
    "按": "An",
    "掻": "Sao",
    "放": "Fang",
    "料": "Liao",
    "方": "Fang",
    "无": "Wu",
    "晶": "Jing",
    "机": "Ji",
    "构": "Gou",
    "架": "Jia",
    "查": "Cha",
    "栽": "Zai",
    "框": "Kuang",
    "械": "Xie",
    "汽": "Qi",
    "测": "Ce",
    "渐": "Jian",
    "澧": "Li",
    "片": "Pian",
    "盘": "Pan",
    "直": "Zhi",
    "相": "Xiang",
    "着": "Zhe",
    "离": "Li",
    "移": "Yi",
    "立": "Li",
    "线": "Xian",
    "组": "Zu",
    "缘": "Yuan",
    "罩": "Zhao",
    "置": "Zhi",
    "翻": "Fan",
    "膜": "Mo",
    "色": "Se",
    "蓝": "Lan",
    "装": "Zhuang",
    "认": "Ren",
    "试": "Shi",
    "距": "Ju",
    "车": "Che",
    "转": "Zhuan",
    "边": "Bian",
    "遮": "Zhe",
    "配": "Pei",
    "钢": "Gang",
    "锐": "Rui",
    "降": "Jiang",
    "需": "Xu",
    "面": "Mian",
    "默": "Mo",
}


def stable_suffix(value):
    return hashlib.blake2s(value.encode("utf-8"), digest_size=4).hexdigest()


def cooked(value, kind):
    if VALID.fullmatch(value) and len(value) <= 63:
        return value
    s = value
    if any(192 <= ord(c) < 256 for c in s):
        try:
            repair = s.encode("latin1").decode("gbk")
            if HAN.search(repair):
                s = repair
        except UnicodeError:
            pass
    for title, english in VISIBLE_NAMES.items():
        s = s.replace(title, english)
    s = HAN.sub(
        lambda m: "_"
        + "_".join(PINYIN.get(c, f"U{ord(c):04X}") for c in m.group())
        + "_",
        s,
    )
    s = "".join(
        c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)
    )
    s = re.sub(r"[^A-Za-z0-9_]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    if not s:
        s = f"{kind}_{stable_suffix(value)}"
    elif s[0].isdigit():
        s = f"{kind}_{s}"
    if len(s) > 63:
        s = s[:54].rstrip("_") + "_" + stable_suffix(value)
    return s


def unique(base, used, key):
    if base not in used:
        return base
    s = base[:54].rstrip("_") + "_" + stable_suffix(key)
    i = 1
    while s in used:
        suffix = f"_{i:03d}"
        s = base[: 63 - len(suffix)] + suffix
        i += 1
    return s


def rename_group(items, kind, allowed=None):
    objects = [
        item
        for item in items
        if (allowed is None or item in allowed) and getattr(item, "is_editable", True) and not item.is_property_readonly("name")
    ]
    occupied = {item.name for item in items if VALID.fullmatch(item.name)}
    changed = {}
    for item in objects:
        old = item.name
        if VALID.fullmatch(old):
            continue
        final = unique(cooked(old, kind), occupied, old)
        item.name = final
        if item.name != final:
            raise ValueError(f"Name collision {old!r} -> {item.name!r}")
        occupied.add(final)
        changed[old] = final
    return changed


def rename_assets():
    counts = Counter()
    changes = {}
    kinds = {
        "objects": "Object",
        "meshes": "Mesh",
        "materials": "Material",
        "armatures": "Rig",
        "actions": "Action",
        "collections": "Collection",
        "scenes": "Scene",
        "cameras": "Camera",
        "lights": "Light",
        "images": "Image",
        "node_groups": "NodeGroup",
        "worlds": "World",
        "shape_keys": "ShapeKeys",
        "curves": "Curve",
    }
    # Use the same bone spelling across duplicate rigs so unassigned action clips
    # can still be reused when they are assigned to another instance.
    armatures = scoped("armatures")
    names = {b.name for arm in armatures for b in arm.bones}
    occupied = {s for s in names if VALID.fullmatch(s)}
    bone_names = {}
    for old in sorted(names):
        if VALID.fullmatch(old):
            continue
        new = unique(cooked(old, "Bone"), occupied, old)
        occupied.add(new)
        bone_names[old] = new
    for arm in armatures:
        for bone in list(arm.bones):
            new = bone_names.get(bone.name)
            if new:
                bone.name = new
                if bone.name != new:
                    raise ValueError(bone.name)
                counts["bones"] += 1
    for a in scoped("actions"):
        for l in a.layers:
            for strip in l.strips:
                for bag in strip.channelbags:
                    for f in bag.fcurves:
                        orig = f.data_path
                        for old, new in bone_names.items():
                            token = f'pose.bones["{bpy.utils.escape_identifier(old)}"]'
                            if token in f.data_path:
                                f.data_path = f.data_path.replace(
                                    token, f'pose.bones["{new}"]'
                                )
                        if f.data_path != orig:
                            counts["updated_curves"] += 1
    for o in render_objects(bpy.context.scene):
        for vg in o.vertex_groups:
            if vg.name in bone_names:
                vg.name = bone_names[vg.name]
                counts["updated_weights"] += 1
    allowed = scope_ids()
    for name, kind in kinds.items():
        vals = getattr(bpy.data, name, None)
        if vals is None:
            continue
        changed = rename_group(vals, kind, allowed)
        changes[name] = changed
        counts[name] += len(changed)
    for o in render_objects(bpy.context.scene):
        for sub, key, kind in (
            (o.modifiers, "modifiers", "Modifier"),
            (o.vertex_groups, "vertex_groups", "Group"),
        ):
            renamed = rename_group(sub, kind)
            counts[key] += len(renamed)
        if o.animation_data:
            counts["nla_tracks"] += len(
                rename_group(o.animation_data.nla_tracks, "Track")
            )
            for track in o.animation_data.nla_tracks:
                counts["nla_strips"] += len(rename_group(track.strips, "Strip"))
    changes["bone_names"] = bone_names
    print("NAME_RESULT", dict(counts), flush=True)
    return counts, changes


source_names = {
    "TEX_COORD",
    "UVMAP",
    "NEW_GEOMETRY",
    "TANGENT",
    "ATTRIBUTE",
    "VERTEX_COLOR",
}
procedural_types = {
    "TEX_GRADIENT",
    "TEX_NOISE",
    "TEX_VORONOI",
    "TEX_WAVE",
    "TEX_BRICK",
    "TEX_CHECKER",
    "TEX_MAGIC",
    "TEX_WHITE_NOISE",
    "TEX_GABOR",
    "TEX_MUSGRAVE",
}
supported_images = {"TEX_IMAGE", "TEX_ENVIRONMENT"}


def valid_links(socket):
    return [l for l in socket.links if l.is_valid and not l.is_muted]


def live_nodes(tree):
    roots = [n for n in tree.nodes if n.type in {"OUTPUT_MATERIAL", "GROUP_OUTPUT"}]
    seen = set(roots)
    while roots:
        node = roots.pop()
        for sock in node.inputs:
            for l in valid_links(sock):
                if l.from_node not in seen:
                    roots.append(l.from_node)
                    seen.add(l.from_node)
    return seen


def sources(socket, contexts, seen):
    key = (socket.as_pointer(), tuple(n.as_pointer() for _, n in contexts))
    if key in seen:
        return []
    seen = seen | {key}
    out = []
    for l in valid_links(socket):
        n = l.from_node
        sock = l.from_socket
        if n.mute:
            direct = [
                il.from_socket
                for il in n.internal_links
                if il.to_socket == sock and not il.from_socket.is_output
            ]
            for x in direct:
                out += sources(x, contexts, seen)
            continue
        if n.type in source_names:
            row = {"kind": sock.name.upper().replace(" ", "_")}
            if n.type == "TEX_COORD" and sock.name == "Object" and n.object:
                row["object"] = n.object.name
            if n.type == "UVMAP":
                row = {"kind": "UV"}
                if n.uv_map:
                    row["uv_map"] = n.uv_map
            if n.type in {"ATTRIBUTE", "VERTEX_COLOR"}:
                row = {
                    "kind": n.type,
                    "name": getattr(n, "attribute_name", getattr(n, "layer_name", "")),
                }
            out.append(row)
        elif n.type == "GROUP_INPUT" and contexts:
            _, group = contexts[-1]
            ext = next(
                (s for s in group.inputs if s.identifier == sock.identifier), None
            )
            if ext:
                out += sources(ext, contexts[:-1], seen)
        elif n.type == "GROUP" and n.node_tree:
            output = next(
                (
                    end
                    for end in n.node_tree.nodes
                    if end.type == "GROUP_OUTPUT" and end.is_active_output
                ),
                None,
            )
            if output:
                child = next(
                    (x for x in output.inputs if x.identifier == sock.identifier), None
                )
                if child:
                    out += sources(child, [*contexts, (n.node_tree, n)], seen)
        elif n.type == "MAPPING":
            out += sources(n.inputs["Vector"], contexts, seen)
        elif n.type == "REROUTE":
            out += sources(n.inputs[0], contexts, seen)
        else:
            for x in n.inputs:
                if x.enabled and valid_links(x):
                    out += sources(x, contexts, seen)
    return list({json.dumps(row, sort_keys=True): row for row in out}.values())


def projection_entries(tree, contexts=()):
    entries = []
    used = live_nodes(tree)
    for n in tree.nodes:
        if n not in used or n.mute:
            continue
        address = [*(group.name for _, group in contexts), n.name]
        if n.type == "GROUP" and n.node_tree:
            if n.node_tree not in [g for g, _ in contexts]:
                entries += projection_entries(
                    n.node_tree, [*contexts, (n.node_tree, n)]
                )
        if n.type not in supported_images | procedural_types:
            continue
        vector = n.inputs.get("Vector")
        if not vector:
            continue
        linked = bool(valid_links(vector))
        if linked:
            coords = sources(vector, contexts, set()) or [{"kind": "CUSTOM_VECTOR"}]
        else:
            implicit = (
                "UV"
                if n.type == "TEX_IMAGE"
                else "GENERATED"
                if n.type in procedural_types
                else "ENVIRONMENT"
            )
            coords = [{"kind": implicit}]
        projection = getattr(n, "projection", "PROCEDURAL")
        if projection == "FLAT" and all(x["kind"] == "UV" for x in coords):
            continue
        entry = {
            "node_path": address,
            "node_type": n.bl_idname,
            "projection": projection,
            "coordinates": coords,
        }
        if linked:
            entry["vector_input_from"] = [
                {
                    "node_path": [*address[:-1], link.from_node.name],
                    "output": link.from_socket.name,
                }
                for link in valid_links(vector)
            ]
        if n.type == "TEX_IMAGE" and projection == "BOX":
            entry["blend"] = round(float(n.projection_blend), 7)
        if n.type in supported_images and n.image:
            p = n.image.filepath or n.image.name
            entry["texture_file"] = p.replace("\\", "/").rsplit("/", 1)[-1]
            entry["image"] = n.image.name
        if n.type == "TEX_GRADIENT":
            entry["gradient"] = n.gradient_type
            if n.gradient_type == "SPHERICAL" and linked:
                entry["replacement"] = "spherical_gradient_math"
        entries.append(entry)
    return entries


def add_node(tree, kind, old, dx=0, dy=0):
    n = tree.nodes.new(kind)
    n.parent = old.parent
    n.location = (old.location.x + dx, old.location.y + dy)
    return n


def give(tree, dest, value):
    if isinstance(value, bpy.types.NodeSocket):
        tree.links.new(value, dest)
    else:
        dest.default_value = value


def fetch(sock):
    links = valid_links(sock)
    return links[0].from_socket if links else sock.default_value


def math_at(tree, old, operator, args, dx=0, dy=0):
    n = add_node(tree, "ShaderNodeMath", old, dx, dy)
    n.operation = operator
    for i, arg in enumerate(args):
        give(tree, n.inputs[i], arg)
    return n.outputs[0]


def bypass_bevel(t, n):
    input_sock = n.inputs["Normal"]
    active = valid_links(input_sock)
    targets = [(l.to_socket, l.is_muted) for l in n.outputs[0].links]
    ordinary_normal_targets = {
        "BSDF_PRINCIPLED",
        "BUMP",
        "BSDF_DIFFUSE",
        "BSDF_GLOSSY",
        "BSDF_GLASS",
        "BSDF_REFRACTION",
    }
    geo = None
    for dest, mute in targets:
        if active:
            t.links.new(active[0].from_socket, dest).is_muted = mute
        elif dest.name != "Normal" or dest.node.type not in ordinary_normal_targets:
            if geo is None:
                geo = add_node(t, "ShaderNodeNewGeometry", n)
            t.links.new(geo.outputs["Normal"], dest).is_muted = mute
    t.nodes.remove(n)
    stat["bevel_nodes"] += 1
    stat["bevel_normal_links_preserved"] += len(targets) if active else 0


def drop_isolated(t):
    keep_types = {"OUTPUT_MATERIAL", "OUTPUT_WORLD", "GROUP_INPUT", "GROUP_OUTPUT"}
    changed = True
    while changed:
        removed = []
        for n in t.nodes:
            if n.type in keep_types:
                continue
            if n.type == "FRAME" and any(x.parent == n for x in t.nodes):
                continue
            if any(s.is_linked for s in (*n.inputs, *n.outputs)):
                continue
            removed.append(n)
        for n in removed:
            t.nodes.remove(n)
        stat["isolated_nodes"] += len(removed)
        changed = bool(removed)


def mask_emission(t, n):
    sources = [valid_links(i) for i in n.inputs[:3]]
    if not all(sources) or not n.outputs[0].is_linked:
        return
    a, b = [links[0].from_node for links in sources[1:]]
    modes = (a.type, b.type)
    if set(modes) != {"BSDF_TRANSPARENT", "EMISSION"}:
        return
    trans, emit = (a, b) if a.type == "BSDF_TRANSPARENT" else (b, a)
    if trans.inputs["Color"].is_linked or any(
        x < 0.999 for x in trans.inputs["Color"].default_value[:3]
    ):
        return
    fac = sources[0][0].from_socket
    if trans == b:
        fac = math_at(t, n, "SUBTRACT", (1.0, fac), -200, 140)
    p = add_node(t, "ShaderNodeBsdfPrincipled", n)
    p.inputs["Base Color"].default_value = (0, 0, 0, 1)
    p.inputs["Specular IOR Level"].default_value = 0
    give(t, p.inputs["Alpha"], fac)
    give(t, p.inputs["Emission Color"], fetch(emit.inputs["Color"]))
    give(t, p.inputs["Emission Strength"], fetch(emit.inputs["Strength"]))
    for l in list(n.outputs[0].links):
        t.links.new(p.outputs[0], l.to_socket).is_muted = l.is_muted
    t.nodes.remove(n)
    for s in (a, b):
        if not any(o.is_linked for o in s.outputs):
            t.nodes.remove(s)
    stat["emission_masks"] += 1


def additional_names(kind, items):
    return rename_group(items, kind)


def do_names():
    counts, changes = rename_assets()
    stat.update({"renamed_" + k: v for k, v in counts.items()})
    for item in scoped("shape_keys"):
        ad = item.animation_data
        mapped = additional_names("Shape", item.key_blocks)
        stat["renamed_shape_key_blocks"] += len(mapped)
        actions = []
        if ad:
            if ad.action:
                actions.append(ad.action)
            actions += [
                strip.action
                for track in ad.nla_tracks
                for strip in track.strips
                if strip.action
            ]
        for action in set(actions):
            for ly in action.layers:
                for strip in ly.strips:
                    for bag in strip.channelbags:
                        for curve in bag.fcurves:
                            for old, new in mapped.items():
                                before = (
                                    'key_blocks["'
                                    + bpy.utils.escape_identifier(old)
                                    + '"]'
                                )
                                after = (
                                    'key_blocks["'
                                    + bpy.utils.escape_identifier(new)
                                    + '"]'
                                )
                                if before in curve.data_path:
                                    curve.data_path = curve.data_path.replace(
                                        before, after
                                    )
    for o in render_objects(bpy.context.scene):
        stat["renamed_constraints"] += len(
            additional_names("Constraint", o.constraints)
        )
    for scene in [bpy.context.scene]:
        stat["renamed_view_layers"] += len(
            additional_names("ViewLayer", [bpy.context.view_layer])
        )
    return changes


def shader_trees(mats):
    found = set()

    def walk(t):
        if t is None or t in found:
            return
        found.add(t)
        for n in t.nodes:
            if n.type == "GROUP":
                walk(n.node_tree)

    for m in mats:
        walk(m.node_tree)
    return found


def normalize_materials():
    do_names()
    clean_material_nodes(scoped("materials"), convert_emission=True)


def clean_material_nodes(mats, *, convert_emission=False):
    for tree in shader_trees(m for m in mats if m.is_editable):
        if not tree.is_editable:
            continue
        for n in list(tree.nodes):
            if n.type == "BEVEL":
                bypass_bevel(tree, n)
        # Converting transparent emission masks belongs to step 5 only.
        if convert_emission and not tree.animation_data:
            for n in list(tree.nodes):
                if n.type == "MIX_SHADER":
                    mask_emission(tree, n)
        drop_isolated(tree)


# Motion classification and animation-derived limits


def has_motion(o):
    a = o.animation_data
    return bool(
        o.constraints
        or a
        and (a.action or a.drivers or any(not t.mute for t in a.nla_tracks))
    )


def reduce_profile(times, values, tolerance):
    keep = {0, len(values) - 1, int(np.argmin(values)), int(np.argmax(values))}
    ordered = sorted(keep)
    queue = list(zip(ordered, ordered[1:]))
    while queue:
        a, b = queue.pop()
        if b <= a + 1:
            continue
        t = (times[a + 1 : b] - times[a]) / (times[b] - times[a])
        diff = np.abs(values[a + 1 : b] - (values[a] + t * (values[b] - values[a])))
        i = int(np.argmax(diff))
        if diff[i] > tolerance:
            mid = a + 1 + i
            keep.add(mid)
            queue.extend(((a, mid), (mid, b)))
    return [[float(times[i]), float(round(values[i], 10))] for i in sorted(keep)]


def axis_signed(v):
    k = int(np.argmax(np.abs(v)))
    return v if v[k] >= 0 else -v


def analyze(ref, frames, samples, meters):
    pos = samples[:, :3, 3]
    m = samples[:, :3, :3]
    m0 = m[ref]
    p0 = pos[ref]
    # A pure joint must keep its linear stretch fixed throughout the motion.
    rotation = m @ np.linalg.inv(m0)
    if np.max(np.abs(np.swapaxes(rotation, 1, 2) @ rotation - np.eye(3))) > 1e-4:
        return None, "changing scale or shear"
    if np.max(np.abs(np.linalg.det(rotation) - 1.0)) > 1e-4:
        return None, "handedness change"
    vec = (pos - p0) * meters
    max_dist = np.max(np.linalg.norm(vec, axis=1))
    rot_error = float(np.max(np.abs(rotation - np.eye(3))))
    if rot_error < 1e-4:
        if max_dist < 1e-5:
            return None, "no measurable motion"
        _, _, basis = np.linalg.svd(vec, full_matrices=False)
        axis = axis_signed(basis[0])
        distance = vec @ axis
        residual = np.linalg.norm(vec - distance[:, None] * axis, axis=1)
        peak = float(np.max(residual))
        if peak > max(1e-5, 1e-3 * max_dist):
            return None, f"translation uses more than one axis ({peak:.6g} m)"
        return dict(
            type="prismatic",
            axis_parent=list(axis),
            anchor_parent=list(p0),
            limits=[float(distance.min()), float(distance.max())],
            units="meters",
            fit_error=peak,
            profile=reduce_profile(frames, distance, 5e-6),
        ), None
    _, _, basis = np.linalg.svd(
        (rotation - np.eye(3)).reshape(-1, 3), full_matrices=False
    )
    axis = axis_signed(basis[-1])
    if np.max(np.linalg.norm(rotation @ axis - axis, axis=1)) > 1e-4:
        return None, "rotation axis moved"
    # A pivot shared by this set of poses must solve (I - R) p = t - R t0.
    A = (np.eye(3) - rotation).reshape(-1, 3)
    rhs = (pos - np.einsum("tij,j->ti", rotation, p0)).reshape(-1)
    pivot = np.linalg.lstsq(
        np.vstack((A, axis)), np.r_[rhs, np.dot(axis, p0)], rcond=1e-6
    )[0]
    err = np.linalg.norm((A @ pivot - rhs).reshape(-1, 3), axis=1)
    peak = float(np.max(err) * meters)
    if peak > max(1e-5, 1e-3 * max_dist):
        return None, f"the pivot translates ({peak:.6g} m)"
    sin = (
        0.5
        * np.stack(
            (
                rotation[:, 2, 1] - rotation[:, 1, 2],
                rotation[:, 0, 2] - rotation[:, 2, 0],
                rotation[:, 1, 0] - rotation[:, 0, 1],
            ),
            axis=1,
        )
        @ axis
    )
    cos = 0.5 * (np.trace(rotation, axis1=1, axis2=2) - 1.0)
    angle = np.rad2deg(np.unwrap(np.arctan2(sin, cos)))
    angle -= angle[ref]
    return dict(
        type="revolute",
        axis_parent=list(axis),
        anchor_parent=list(pivot),
        limits=[float(angle.min()), float(angle.max())],
        units="degrees",
        fit_error=peak,
        profile=reduce_profile(frames, angle, 0.02),
    ), None


def key_times(objects, start, end):
    extra = set()
    for o in objects:
        ad = o.animation_data
        if not ad or not ad.action or not ad.action_slot:
            continue
        for layer in ad.action.layers:
            for strip in layer.strips:
                bag = strip.channelbag(ad.action_slot)
                if not bag:
                    continue
                for f in bag.fcurves:
                    if f.data_path not in {
                        "location",
                        "rotation_quaternion",
                        "rotation_euler",
                        "rotation_axis_angle",
                        "scale",
                        "delta_location",
                        "delta_scale",
                    }:
                        continue
                    points = list(f.keyframe_points)
                    extra.update(
                        float(x.co.x) for x in points if start <= x.co.x <= end
                    )
                    for k1, k2 in zip(points, points[1:]):
                        if k1.interpolation != "BEZIER":
                            continue
                        P = np.array(
                            [k1.co, k1.handle_right, k2.handle_left, k2.co], dtype=float
                        )
                        p0, p1, p2, p3 = P[:, 1]
                        coeff = [
                            -p0 + 3 * p1 - 3 * p2 + p3,
                            2 * (p0 - 2 * p1 + p2),
                            p1 - p0,
                        ]
                        for t in np.roots(coeff):
                            if abs(np.imag(t)) > 1e-7:
                                continue
                            t = float(np.real(t))
                            if 0 < t < 1:
                                x = float(
                                    np.array(
                                        [
                                            (1 - t) ** 3,
                                            3 * t * (1 - t) ** 2,
                                            3 * t * t * (1 - t),
                                            t**3,
                                        ]
                                    )
                                    @ P[:, 0]
                                )
                                if start <= x <= end:
                                    extra.add(x)
    return extra


def scan_joint_motion(scene):
    objects = {obj.name: obj for obj in render_objects(scene)}
    candidates = [
        obj for obj in render_objects(scene)
        if obj.is_editable
        and obj.type == "EMPTY"
        and obj.parent is not None and obj.parent.name in objects
        and obj.parent_type == "OBJECT"
        and not obj.hide_render
        and has_motion(obj)
    ]
    if not candidates:
        return {}

    initial = scene.frame_current_final
    try:
        frames = np.array(
            sorted(
                set(np.arange(scene.frame_start, scene.frame_end + 0.1, 0.5))
                | key_times(candidates, scene.frame_start, scene.frame_end)
            ),
            dtype=float,
        )
        tracks = {obj: np.empty((len(frames), 4, 4), np.float64) for obj in candidates}
        for i, frame in enumerate(frames):
            base = math.floor(frame)
            scene.frame_set(base, subframe=float(frame - base))
            depsgraph = bpy.context.evaluated_depsgraph_get()
            for obj, track in tracks.items():
                parent = obj.parent.evaluated_get(depsgraph).matrix_world
                track[i] = parent.inverted_safe() @ obj.evaluated_get(depsgraph).matrix_world
            if i % 600 == 0:
                print("SAMPLED", i, len(frames), len(tracks), flush=True)

        meters = (
            scene.unit_settings.scale_length
            if scene.unit_settings.system != "NONE"
            else 1.0
        )
        joints = {}
        for obj, track in tracks.items():
            rest = track[0]
            basis = rest[:3, :3]
            if not np.isfinite(track).all() or np.linalg.det(basis) <= 0 or np.max(np.abs(basis.T @ basis - np.eye(3))) > 1e-4:
                continue
            joint, _ = analyze(0, frames, track, meters)
            if joint is None:
                continue
            joints[obj.name] = dict(
                version=2,
                object=obj.name,
                parent=obj.parent.name,
                ref_frame=scene.frame_start,
                blender_meters_per_unit=meters,
                rest_matrix_parent=rest.tolist(),
                frames_per_second=scene.render.fps / scene.render.fps_base,
                **joint,
            )
        for name, tag in joints.items():
            ancestors = []
            parent = objects[name].parent
            is_bone = name.startswith(("MOTION ", "MOTION_"))
            while parent and parent.name in objects:
                ancestors.append(parent.name)
                if is_bone and not parent.name.startswith(("MOTION ", "MOTION_")) and parent.name not in joints:
                    break
                parent = parent.parent
            root = ancestors[-1]
            tag["articulation_root"] = root
            tag["body0"] = next((ancestor for ancestor in ancestors if ancestor in joints), root)
        return joints
    finally:
        set_frame(scene, initial)


# Step handlers and interactive checkpoints


def wafer_geometry_objects(scene):
    names = {"测试晶片", "测试晶片.001", "Test_Wafer", "Test_Wafer_001"}
    return {
        o
        for o in render_objects(scene)
        if o.name in names and any(m.type == "NODES" for m in o.modifiers)
    }


def prepare_mechanical_motion(scene, state):
    assert bpy.context.mode == "OBJECT", "请在物体模式运行"
    rigs, bindings = bind_rig(scene)
    clamps = patch_scale(scene)
    if not rigs:
        return (
            f"原有 Xform 动画已保留，修正 {clamps.get('zero_keys', 0)} 个零缩放关键帧。"
        )
    set_frame(scene, scene.frame_current_final)
    with evaluate_members(
        scene, [*rigs.values(), *(bpy.data.objects[n] for n in bindings)]
    ):
        cache = capture(scene, rigs, bindings, wafer_geometry_objects(scene))
    stats = apply_rig_motion(scene, rigs, bindings, cache)
    state["motion_cache"] = cache
    return f"处理 {stats.get('rigs', 0)} 套机械骨架，生成 {stats.get('empties', 0)} 个运动空物体。"


def modifier_animation_objects(scene):
    protected = set()
    pending = [(bpy.context.view_layer.layer_collection, False)]
    while pending:
        branch, inherited = pending.pop()
        if branch.exclude or branch.collection.hide_render:
            continue
        keep = inherited or branch.collection.name.endswith("_Modifier_Animation")
        if keep:
            protected.update(o for o in branch.collection.objects if not o.hide_render)
        pending.extend((c,keep) for c in branch.children)
    return protected


def prepare_geometry(scene, state):
    preserved_modifiers = wafer_geometry_objects(scene) | modifier_animation_objects(scene)
    cache = state.pop("motion_cache", None)
    if cache is None:
        if any(o.type == "ARMATURE" for o in render_objects(scene)):
            raise ValueError("请先完成机械动画转换")
        cache = {"bindings": {}, "checks": {}}
    names = {o.name for o in render_objects(scene)}
    cache = dict(cache, bindings={n:v for n,v in cache["bindings"].items() if n in names},
                 checks={f:{n:v for n,v in checks.items() if n in names}
                         for f,checks in cache["checks"].items()})
    targets = [o for o in render_objects(scene) if o.modifiers and o not in preserved_modifiers]
    with evaluate_members(scene, targets):
        instances = instance_generators(targets)
        preserved_modifiers.update(instances)
        if instances:
            print("保留实例生成器", sorted(o.name for o in instances), flush=True)
        stats = apply_geometry(scene, preserved_modifiers)
    with evaluate_members(scene, [bpy.data.objects[n] for n in cache["bindings"]]):
        error = verify(scene, cache, preserved_modifiers)
    print("Geometry check:", error, flush=True)
    for name, (distance, object_frame) in error.items():
        if distance > 0.0001:
            raise ValueError(f"运动采样偏差过大 {name} {object_frame}: {distance:g}")
    change_empty_parents()
    removed = remove_leaf_empties(scene)
    return f"应用 {stats.get('direct_apply', 0)} 个普通修改器，保留 {len(instances)} 个实例生成器，清理 {removed} 个空物体。"


def remove_leaf_empties(scene):
    candidates = {
        obj
        for obj in render_objects(scene)
        if obj.type == "EMPTY"
        and obj.animation_data is None
        and not obj.constraints
        and obj.instance_type == "NONE"
        and not obj.use_fake_user
        # Keep strong references beyond the object's collection links.
        and obj.users <= len(obj.users_collection)
    }
    if not candidates:
        return 0

    users = bpy.data.user_map(subset=candidates)
    references = {}
    for obj in candidates:
        memberships = set(obj.users_collection)
        # Scene users include master-collection and view-layer bookkeeping.
        references[obj] = {
            user
            for user in users.get(obj, ())
            if not isinstance(user, bpy.types.Scene) and user not in memberships
        }

    doomed = set()
    while True:
        removable = {
            obj
            for obj in candidates - doomed
            if references[obj] <= doomed and all(child in doomed for child in obj.children)
        }
        if not removable:
            break
        doomed.update(removable)
    if doomed:
        bpy.data.batch_remove(ids=tuple(doomed))
    return len(doomed)


def prepare_static_scale(scene, state):
    stat.clear()
    counts = apply_static_scale(scene)
    return f"应用 {counts.get('mesh_geometry_baked', 0)} 个网格对象的静态缩放，更新 {counts.get('box_uv_regions', 0)} 个方盒 UV 区域，保留缩放动画。"


def prepare_materials(scene, state):
    stat.clear()
    details.clear()
    normalize_materials()
    return f"处理 {stat['emission_masks']} 个透明发光遮罩，旁路 {stat['bevel_nodes']} 个倒角节点，清理 {stat['isolated_nodes']} 个孤立节点。"


def clear_preparation_tags(scene):
    removed = 0
    targets = (
        (render_objects(scene), ("joint", "joint_chain", "motion", "static_xform")),
        (scoped("materials"), ("projection", "normal", "bump")),
    )
    for datablocks, categories in targets:
        legacy = {f"simready_{category}" for category in categories}
        legacy.update(f"userProperties:simready_{category}" for category in categories)
        prefixes = tuple(f"{SIMREADY_NAMESPACE}{category}:" for category in categories)
        for datablock in datablocks:
            if not datablock.is_editable:
                continue
            for key in list(datablock.keys()):
                if key in legacy or key.startswith(prefixes):
                    del datablock[key]
                    removed += 1
    return removed


def write_simready_properties(datablock, category, fields):
    # Explicit namespaces survive the USD exporter as independent attributes.
    prefix = f"{SIMREADY_NAMESPACE}{category}:"
    legacy = f"simready_{category}"
    properties = {
        prefix + key: (
            json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            if isinstance(value, list) and value and isinstance(value[0], list)
            else value
        )
        for key, value in fields.items()
        if value is not None
    }
    for key in list(datablock.keys()):
        if key == legacy or (key.startswith(prefix) and key not in properties):
            del datablock[key]
    for key, value in properties.items():
        datablock[key] = value


def material_normal_entries(tree, groups=()):
    for node in live_nodes(tree):
        if node.mute:
            continue
        if node.type == "GROUP" and node.node_tree and node.node_tree != tree:
            yield from material_normal_entries(node.node_tree, (*groups, node.name))
        elif node.type == "NORMAL_MAP" and node.space == "OBJECT":
            strength = node.inputs["Strength"]
            entry = {
                "node_name": node.name,
                "node_path": " / ".join((*groups, node.name)),
                "space": node.space,
                "convention": node.convention,
            }
            if not valid_links(strength):
                entry["strength"] = float(strength.default_value)
            yield "normal", entry
        elif node.type == "BUMP" and valid_links(node.inputs["Height"]):
            entry = {
                "node_name": node.name,
                "node_path": " / ".join((*groups, node.name)),
            }
            width = node.inputs.get("Filter Width")
            if width is not None and not valid_links(width):
                entry["filter_width"] = float(width.default_value)
            yield "bump", entry


def tag_projections(scene, state):
    count = 0
    normal_counts = Counter()
    for mat in scoped("materials"):
        if not mat.is_editable:
            continue
        entries = projection_entries(mat.node_tree) if mat.node_tree else []
        fields = {"version": 1} if entries else {}
        for index, entry in enumerate(entries, 1):
            prefix = f"tex_{index:03d}:"
            for key in (
                "node_type", "projection", "blend", "texture_file",
                "image", "gradient", "replacement",
            ):
                if key in entry:
                    fields[prefix + key] = entry[key]
            fields[prefix + "node_name"] = entry["node_path"][-1]
            fields[prefix + "node_path"] = " / ".join(entry["node_path"])
            for number, coord in enumerate(entry["coordinates"], 1):
                for key, value in coord.items():
                    fields[f"{prefix}coord_{number:02d}:{key}"] = value
            for number, link in enumerate(entry.get("vector_input_from", ()), 1):
                fields[f"{prefix}link_{number:02d}:node_path"] = " / ".join(link["node_path"])
                fields[f"{prefix}link_{number:02d}:output"] = link["output"]
        write_simready_properties(mat, "projection", fields)
        count += bool(entries)
        normals = defaultdict(list)
        if mat.node_tree:
            for category, entry in material_normal_entries(mat.node_tree):
                normals[category].append(entry)
        for category in ("normal", "bump"):
            entries = sorted(normals[category], key=lambda entry: entry["node_path"])
            fields = {"version": 1} if entries else {}
            for index, entry in enumerate(entries, 1):
                fields.update({f"map_{index:03d}:{key}": value for key, value in entry.items()})
            write_simready_properties(mat, category, fields)
            normal_counts[category] += len(entries)
    return (
        f"已为 {count} 个材质记录投射，记录 {normal_counts['normal']} 个物体空间法线、"
        f"{normal_counts['bump']} 个凹凸节点。"
    )


def has_static_object_transform(obj):
    if obj.parent is None or obj.parent_type != "OBJECT" or obj.constraints or obj.rigid_body:
        return False
    animation = obj.animation_data
    if not animation:
        return True
    if any(not track.mute and track.strips for track in animation.nla_tracks):
        return False
    if any(curve.data_path in TRANSFORM_PATHS for curve in animation.drivers):
        return False
    if animation.action and animation.action_slot:
        for layer in animation.action.layers:
            for strip in layer.strips:
                bag = strip.channelbag(animation.action_slot)
                if bag and any(curve.data_path in TRANSFORM_PATHS for curve in bag.fcurves):
                    return False
    return True


def correct_exported_static_transforms(export_context):
    """Repair static child transforms on the actual exported hierarchy, without tags."""
    from pxr import Gf, Usd, UsdGeom

    stage = export_context.get_stage()
    # Includes the object and its data on the same prim when Merge Parent Xform is on.
    objects = {}
    for path, ids in export_context.get_prim_map().items():
        sources = [item.original for item in ids if isinstance(item, bpy.types.Object)]
        if len(sources) == 1:
            objects[path] = sources[0]

    # The exporter samples a static child once. The depsgraph at on_export may
    # already be on the LAST frame, where the parent has returned to full size.
    first = Usd.TimeCode.EarliestTime()
    cache = UsdGeom.XformCache(first)
    repairs = []
    for path, source in objects.items():
        parent = source.parent
        if parent is None or objects.get(path.GetParentPath()) != parent:
            continue
        if source.type in {'CAMERA', 'LIGHT'} or not has_static_object_transform(source):
            continue
        prim = stage.GetPrimAtPath(path)
        if not prim or prim.IsInstanceProxy() or prim.IsInPrototype():
            continue
        xf = UsdGeom.Xformable(prim)
        if not xf or xf.GetResetXformStack() or xf.TransformMightBeTimeVarying():
            continue
        parent_world = cache.GetLocalToWorldTransform(prim.GetParent())
        if min(parent_world.GetRow3(i).GetLength() for i in range(3)) > EPS * 1.01:
            continue

        # No inverse of the near-singular world matrix. USD uses row vectors.
        stable = source.matrix_parent_inverse @ source.matrix_basis
        matrix = Gf.Matrix4d(*flatten(stable.transposed()))
        if not Gf.IsClose(xf.GetLocalTransformation(first), matrix, 1e-5):
            repairs.append((xf, matrix))

    # Finish reading the hierarchy before changing anything cached above.
    for xf, matrix in repairs:
        xf.MakeMatrixXform().Set(matrix)
    print(f"USD local transforms corrected: {len(repairs)}", flush=True)
    return len(repairs)


def record_world_environment(export_context):
    """Keep the source image available when Blender cannot translate a World group."""
    import os
    import hashlib
    world = export_context.get_depsgraph().scene.world
    if not world or not world.node_tree:
        return
    images, seen = set(), set()

    def trace(socket, parents=()):
        for link in socket.links:
            if not link.is_valid or link.is_muted:
                continue
            node, out = link.from_node, link.from_socket
            key = (out.as_pointer(), tuple(p.as_pointer() for p in parents))
            if key in seen:
                continue
            seen.add(key)
            if node.mute:
                for route in node.internal_links:
                    if route.to_socket == out:
                        trace(route.from_socket, parents)
            elif node.type == 'TEX_ENVIRONMENT' and node.image:
                images.add((node.image, node.projection))
            elif node.type == 'GROUP' and node.node_tree:
                for child in node.node_tree.nodes:
                    if child.type == 'GROUP_OUTPUT' and child.is_active_output:
                        for i in child.inputs:
                            if i.identifier == out.identifier:
                                trace(i, parents + (node,))
            elif node.type == 'GROUP_INPUT' and parents:
                for i in parents[-1].inputs:
                    if i.identifier == out.identifier:
                        trace(i, parents[:-1])
            else:
                for i in node.inputs:
                    if i.enabled and i.is_linked:
                        trace(i, parents)

    for node in world.node_tree.nodes:
        if node.type == 'OUTPUT_WORLD' and node.is_active_output:
            trace(node.inputs['Surface'])
    if not images:
        return
    if len(images) != 1:
        print('USD World: multiple environment images, skipping automatic selection.')
        return
    image, projection = images.pop()
    if image.source != 'FILE' or projection != 'EQUIRECTANGULAR':
        print('USD World: expected a static latitude-longitude image.')
        return
    layer = export_context.get_stage().GetRootLayer()
    folder = Path(layer.realPath).parent
    path = Path(bpy.path.abspath(image.filepath, library=image.library))
    if image.packed_file:
        data = image.packed_file.data
        digest = hashlib.sha256(data).hexdigest()[:16]
        path = folder / 'textures' / ('world_' + digest + path.suffix.lower())
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open('xb') as file:
                file.write(data)
        elif path.read_bytes() != data:
            raise ValueError(f'Packed HDR filename conflict: {path}')
    if not path.is_file():
        print(f'USD World: missing environment image {path}')
        return
    try:
        asset = Path(os.path.relpath(path, folder)).as_posix()
    except ValueError:  # different Windows drives
        asset = path.as_posix()
    layer.customLayerData = dict(layer.customLayerData, blenderWorldEnvironment=asset)
    print(f'USD World: {asset}', flush=True)


def export_preview_normal_strength(stage):
    """Preserve the Blender setting and encode tangent strength in USD texture decoding."""
    from pxr import Gf, Sdf, UsdShade
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        name = prim.GetAttribute('userProperties:blender:data_name').Get() or prim.GetName()
        mat = bpy.data.materials.get(name)
        if not mat or not mat.node_tree:
            continue
        nodes = [n for n in live_nodes(mat.node_tree) if n.type == 'BSDF_PRINCIPLED']
        if len(nodes) != 1:
            continue
        links = valid_links(nodes[0].inputs['Normal'])
        if not links or links[0].from_node.type != 'NORMAL_MAP':
            continue
        nm = links[0].from_node
        if nm.space != 'TANGENT' or nm.inputs['Strength'].is_linked or nm.mute:
            continue
        shader = UsdShade.Material(prim).ComputeSurfaceSource()[0]
        if not shader or shader.GetIdAttr().Get() != 'UsdPreviewSurface':
            continue
        port = shader.GetInput('normal')
        src = port.GetConnectedSource() if port else None
        if not src:
            continue
        tex = UsdShade.Shader(src[0].GetPrim())
        if not tex or tex.GetIdAttr().Get() != 'UsdUVTexture':
            continue
        strength = float(nm.inputs['Strength'].default_value)
        prefix = SIMREADY_NAMESPACE + 'preview_normal:'
        prim.CreateAttribute(prefix+'strength', Sdf.ValueTypeNames.Float).Set(strength)
        prim.CreateAttribute(prefix+'space', Sdf.ValueTypeNames.Token).Set(nm.space)
        if any(i.GetBaseName() != 'normal' and i.GetConnectedSource() and
               i.GetConnectedSource()[0].GetPrim() == tex.GetPrim() for i in shader.GetInputs()):
            continue
        scale, bias = tex.GetInput('scale'), tex.GetInput('bias')
        if not scale and not bias:
            # Blender may omit the RGB-to-signed decode on sRGB inputs.
            scale = tex.CreateInput('scale', Sdf.ValueTypeNames.Float4)
            bias = tex.CreateInput('bias', Sdf.ValueTypeNames.Float4)
            scale.Set(Gf.Vec4f(2))
            bias.Set(Gf.Vec4f(-1))
        if not scale or not bias or scale.Get() is None or bias.Get() is None:
            continue
        # Interpolate decoded XYZ toward the flat normal (0,0,1).
        a, b = scale.Get(), bias.Get()
        scale.Set(Gf.Vec4f(*(strength*a[j] for j in range(3)), a[3]))
        bias.Set(Gf.Vec4f(strength*b[0], strength*b[1], strength*b[2]+1-strength, b[3]))


class WAFER_USD_static_transform_hook(bpy.types.USDHook):
    bl_idname = "WAFER_USD_static_transform_hook"
    bl_label = "Wafer stable local transforms"

    @staticmethod
    def on_export(export_context):
        try:
            record_world_environment(export_context)
        except Exception:
            traceback.print_exc()
        try:
            export_preview_normal_strength(export_context.get_stage())
        except Exception:
            traceback.print_exc()
        correct_exported_static_transforms(export_context)
        return True


def register_usd_export_hook():
    """Enable the export correction in this Blender session."""
    hook = WAFER_USD_static_transform_hook
    if not hook.is_registered:
        bpy.utils.register_class(hook)


def prepare_geometry_and_material_tags(scene, state):
    triangulated = 0
    linked = []
    # Work on data blocks so linked duplicates keep sharing the same mesh.
    objects = render_objects(scene)
    stat.clear()
    # A resumed step 6 can see an unprocessed Bump -> Bevel -> BSDF.
    clean_material_nodes(materials_of(objects))
    cleanup = f"旁路 {stat['bevel_nodes']} 个倒角节点，清理 {stat['isolated_nodes']} 个孤立节点。"
    scaled = apply_static_scale(scene).get("mesh_geometry_baked",0)
    generators = instance_generators(objects)
    objects = [o for o in objects if o not in generators]
    for mesh in dict.fromkeys(o.data for o in objects if o.type == "MESH"):
        if not mesh.users or not any(poly.loop_total > 3 for poly in mesh.polygons):
            continue
        if not mesh.is_editable:
            linked.append(mesh.name)
            continue
        triangulate_mesh(mesh)
        triangulated += 1
    if linked:
        print("只读链接网格跳过三角化：" + "、".join(linked), flush=True)
    # Resolve the actual script even when installed as a symlink. Each invocation
    # also works after reopening a prepared file without running step 5 again.
    compiler = Path(__file__).resolve().with_name("usd_preview_materials.py")
    state["preview_failures"] = {}
    preview = runpy.run_path(str(compiler))["convert"](objects, failed=state["preview_failures"])
    report = tag_projections(scene, state)
    skipped = f"，跳过 {len(linked)} 个只读网格" if linked else ""
    return (
        f"{cleanup}补应用 {scaled} 个大倍率缩放，已三角化 {triangulated} 个网格{skipped}。{preview}{report}"
        "静态子物体的局部变换将在 USD 导出时自动检查。"
    )


def prepare_joint_tags(scene, state):
    joints = scan_joint_motion(scene)
    for obj in render_objects(scene):
        if obj.is_editable:
            write_simready_properties(obj, "motion", {})
            write_simready_properties(obj, "joint_chain", {})
            write_simready_properties(obj, "joint", joints.get(obj.name, {}))
    counts = Counter(tag["type"] for tag in joints.values())
    return f"记录 {counts['prismatic']} 个滑动、{counts['revolute']} 个旋转关节的播放采样。"


STEPS = (
    ("建立处理副本", "在源文件旁新建副本，仅清理副本中的旧准备标签。", None),
    (
        "转换机械动画",
        "把刚性骨骼运动转到空物体。保留子件自己的动画，处理零缩放。",
        prepare_mechanical_motion,
    ),
    (
        "整理网格和层级",
        "应用普通修改器（跳过 _Modifier_Animation 集合分支），整理空层级。",
        prepare_geometry,
    ),
    (
        "应用静态缩放",
        "沿父子链应用超出 0.1 到 10 的静态缩放。共用材质只按一个倍率补偿 Object 的 Mapping。",
        prepare_static_scale,
    ),
    ("规范命名和清理材质", "规范名称，处理倒角、透明发光遮罩和孤立节点。", prepare_materials),
    (
        "三角化、UV 和 GPU 贴图",
        "先旁路倒角并清理孤立节点。UV 和生成坐标的平直贴图保留坐标，仅转换中间运算。Object + Box 单独计算 UV。",
        prepare_geometry_and_material_tags,
    ),
    (
        "写入关节和限位标签",
        "只为单轴滑动和定轴旋转写关节位置采样，保留普通动画。",
        prepare_joint_tags,
    ),
)
def unused_copy_path(source):
    stem = source.stem + "_prepared"
    candidate = source.with_stem(stem)
    index = 2
    while candidate.exists():
        candidate = source.with_stem(f"{stem}_{index:02d}")
        index += 1
    return candidate


def save_checkpoint(filepath, *, snapshot=False, remap=False):
    settings = bpy.context.preferences.filepaths
    versions = settings.save_version
    try:
        settings.save_version = 0
        result = bpy.ops.wm.save_as_mainfile(
            filepath=str(filepath), check_existing=False, copy=snapshot,
            relative_remap=remap or snapshot, **({"compress": True} if snapshot else {})
        )
    finally:
        settings.save_version = versions
    if "FINISHED" not in result:
        raise OSError(f"保存处理副本失败 {filepath}")


def snapshot_path(source, number):
    folder = source.parent / ".usd_prepare_history" / source.stem
    return folder / (f"before_{number:02d}.blend" if number else "before_restore.blend")


def write_snapshot(destination):
    # Save a real copy (including unsaved edits), without changing the active file.
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".blend", delete=False) as f:
        tmp = Path(f.name)
    try:
        save_checkpoint(tmp, snapshot=True)
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)


# Only the completion flags live in the .blend. Motion samples are for the
# immediate step 2 -> 3 comparison and must not follow the user to another file.
PROGRESS_KEY = "_usd_prepare_steps"
FLOW = {}


def is_prepared():
    return bool(bpy.data.filepath and re.search(r"_prepared(?:_\d+)?$", Path(bpy.data.filepath).stem))


def completed(scene):
    return int(scene.get(PROGRESS_KEY, 0)) if is_prepared() else 0


def next_step(scene):
    if not is_prepared():
        return 1
    flags = completed(scene)
    return next((n for n in range(2, 8) if not flags & (1 << (n - 1))), 0)


@bpy.app.handlers.persistent
def reset_flow(_unused):
    FLOW.clear()


class WAFER_OT_restore_prepare_step(bpy.types.Operator):
    bl_idname = "wafer.restore_prepare_step"
    bl_label = "恢复步骤前的场景"
    bl_description = "恢复执行该步骤前的整个场景，当前状态会另存为回退备份"

    step: bpy.props.IntProperty(default=0, min=0, max=7, options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return is_prepared() and context.mode == "OBJECT"

    def invoke(self, context, event):
        self.source = Path(bpy.data.filepath).resolve()
        return context.window_manager.invoke_props_dialog(
            self, width=500, title="恢复场景快照", confirm_text="恢复并保存",
            cancel_default=True, translate=False,
        )

    def draw(self, context):
        title = f"第 {self.step} 步「{STEPS[self.step-1][0]}」执行前" if self.step else "上次回退前"
        self.layout.label(text=f"将整个场景恢复到{title}，覆盖 {self.source.name}", icon="ERROR")
        self.layout.label(text="当前状态（含未保存修改）将成为新的回退备份。外部贴图不回滚。")

    def execute(self, context):
        source = Path(bpy.data.filepath).resolve()
        number = self.step
        target = snapshot_path(source, number)
        if source != getattr(self, "source", source) or not target.is_file():
            self.report({"ERROR"}, "当前文件已切换或没有对应的快照。")
            return {"CANCELLED"}
        backup = snapshot_path(source, 0)
        pending = backup.with_name("pending_restore.blend")
        # Keep both inputs until the snapshot has opened successfully. Cache
        # paths above as open_mainfile invalidates the previous Blender context.
        write_snapshot(pending)
        result = bpy.ops.wm.open_mainfile(filepath=str(target), load_ui=False)
        if "FINISHED" not in result or Path(bpy.data.filepath).resolve() != target:
            raise RuntimeError(f"无法打开快照，当前状态备份在 {pending}")
        FLOW.clear()
        save_checkpoint(source, remap=True)
        pending.replace(backup)
        return {"FINISHED"}


class WAFER_OT_confirm_prepare_step(bpy.types.Operator):
    bl_idname = "wafer.confirm_prepare_step"
    bl_label = "继续处理准备副本"
    bl_description = "确认并执行一个步骤，成功后保存准备副本"

    step: bpy.props.IntProperty(default=0, min=0, max=7, options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def description(cls, context, properties):
        if properties.step:
            return STEPS[properties.step - 1][1]
        return cls.bl_description

    @classmethod
    def poll(cls, context):
        return bool(bpy.data.filepath) and context.mode == "OBJECT"

    def invoke(self, context, event):
        self.step = self.step or next_step(context.scene)
        if not self.step:
            self.report({"INFO"}, "七步已完成，可在 N 面板指定要重跑的步骤。")
            return {"CANCELLED"}
        self.source = Path(bpy.data.filepath).resolve()
        self.output = unused_copy_path(self.source) if self.step == 1 else self.source
        return context.window_manager.invoke_props_dialog(
            self, width=540, title=f"第 {self.step} 步 · {STEPS[self.step - 1][0]}",
            confirm_text="执行此步", cancel_default=True, translate=False,
        )

    def draw(self, context):
        layout = self.layout
        layout.label(text=STEPS[self.step - 1][1])
        if self.step == 1:
            layout.label(text=f"新建副本：{self.output.name}", icon="FILE_BLEND")
        else:
            if completed(context.scene) & (1 << (self.step - 1)):
                layout.label(text="这一步已执行过，将在当前副本上重新处理。", icon="INFO")
            else:
                layout.label(text="执行前自动保存场景快照，可用步骤右侧的回退按钮恢复。")
            layout.label(text=f"完成后保存：{self.output.name}", icon="FILE_BLEND")

    def execute(self, context):
        scene = context.scene
        number = self.step or next_step(scene)
        if not number:
            self.report({"INFO"}, "七步已完成。")
            return {"CANCELLED"}
        source = Path(bpy.data.filepath).resolve()
        if source != getattr(self, "source", source):
            self.report({"ERROR"}, "当前文件已切换，请重新选择步骤。")
            return {"CANCELLED"}
        if number != 1 and not is_prepared():
            self.report({"ERROR"}, "请先建立副本，或打开已有的 _prepared.blend。")
            return {"CANCELLED"}
        title, _, operation = STEPS[number - 1]
        flags = completed(scene)
        try:
            if number == 1:
                path = getattr(self, "output", None) or unused_copy_path(source)
                if path.exists():
                    raise FileExistsError(path)
                save_checkpoint(path)
                FLOW.clear()
                isolate_render_data(scene, 1)
                removed = clear_preparation_tags(scene)
                message = f"已建立 {path.name}，清理 {removed} 条旧标签。"
                flags = 0
            else:
                path = source
                snapshot = snapshot_path(path, number)
                # A direct rerun on converted data must not erase the clean input.
                if not (flags & (1 << (number - 1))) or not snapshot.is_file():
                    write_snapshot(snapshot)
                key = (path, scene.session_uid)
                if FLOW.get("key") != key or number == 2:
                    FLOW.clear()
                    FLOW["key"] = key
                isolate_render_data(scene, number)
                message = operation(scene, FLOW)
                # Reprocessing geometry can invalidate later steps. Material
                # tags and joint tags can be refreshed independently.
                if number <= 5:
                    flags &= (1 << (number - 1)) - 1
            scene[PROGRESS_KEY] = flags | (1 << (number - 1))
            save_checkpoint(path)
        except Exception as error:
            traceback.print_exc()
            FLOW.clear()
            self.report({"ERROR"}, f"{title}失败：{error}。请重新打开最后保存的文件。")
            return {"CANCELLED"}
        print(title, message, flush=True)
        self.report({"INFO"}, f"第 {number} 步已保存。{message}")
        if number == 6 and FLOW.get("preview_failures"):
            for name, reason in sorted(FLOW["preview_failures"].items()):
                self.report({"WARNING"}, f"材质未转换 · {name}（{reason}）")
        return {"FINISHED"}


class WAFER_PT_prepare_usd(bpy.types.Panel):
    bl_label = "USD 场景准备"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "USD 准备"

    def draw(self, context):
        layout = self.layout
        ready = is_prepared()
        flags = completed(context.scene)
        if not bpy.data.filepath:
            layout.label(text="请先保存 .blend 文件", icon="INFO")
        elif context.mode != "OBJECT":
            layout.label(text="请切换到物体模式", icon="INFO")
        elif not ready:
            layout.label(text="从第 1 步创建副本", icon="FILE_BLEND")
        else:
            layout.label(text=Path(bpy.data.filepath).name, icon="FILE_BLEND")
            if flags:
                layout.label(text=f"已完成 {flags.bit_count()} / 7 步")
            else:
                layout.label(text="旧副本，按实际进度选择步骤", icon="INFO")
        col = layout.column(align=True)
        col.scale_y = 1.4
        col.operator_context = "INVOKE_DEFAULT"
        source = Path(bpy.data.filepath).resolve() if ready else None
        for number, (title, _, _) in enumerate(STEPS, 1):
            row = col.row(align=True)
            row.enabled = number == 1 or ready
            done = flags & (1 << (number - 1))
            row.operator(
                WAFER_OT_confirm_prepare_step.bl_idname,
                text=f"{number}.  {title}", icon="CHECKBOX_HLT" if done else "CHECKBOX_DEHLT",
            ).step = number
            if ready and number > 1:
                restore = row.row(align=True)
                restore.enabled = snapshot_path(source, number).is_file()
                restore.operator(WAFER_OT_restore_prepare_step.bl_idname, text="", icon="LOOP_BACK").step = number
        if ready and snapshot_path(source, 0).is_file():
            layout.operator(WAFER_OT_restore_prepare_step.bl_idname, text="恢复上次回退前的场景", icon="RECOVER_LAST").step = 0
        layout.label(text="范围：当前视图层 · 渲染可见", icon="RESTRICT_RENDER_OFF")
        layout.label(text="每步单独确认，完成后自动保存", icon="INFO")


def register():
    bpy.utils.register_class(WAFER_OT_confirm_prepare_step)
    bpy.utils.register_class(WAFER_OT_restore_prepare_step)
    bpy.utils.register_class(WAFER_PT_prepare_usd)
    register_usd_export_hook()
    bpy.app.handlers.load_post.append(reset_flow)


def unregister():
    if reset_flow in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(reset_flow)
    FLOW.clear()
    for cls in (WAFER_USD_static_transform_hook, WAFER_PT_prepare_usd, WAFER_OT_restore_prepare_step,
                WAFER_OT_confirm_prepare_step):
        if cls.is_registered:
            bpy.utils.unregister_class(cls)


def start_interactive(resume_step=None):
    """Keep the console entry point available alongside the installed add-on."""
    if bpy.app.background or not bpy.context.window:
        raise RuntimeError("请在 Blender 的交互窗口中运行")
    if not bpy.data.filepath:
        raise ValueError("请先保存源 .blend")
    if bpy.context.mode != "OBJECT":
        raise ValueError("请切换到物体模式")
    if resume_step is not None and not 1 <= resume_step <= len(STEPS):
        raise ValueError("请选择第 1 到第 7 步")
    if resume_step and resume_step > 1 and not is_prepared():
        raise ValueError("请先打开 _prepared.blend 处理副本")
    if not hasattr(bpy.types, WAFER_PT_prepare_usd.__name__):
        register()
    return bpy.ops.wafer.confirm_prepare_step("INVOKE_DEFAULT", step=resume_step or 0)


if __name__ == "__main__":
    start_interactive()
