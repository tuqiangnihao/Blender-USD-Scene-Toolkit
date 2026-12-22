"""Prepare a Blender USD for Isaac Sim.

Run with the Isaac Sim Python interpreter:
    python author_wafer_joints.py wafertest.usda

Writes a sibling USD with Articulation structure and pose animation when
Blender step 7 joint tags are present. Materials pass through unchanged by
default. Use --repair-materialx only for the older MaterialX workflow.
"""
import argparse
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

SIMREADY_NAMESPACE = "userProperties:simready:"
JOINT_ROOT = "/Wafer_Joints"
JOINT_SCHEMAS = {
    "prismatic": UsdPhysics.PrismaticJoint,
    "revolute": UsdPhysics.RevoluteJoint,
}
MATERIALX_SURFACE_SHADERS_WITH_OUT = {
    "ND_open_pbr_surface_surfaceshader",
    "ND_standard_surface_surfaceshader",
    "ND_standard_surface_surfaceshader_100",
    "ND_UsdPreviewSurface_surfaceshader",
    "ND_surface",
}
# These stamping materials render red in Isaac Sim 6.2 with their exported
# OpenPBR normal network connected. Keep their remaining texture inputs.
RTX_NORMAL_COMPAT_MATERIALS = {
    "U7CD9_Du_U94F6",
    "Metal_dunkel_k_U9C0E_nung_001",
    "ALU",
}
OPENPBR_TO_STANDARD_INPUTS = {
    "base_color": "base_color",
    "base_metalness": "metalness",
    "base_weight": "base",
    "specular_roughness": "specular_roughness",
    "specular_ior": "specular_IOR",
    "specular_weight": "specular",
    "coat_weight": "coat",
    "coat_roughness": "coat_roughness",
}
# Blender's saved Stahl settings for stamping exports that precede tagging.
STAHL_BOX_TEXTURE = {
    "node_name": "Image Texture",
    "texture_file": "Brushed_iron_02_4K_Base_Color.jpg",
    "projection": "BOX",
    "coordinates": [{"kind": "OBJECT"}],
    "blend": 0.0539419,
}


def read_static_attribute(attr):
    if not attr:
        return None
    value = attr.Get()
    samples = attr.GetTimeSamples()
    # Blender's animation export may author a string only as a time sample.
    if samples:
        if value is None:
            value = attr.Get(samples[0])
        if any(attr.Get(time) != value for time in samples):
            raise ValueError(f"Metadata varies over time at {attr.GetPath()}")
    return value


def read_simready_properties(prim, category):
    namespace = SIMREADY_NAMESPACE + category
    fields = {}
    for prop in prim.GetPropertiesInNamespace(namespace):
        value = read_static_attribute(prim.GetAttribute(prop.GetName()))
        if value is not None:
            fields[prop.GetName()[len(namespace) + 1:]] = value
    return fields


def read_legacy_tag(prim, category):
    value = read_static_attribute(prim.GetAttribute(f"userProperties:simready_{category}"))
    return None if value is None else json.loads(value)


def parse_profile(value, label):
    samples = json.loads(value)
    if (
        not isinstance(samples, list)
        or len(samples) < 2
        or any(
            not isinstance(row, list) or len(row) != 2
            or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in row)
            for row in samples
        )
        or any(a[0] >= b[0] for a, b in zip(samples, samples[1:]))
    ):
        raise ValueError(f"Invalid animation profile at {label}")
    return samples


def read_joint_tags(stage):
    objects, tags = {}, {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Xform):
            continue
        source = read_static_attribute(prim.GetAttribute("userProperties:blender:object_name"))
        objects.setdefault(source or prim.GetName(), []).append(prim)
        tag = read_simready_properties(prim, "joint")
        if not tag:
            continue
        name = tag.get("object")
        if tag.get("version") != 2 or tag.get("type") not in JOINT_SCHEMAS:
            raise ValueError(f"Run the new Blender preparation step 7 before exporting {prim.GetPath()}.")
        if not name or name in tags or prim.IsInstance() or prim.IsInstanceProxy():
            raise ValueError(f"Expected one editable tagged Xform per Blender object at {prim.GetPath()}")
        tag["profile"] = parse_profile(tag["profile"], prim.GetPath())
        rows = json.loads(tag["rest_matrix_parent"])
        # Blender uses column vectors and Gf uses row vectors.
        tag["rest"] = Gf.Matrix4d(*(rows[j][i] for i in range(4) for j in range(4)))
        tags[name] = (prim, tag)
    def ancestor(name, prim):
        path = prim.GetPath()
        matches = [base for base in objects.get(name, ()) if path.HasPrefix(base.GetPath()) and base != prim]
        if len(matches) != 1 or matches[0].IsInstance():
            raise ValueError(f"Cannot resolve the tagged rigid body {name!r} for {path}")
        return matches[0]

    for name, (prim, tag) in tags.items():
        root_name, base_name = tag["articulation_root"], tag["body0"]
        root = ancestor(root_name, prim)
        base = ancestor(base_name, prim)
        if ancestor(tag["parent"], prim) != prim.GetParent():
            raise ValueError(f"Tagged rest pose is in a different parent space at {prim.GetPath()}")
        if not base.GetPath().HasPrefix(root.GetPath()) or (
            base != root and (
                base_name not in tags or tags[base_name][0] != base
                or tags[base_name][1]["articulation_root"] != root_name
            )
        ):
            raise ValueError(f"Inconsistent tagged body pair at {prim.GetPath()}")
        tag["base_prim"], tag["root_prim"] = base, root
    return tags


def glm3(values):
    return Gf.Vec3d(*(float(x) for x in values))


def joint_frame_attributes(joint, body0, transform):
    translation = Gf.Vec3f(*transform.ExtractTranslation())
    q = transform.ExtractRotationQuat().GetNormalized()
    rotation = Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*q.GetImaginary()))
    if body0:
        joint.CreateLocalPos0Attr(translation)
        joint.CreateLocalRot0Attr(rotation)
    else:
        joint.CreateLocalPos1Attr(translation)
        joint.CreateLocalRot1Attr(rotation)


def record_position(stage, obj, tag, axis, anchor, attr):
    xform = UsdGeom.Xformable(obj)
    original_ops = {op.GetAttr().GetName() for op in xform.GetOrderedXformOps()}
    reset = xform.GetResetXformStack()
    xform.ClearXformOpOrder()
    for name in original_ops:
        obj.RemoveProperty(name)
        inherited = obj.GetAttribute(name)
        if inherited:
            inherited.Block()
    rest = xform.AddTransformOp(UsdGeom.XformOp.PrecisionDouble, "jointRest")
    rest.Set(tag["rest"])
    angular = tag["type"] == "revolute"
    if angular:
        pivot = xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "jointPivot")
        orient = xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble, "jointPlayback")
        inverse_pivot = xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "jointPivot", True)
        pivot.Set(anchor)
        orient.Set(Gf.Quatd(1.))
        xform.SetXformOpOrder([pivot, orient, inverse_pivot, rest], reset)
    else:
        motion = xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "jointPlayback")
        motion.Set(Gf.Vec3d(0.))
        xform.SetXformOpOrder([motion, rest], reset)
    meters = UsdGeom.GetStageMetersPerUnit(stage)
    ref = tag["ref_frame"]
    rate = stage.GetTimeCodesPerSecond() / tag["frames_per_second"]
    samples = tag["profile"]
    if angular:
        # Split long turns so quaternion interpolation follows the recorded arc.
        points = [samples[0]]
        for (fa, a), (fb, b) in zip(samples, samples[1:]):
            steps = max(1, math.ceil(abs(b - a) / 90.))
            points.extend((fa + (fb-fa)*i/steps, a + (b-a)*i/steps) for i in range(1, steps))
            points.append((fb, b))
        samples = points
    for frame, value in samples:
        time = Usd.TimeCode(ref + (frame - ref) * rate)
        if angular:
            orient.Set(Gf.Rotation(axis, value).GetQuat(), time)
            attr.Set(float(value), time)
        else:
            position = value / meters
            motion.Set(axis * position, time)
            attr.Set(float(position), time)
    return len(samples)


def author(stage):
    if stage.GetPrimAtPath(JOINT_ROOT):
        raise ValueError("Use the original Blender-exported USD as input, before joint processing.")
    tags = read_joint_tags(stage)
    counts = {"articulations": 0, "prismatic": 0, "revolute": 0, "position_samples": 0}
    if not tags:
        print("No joint playback tags found. Skipping articulation conversion and continuing material repairs.", flush=True)
        return counts
    meters = UsdGeom.GetStageMetersPerUnit(stage)
    refs = {tag["ref_frame"] for _, tag in tags.values()}
    if len(refs) != 1 or any(
        not math.isclose(tag["blender_meters_per_unit"], meters, rel_tol=1e-6)
        or not math.isfinite(tag["frames_per_second"]) or tag["frames_per_second"] <= 0
        for _, tag in tags.values()
    ):
        raise ValueError("Inconsistent frame rate or length units in the Blender joint tags.")
    cache = UsdGeom.XformCache(Usd.TimeCode(refs.pop()))
    scope = UsdGeom.Scope.Define(stage, JOINT_ROOT)
    roots = {}
    for _, tag in tags.values():
        root = tag["root_prim"]
        if root.GetPath() in roots:
            continue
        name = Tf.MakeValidIdentifier(root.GetName())
        group = scope.GetPath().AppendChild(name)
        if stage.GetPrimAtPath(group):
            raise ValueError(f"Duplicate articulation name: {name}")
        UsdGeom.Scope.Define(stage, group)
        roots[root.GetPath()] = group
        joint = UsdPhysics.FixedJoint.Define(stage, group.AppendChild("WorldAnchor"))
        joint.CreateBody1Rel().SetTargets([root.GetPath()])
        joint.CreateJointEnabledAttr(False)
        UsdPhysics.ArticulationRootAPI.Apply(joint.GetPrim())
        joint.GetPrim().AddAppliedSchema("PhysxArticulationAPI")
        joint.GetPrim().CreateAttribute(
            "physxArticulation:articulationEnabled", Sdf.ValueTypeNames.Bool, custom=False
        ).Set(False)
        UsdPhysics.RigidBodyAPI.Apply(root).CreateRigidBodyEnabledAttr(False)
        counts["articulations"] += 1

    # Store initial joint frames before replacing any of the source Xform ops.
    work = []
    for obj, tag in tags.values():
        base = tag["base_prim"]
        parent = cache.GetLocalToWorldTransform(obj.GetParent())
        rest_world = tag["rest"] * parent
        axis = glm3(tag["axis_parent"]).GetNormalized()
        anchor = glm3(tag["anchor_parent"])
        frame = Gf.Matrix4d(1.).SetRotate(Gf.Rotation(Gf.Vec3d(1., 0., 0.), parent.TransformDir(axis).GetNormalized()))
        frame.SetTranslateOnly(parent.Transform(anchor))
        base_world = cache.GetLocalToWorldTransform(base)
        work.append((obj, tag, axis, anchor, frame * base_world.GetInverse(), frame * rest_world.GetInverse()))

    for obj, tag, axis, anchor, pos0, pos1 in work:
        group = roots[tag["root_prim"].GetPath()]
        name = Tf.MakeValidIdentifier(obj.GetName() + "_Joint")
        path = group.AppendChild(name)
        if stage.GetPrimAtPath(path):
            raise ValueError(f"Duplicate joint name at {path}")
        kind = tag["type"]
        joint = JOINT_SCHEMAS[kind].Define(stage, path)
        joint.CreateAxisAttr("X")
        joint.CreateBody0Rel().SetTargets([tag["base_prim"].GetPath()])
        joint.CreateBody1Rel().SetTargets([obj.GetPath()])
        joint.CreateJointEnabledAttr(False)
        joint_frame_attributes(joint, True, pos0)
        joint_frame_attributes(joint, False, pos1)
        if kind == "prismatic":
            low, high = tag["limits"]
            joint.CreateLowerLimitAttr(float(low / meters))
            joint.CreateUpperLimitAttr(float(high / meters))
        channel = "angular" if kind == "revolute" else "linear"
        prim = joint.GetPrim()
        prim.AddAppliedSchema("PhysicsJointStateAPI:" + channel)
        state = prim.CreateAttribute(f"state:{channel}:physics:position", Sdf.ValueTypeNames.Float, custom=False)
        state.Set(0.)
        UsdPhysics.RigidBodyAPI.Apply(obj).CreateRigidBodyEnabledAttr(False)
        counts["position_samples"] += record_position(stage, obj, tag, axis, anchor, state)
        counts[kind] += 1
    return counts


def has_materialx_surface(prim):
    surface = UsdShade.Material(prim).GetSurfaceOutput("mtlx")
    return bool(surface and surface.HasConnectedSource())


def repair_materialx_surface_outputs(stage):
    """Reconnect Blender's MaterialX surface terminals to the defined shader output."""
    repaired = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        surface = UsdShade.Material(prim).GetSurfaceOutput("mtlx")
        if not surface:
            continue
        sources = surface.GetRawConnectedSourcePaths()
        if len(sources) != 1 or sources[0].name != "outputs:surface":
            continue
        shader = UsdShade.Shader(stage.GetPrimAtPath(sources[0].GetPrimPath()))
        if not shader or shader.GetIdAttr().Get() not in MATERIALX_SURFACE_SHADERS_WITH_OUT:
            continue
        source = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
        if not surface.ConnectToSource(source):
            raise ValueError(f"Could not connect {surface.GetPath()} to {source.GetPath()}")
        repaired += 1
    return repaired


def has_exported_fixed_normal_basis(shader):
    normal = shader.GetInput("geometry_normal")
    sources = normal.GetValueProducingAttributes() if normal else []
    if len(sources) != 1:
        return False
    return has_fixed_normal_basis(UsdShade.Shader(sources[0].GetPrim()))


def has_fixed_normal_basis(node):
    if not node or node.GetIdAttr().Get() != "ND_normalmap_float":
        return False
    # Blender 5.2's MaterialX 1.39 exporter authors this constant basis for
    # non-tangent modes. Native tangent-space exports rely on geomprops.
    basis = {
        "tangent": Gf.Vec3f(1, 0, 0),
        "bitangent": Gf.Vec3f(0, 1, 0),
        "normal": Gf.Vec3f(0, 0, 1),
    }
    for name, expected in basis.items():
        port = node.GetInput(name)
        if not port or port.HasConnectedSource() or port.Get() != expected:
            return False
    return True


def directx_color_before_export_flip(stage, color):
    paths = color.GetRawConnectedSourcePaths()
    if len(paths) != 1:
        return None
    multiply = UsdShade.Shader.Get(stage, paths[0].GetPrimPath())
    if not multiply or multiply.GetIdAttr().Get() != "ND_multiply_vector3":
        return None
    mask = multiply.GetInput("in2")
    if not mask or mask.HasConnectedSource() or mask.Get() != Gf.Vec3f(1, -1, 1):
        return None
    return multiply.GetInput("in1")


def copy_normal_input(destination, source):
    paths = source.GetRawConnectedSourcePaths()
    if paths:
        destination.GetAttr().SetConnections(paths)
        return
    value = source.Get()
    if value is not None:
        destination.Set(value)
    for time in source.GetAttr().GetTimeSamples():
        destination.Set(source.Get(time), time)


def rebuild_object_normal(stage, normal_map, color, convention, strength):
    """Decode Blender's object normal and retain the old output for its consumers."""
    path = normal_map.GetPath()
    prim = normal_map.GetPrim()
    types = Sdf.ValueTypeNames
    scale = normal_map.GetInput("scale")
    if not color or (not color.HasConnectedSource() and color.Get() is None):
        raise ValueError(f"Missing normal-map color at {path}")
    if not scale and strength is None:
        raise ValueError(f"Missing normal-map strength at {path}")

    def make_node(suffix, identifier, inputs, output_type=types.Float3):
        node_path = path.GetParentPath().AppendChild(f"{path.name}_SimReady{suffix}")
        if stage.GetPrimAtPath(node_path):
            raise ValueError(f"Normal conversion node already exists at {node_path}")
        shader = UsdShade.Shader.Define(stage, node_path)
        shader.CreateIdAttr(identifier)
        for name, type_name, value in inputs:
            port = shader.CreateInput(name, type_name)
            if isinstance(value, UsdShade.Output):
                if not port.ConnectToSource(value):
                    raise ValueError(f"Cannot connect {port.GetAttr().GetPath()}")
            elif isinstance(value, UsdShade.Input):
                copy_normal_input(port, value)
            else:
                port.Set(value)
        return shader.CreateOutput("out", output_type)

    # Blender applies the DirectX green-channel reversal after RGB decoding.
    y = -1 if convention == "DIRECTX" else 1
    doubled = make_node("Scale", "ND_multiply_vector3", (
        ("in1", types.Float3, color),
        ("in2", types.Float3, Gf.Vec3f(2, 2 * y, 2)),
    ))
    object_normal = make_node("Decode", "ND_subtract_vector3", (
        ("in1", types.Float3, doubled),
        ("in2", types.Float3, Gf.Vec3f(1, y, 1)),
    ))
    world_normal = make_node("World", "ND_transformnormal_vector3", (
        ("in", types.Float3, object_normal),
        ("fromspace", types.String, "object"),
        ("tospace", types.String, "world"),
    ))
    base_normal = make_node("Base", "ND_normal_vector3", (
        ("space", types.String, "world"),
    ))
    if scale and (scale.HasConnectedSource() or scale.GetAttr().GetNumTimeSamples()):
        weight = make_node("Strength", "ND_max_float", (
            ("in1", types.Float, scale),
            ("in2", types.Float, 0.0),
        ), types.Float)
    else:
        value = scale.Get() if scale else None
        weight = max(0.0, value if value is not None else strength)
    mixed = make_node("Mix", "ND_mix_vector3", (
        ("fg", types.Float3, world_normal),
        ("bg", types.Float3, base_normal),
        ("mix", types.Float, weight),
    ))

    for port in normal_map.GetInputs():
        prim.RemoveProperty(port.GetAttr().GetName())
    normal_map.GetIdAttr().Set("ND_normalize_vector3")
    normal_map.CreateInput("in", types.Float3).ConnectToSource(mixed)
    prim.SetCustomDataByKey("simready:objectNormalConvention", convention)


def repair_object_normals(stage):
    repaired = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        fields = read_simready_properties(prim, "normal")
        if not fields:
            continue
        if fields.pop("version", None) != 1:
            raise ValueError(f"Unsupported object-normal tags at {prim.GetPath()}")
        if not has_materialx_surface(prim):
            print(f"Object normal skipped at {prim.GetPath()}: no connected MaterialX surface.")
            continue

        entries = {}
        for key, value in fields.items():
            index, _, field = key.partition(":")
            entries.setdefault(index, {})[field] = value
        tagged = {}
        for entry in entries.values():
            if entry["space"] != "OBJECT" or entry["convention"] not in ("OPENGL", "DIRECTX"):
                raise ValueError(f"Unsupported normal settings at {prim.GetPath()}: {entry}")
            key = Tf.MakeValidIdentifier(entry["node_name"]), entry["convention"]
            tagged.setdefault(key, []).append(entry)

        shaders = [UsdShade.Shader(child) for child in Usd.PrimRange(prim) if child.IsA(UsdShade.Shader)]
        for (name, convention), tags in tagged.items():
            # Blender appends a numeric suffix when flattened groups reuse a node name.
            pattern = re.compile(rf"bnode_\d*_{re.escape(name)}(?:_\d{{3,}})?")
            candidates = []
            for shader in shaders:
                shader_prim = shader.GetPrim()
                if not pattern.fullmatch(shader_prim.GetName()):
                    continue
                if shader_prim.GetCustomDataByKey("simready:objectNormalConvention") == convention:
                    candidates.append((shader, None))
                elif has_fixed_normal_basis(shader):
                    color = shader.GetInput("in")
                    if not color:
                        continue
                    directx = directx_color_before_export_flip(stage, color)
                    if convention == "DIRECTX" and directx:
                        candidates.append((shader, directx))
                    elif convention == "OPENGL" and not directx:
                        candidates.append((shader, color))
            if len(candidates) != len(tags):
                names = ", ".join(tag["node_path"] for tag in tags)
                print(f"Object normal skipped at {prim.GetPath()}: could not match {names} to exported shaders.")
                continue

            # Only the exporter knows the order in which repeated group nodes were emitted.
            # Their exported scales are authoritative; use a common tag value as fallback.
            strengths = {tag.get("strength") for tag in tags}
            strength = strengths.pop() if len(strengths) == 1 else None
            for shader, color in candidates:
                if color is not None:
                    rebuild_object_normal(stage, shader, color, convention, strength)
                    print(f"MaterialX object normal rebuilt: {shader.GetPath()}")
                    repaired += 1
    return repaired


def repair_rtx_normal_materials(stage):
    """Use the Standard Surface variant verified in Isaac Sim for these graphs."""
    repaired = 0
    for prim in stage.Traverse():
        if prim.GetName() not in RTX_NORMAL_COMPAT_MATERIALS or not prim.IsA(UsdShade.Material):
            continue
        if not has_materialx_surface(prim):
            continue
        material = UsdShade.Material(prim)
        source, _, _ = material.ComputeSurfaceSource("mtlx")
        if not source or source.GetIdAttr().Get() != "ND_open_pbr_surface_surfaceshader":
            continue
        if read_simready_properties(prim, "normal") or not has_exported_fixed_normal_basis(source):
            continue
        path = prim.GetPath().AppendChild("IsaacStandardSurface")
        if stage.GetPrimAtPath(path):
            raise ValueError(f"Compatibility surface already exists at {path}")
        surface = UsdShade.Shader.Define(stage, path)
        surface.CreateIdAttr("ND_standard_surface_surfaceshader")
        for old_name, new_name in OPENPBR_TO_STANDARD_INPUTS.items():
            old = source.GetInput(old_name)
            if not old:
                continue
            connections = old.GetRawConnectedSourcePaths()
            value = old.Get()
            times = old.GetAttr().GetTimeSamples()
            if not connections and value is None and not times:
                continue
            port = surface.CreateInput(new_name, old.GetTypeName())
            if connections:
                port.GetAttr().SetConnections(connections)
            else:
                if value is not None:
                    port.Set(value)
                for time in times:
                    port.Set(old.Get(time), time)
        out = surface.CreateOutput("out", Sdf.ValueTypeNames.Token)
        if not material.GetSurfaceOutput("mtlx").ConnectToSource(out):
            raise ValueError(f"Could not connect the compatibility surface at {path}")
        print(f"MaterialX RTX compatibility surface: {prim.GetPath()}")
        repaired += 1
    return repaired


def read_projection_tag(prim):
    fields = read_simready_properties(prim, "projection")
    if not fields:
        return read_legacy_tag(prim, "projection")

    version = fields.pop("version", None)
    textures = {}
    for path, value in sorted(fields.items()):
        identifier, _, field = path.partition(":")
        texture = textures.setdefault(identifier, {})
        if field.startswith("coord_"):
            coordinate, _, key = field.partition(":")
            texture.setdefault("coordinates", {}).setdefault(coordinate, {})[key] = value
        elif ":" not in field:
            texture[field] = value
    for texture in textures.values():
        texture["coordinates"] = list(texture.get("coordinates", {}).values())
    return {"version": version, "textures": list(textures.values())}


def repair_projections(stage):
    """Repair the Object-coordinate Box image textures tagged in Blender."""
    repaired = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        info = read_projection_tag(prim)
        use_stahl_defaults = info is None and prim.GetName() == "Stahl"
        if info is None:
            if not use_stahl_defaults:
                continue
            info = {"version": 1, "textures": [STAHL_BOX_TEXTURE]}
        if info["version"] != 1:
            raise ValueError(f"Unsupported projection metadata at {prim.GetPath()}")
        material = UsdShade.Material(prim)
        if not has_materialx_surface(prim):
            print(f"Projection skipped at {prim.GetPath()}: no connected MaterialX surface.")
            continue
        shaders = [UsdShade.Shader(node) for node in Usd.PrimRange(prim) if node.IsA(UsdShade.Shader)]
        for texture in info["textures"]:
            if texture["projection"] == "PROCEDURAL":
                continue
            coordinates = texture["coordinates"]
            if texture["projection"] != "BOX" or [(c["kind"], c.get("object")) for c in coordinates] != [("OBJECT", None)]:
                print(f"Projection skipped at {prim.GetPath()}: {texture['projection']} / {coordinates}")
                continue
            image = find_box_image(shaders, texture, prim.GetPath())
            if image is None:
                continue
            if use_stahl_defaults and image.GetIdAttr().Get().startswith("ND_image_"):
                if not uses_object_mapping(stage, projection_position(stage, image)):
                    print(f"Projection skipped at {prim.GetPath()}: expected Stahl's Object Mapping.")
                    continue
                print(f"Projection metadata missing at {prim.GetPath()}; using verified Stahl Box settings.")
            if repair_box_image(stage, image, texture):
                repaired.append(image.GetPath())
                print(f"MaterialX Box -> triplanar: {image.GetPath()}")
    return repaired


def file_basename(path):
    return path.replace("\\", "/").rsplit("/", 1)[-1].casefold()


def find_box_image(shaders, texture, material_path):
    expected_file = texture.get("texture_file")
    if not expected_file:
        print(f"Projection skipped at {material_path}: image has no source file.")
        return None
    candidates = []
    for shader in shaders:
        identifier = shader.GetIdAttr().Get() or ""
        if identifier.startswith("ND_image_"):
            file_port = "file"
        elif identifier.startswith("ND_triplanarprojection_"):
            file_port = "filex"
        else:
            continue
        value = shader.GetInput(file_port).Get()
        if value and file_basename(value.path) == file_basename(expected_file):
            candidates.append(shader)
    if len(candidates) == 1:
        return candidates[0]
    node_name = texture.get("node_name") or texture["node_path"][-1]
    suffix = "_" + Tf.MakeValidIdentifier(node_name)
    named = [shader for shader in candidates
             if shader.GetPrim().GetName().endswith((suffix, suffix + "_Color", suffix + "_Alpha"))]
    if len(named) == 1:
        return named[0]
    if not candidates:
        print(f"Projection skipped at {material_path}: image {expected_file} was not exported.")
        return None
    raise ValueError(f"Ambiguous MaterialX image {expected_file} at {material_path}")


def projection_position(stage, image):
    paths = image.GetInput("texcoord").GetRawConnectedSourcePaths()
    if len(paths) != 1:
        raise ValueError(f"Expected a connected texture coordinate at {image.GetPath()}")
    attr = stage.GetAttributeAtPath(paths[0])
    source = UsdShade.Shader(attr.GetPrim())
    if source and source.GetIdAttr().Get() == "ND_convert_vector3_vector2":
        # Blender flattens the Object/Mapping vector immediately before the
        # ordinary image node. Take the full mapped 3D vector upstream.
        paths = source.GetInput("in").GetRawConnectedSourcePaths()
        if len(paths) == 1:
            attr = stage.GetAttributeAtPath(paths[0])
    if not attr or attr.GetTypeName() != Sdf.ValueTypeNames.Float3 or not attr.GetName().startswith("outputs:"):
        raise ValueError(f"Expected a mapped 3D position at {image.GetPath()}")
    return attr


def uses_object_mapping(stage, position):
    """Check the coordinate chain before applying the untagged Stahl fallback."""
    mapping_inputs = {
        "ND_add_vector3": "in1",
        "ND_subtract_vector3": "in1",
        "ND_multiply_vector3": "in1",
        "ND_divide_vector3": "in1",
        "ND_rotate3d_vector3": "in",
    }
    visited = set()
    while position and position.GetPath() not in visited:
        visited.add(position.GetPath())
        shader = UsdShade.Shader(position.GetPrim())
        if not shader:
            break
        identifier = shader.GetIdAttr().Get()
        if identifier == "ND_position_vector3":
            space = shader.GetInput("space")
            return bool(space and not space.HasConnectedSource() and space.Get() == "object")
        name = mapping_inputs.get(identifier)
        port = shader.GetInput(name) if name else None
        sources = port.GetRawConnectedSourcePaths() if port else []
        if len(sources) != 1:
            break
        position = stage.GetAttributeAtPath(sources[0])
    return False


def repair_box_image(stage, image, texture):
    identifier = image.GetIdAttr().Get()
    if identifier.startswith("ND_triplanarprojection_"):
        return False
    prim = image.GetPrim()
    path = prim.GetPath()
    root = stage.GetRootLayer()
    removable = ("file", "texcoord", "uaddressmode", "vaddressmode", "layer")
    for name in removable:
        port = image.GetInput(name)
        if port and any(spec.layer != root for spec in port.GetAttr().GetPropertyStack()):
            raise ValueError(f"Projection input must be authored in the root file: {port.GetAttr().GetPath()}")
    for name in ("uaddressmode", "vaddressmode"):
        port = image.GetInput(name)
        if port and (port.HasConnectedSource() or port.Get() not in (None, "periodic")):
            raise ValueError(f"MaterialX triplanar requires repeat addressing at {path}")
    file = image.GetInput("file")
    if file.HasConnectedSource() or file.GetAttr().GetTimeSamples():
        raise ValueError(f"Expected a static texture file at {path}")
    asset = file.Get()
    if not asset or not asset.resolvedPath:
        raise FileNotFoundError(f"Could not resolve texture for {path}: {asset}")
    color_space = file.GetAttr().GetColorSpace()
    position = projection_position(stage, image)
    normal_path = path.GetParentPath().AppendChild(path.name + "_ObjectNormal")
    if stage.GetPrimAtPath(normal_path):
        raise ValueError(f"Normal node path already exists: {normal_path}")
    normal = UsdShade.Shader.Define(stage, normal_path)
    normal.CreateIdAttr("ND_normal_vector3")
    normal.CreateInput("space", Sdf.ValueTypeNames.String).Set("object")
    normal_output = normal.CreateOutput("out", Sdf.ValueTypeNames.Float3)
    layer_port = image.GetInput("layer")
    layer = layer_port.Get() if layer_port else None

    image.GetIdAttr().Set(identifier.replace("ND_image_", "ND_triplanarprojection_", 1))
    for axis in "xyz":
        file_port = image.CreateInput("file" + axis, Sdf.ValueTypeNames.Asset)
        file_port.Set(asset)
        if color_space:
            file_port.GetAttr().SetColorSpace(color_space)
        if layer:
            image.CreateInput("layer" + axis, Sdf.ValueTypeNames.String).Set(layer)
    image.CreateInput("position", Sdf.ValueTypeNames.Float3).ConnectToSource(UsdShade.Output(position))
    image.CreateInput("normal", Sdf.ValueTypeNames.Float3).ConnectToSource(normal_output)
    image.CreateInput("upaxis", Sdf.ValueTypeNames.Int).Set(
        {"X": 0, "Y": 1, "Z": 2}[UsdGeom.GetStageUpAxis(stage).upper()]
    )
    image.CreateInput("blend", Sdf.ValueTypeNames.Float).Set(float(texture.get("blend", 0.0)))
    for name in removable:
        if prim.HasProperty("inputs:" + name):
            prim.RemoveProperty("inputs:" + name)
    return True


def connected_output(port):
    paths = port.GetRawConnectedSourcePaths() if port else []
    if len(paths) != 1:
        return None
    attr = port.GetPrim().GetStage().GetAttributeAtPath(paths[0])
    return UsdShade.Output(attr) if attr and attr.GetName().startswith("outputs:") else None


def bump_sampling_chain(height):
    """Find a sampleable height source and trace its coordinates before Mapping."""
    chain = []
    output = connected_output(height)
    while output:
        shader = UsdShade.Shader(output.GetPrim())
        identifier = shader.GetIdAttr().Get() if shader else ""
        if not identifier or output in chain:
            break
        chain.append(output)
        procedural = re.match(r"ND_(?:fractal3d|(?:noise|cellnoise|worleynoise)[23]d)_", identifier)
        if procedural or identifier.startswith(("ND_image_", "ND_triplanarprojection_")):
            spatial = (
                procedural[0].endswith("3d_") if procedural
                else identifier.startswith("ND_triplanarprojection_")
            )
            coordinate_name = "position" if spatial else "texcoord"
            sample_input = shader.GetInput(coordinate_name)
            coordinate = connected_output(sample_input)
            source_kind = "procedural" if procedural else "image"
            if not coordinate and (not sample_input or not sample_input.HasConnectedSource()):
                if (spatial and not procedural) or (sample_input and sample_input.Get() is not None):
                    break
                return chain, shader.GetPath(), coordinate_name, None, "object" if spatial else "uv", source_kind
            while coordinate and coordinate not in chain:
                node = UsdShade.Shader(coordinate.GetPrim())
                kind = node.GetIdAttr().Get() if node else ""
                if kind == ("ND_position_vector3" if spatial else "ND_texcoord_vector2"):
                    space = node.GetInput("space")
                    space = (space.Get() or "object") if spatial else "uv"
                    if space not in ("object", "world", "uv"):
                        break
                    return chain, shader.GetPath(), coordinate_name, coordinate, space, source_kind
                match = re.fullmatch(
                    r"ND_(add|subtract|multiply|divide|rotate3d|convert)_(?:vector[23])(?:FA|_vector[23])?",
                    kind or "",
                )
                if not match:
                    break
                chain.append(coordinate)
                name = "in" if match[1] in ("rotate3d", "convert") else "in1"
                coordinate = connected_output(node.GetInput(name))
            break
        if not (identifier.startswith("ND_extract_") or re.fullmatch(r"ND_convert_\w+_float", identifier)
                or identifier in ("ND_remap_float", "ND_clamp_float")):
            break
        if any(port.GetBaseName() != "in" and port.HasConnectedSource() for port in shader.GetInputs()):
            break
        output = connected_output(shader.GetInput("in"))
    return None


def rebuild_bump(bump, height_to_normal, filter_width):
    """Differentiate a projected height and perturb the incoming world-space normal."""
    height = height_to_normal.GetInput("in")
    chain_info = bump_sampling_chain(height)
    if chain_info is None:
        return None
    chain, sample_path, coordinate_name, coordinate, space, source_kind = chain_info
    spatial = space != "uv"
    strength = height_to_normal.GetInput("scale")
    distance = bump.GetInput("scale")
    if not strength or not distance or height.GetTypeName() != Sdf.ValueTypeNames.Float:
        return None

    stage = bump.GetPrim().GetStage()
    path = bump.GetPath()
    parent = path.GetParentPath()
    types = Sdf.ValueTypeNames
    coords_type, vec, suffix = (types.Float3, Gf.Vec3f, "vector3") if spatial else (types.Float2, Gf.Vec2f, "vector2")
    if any(out.GetPrim().GetPath().GetParentPath() != parent for out in chain):
        return None
    index_attr = UsdShade.Shader(coordinate.GetPrim()).GetInput("index") if coordinate and not spatial else None
    uv_index = (index_attr.Get() if index_attr else None) or 0

    def make_node(name, identifier, inputs=(), output_type=types.Float3):
        node = UsdShade.Shader.Define(stage, parent.AppendChild(path.name + "_SimReadyBump_" + name))
        node.CreateIdAttr(identifier)
        for key, value_type, value in inputs:
            port = node.CreateInput(key, value_type)
            if isinstance(value, UsdShade.Output):
                if not port.ConnectToSource(value):
                    raise ValueError(f"Cannot connect {port.GetAttr().GetPath()}")
            elif isinstance(value, UsdShade.Input):
                copy_normal_input(port, value)
            else:
                port.Set(value)
        return node.CreateOutput("out", output_type)

    def binary(name, operation, left, right, left_type=types.Float3, right_type=types.Float3,
               output_type=types.Float3):
        return make_node(name, "ND_" + operation, (
            ("in1", left_type, left), ("in2", right_type, right),
        ), output_type)

    if coordinate is None:
        if spatial:
            coordinate = make_node("Position", "ND_position_vector3", (("space", types.String, space),))
        else:
            coordinate = make_node("UV", "ND_texcoord_vector2", (), types.Float2)
    # Blender uses a pixel-dependent filter width. Use a small symmetric step
    # in source coordinates, so the existing Mapping also transforms the offsets.
    step = max(0.0001, min(0.01, filter_width / 256.0))

    def height_sample(axis, direction, name):
        offset = vec(*(step * direction if i == axis else 0.0 for i in range(3 if spatial else 2)))
        shifted = binary(name + "Offset", "add_" + suffix, coordinate, offset, coords_type, coords_type, coords_type)
        replacements = {coordinate.GetAttr().GetPath(): shifted}
        for i, output in enumerate(reversed(chain)):
            shader = UsdShade.Shader(output.GetPrim())
            node_inputs = []
            implicit_coordinate = shader.GetPath() == sample_path and not connected_output(shader.GetInput(coordinate_name))
            for source in shader.GetInputs():
                if implicit_coordinate and source.GetBaseName() == coordinate_name:
                    continue
                linked = connected_output(source)
                replacement = replacements.get(linked.GetAttr().GetPath()) if linked else None
                node_inputs.append((source.GetBaseName(), source.GetTypeName(), replacement or source))
            if implicit_coordinate:
                node_inputs.append((coordinate_name, coords_type, shifted))
            copied = make_node(name + str(i), shader.GetIdAttr().Get(), node_inputs, output.GetTypeName())
            copy_shader = UsdShade.Shader(copied.GetPrim())
            for original in shader.GetInputs():
                color_space = original.GetAttr().GetColorSpace()
                if color_space:
                    copy_shader.GetInput(original.GetBaseName()).GetAttr().SetColorSpace(color_space)
            replacements[output.GetAttr().GetPath()] = copied
        return copied

    slopes = []
    for i, axis in enumerate("xyz" if spatial else "uv"):
        low = height_sample(i, -1, axis + "Low")
        high = height_sample(i, 1, axis + "High")
        difference = binary(axis + "Diff", "subtract_float", high, low, types.Float, types.Float, types.Float)
        slopes.append(binary(axis + "Slope", "multiply_float", difference, 0.5 / step, types.Float, types.Float, types.Float))

    base = bump.GetInput("normal")
    if not base or (not base.HasConnectedSource() and base.Get() is None):
        base = make_node("Base", "ND_normal_vector3", (("space", types.String, "world"),))
    normal = make_node("Normal", "ND_normalize_vector3", (("in", types.Float3, base),))
    if spatial:
        gradient = make_node("Gradient", "ND_combine3_vector3", tuple(
            ("in" + str(i), types.Float, slope) for i, slope in enumerate(slopes, 1)
        ))
        if space == "object":
            gradient = make_node("WorldGradient", "ND_transformnormal_vector3", (
                ("in", types.Float3, gradient),
                ("fromspace", types.String, space), ("tospace", types.String, "world"),
            ))
    else:
        gradients = []
        for name, slope in zip(("tangent", "bitangent"), slopes):
            basis = make_node(name, "ND_" + name + "_vector3", (
                ("space", types.String, "world"), ("index", types.Int, uv_index),
            ))
            gradients.append(binary(name + "Gradient", "multiply_vector3FA", basis, slope, types.Float3, types.Float))
        gradient = binary("Gradient", "add_vector3", *gradients)

    along_normal = binary("AlongNormal", "dotproduct_vector3", gradient, normal, output_type=types.Float)
    perpendicular = binary("NormalGradient", "multiply_vector3FA", normal, along_normal, types.Float3, types.Float)
    tangent_gradient = binary("SurfaceGradient", "subtract_vector3", gradient, perpendicular)
    perturbation = binary("Offset", "multiply_vector3FA", tangent_gradient, distance, types.Float3, types.Float)
    perturbed = binary("Perturbed", "subtract_vector3", normal, perturbation)
    direction = make_node("Direction", "ND_normalize_vector3", (("in", types.Float3, perturbed),))
    result = make_node("Strength", "ND_mix_vector3", (
        ("fg", types.Float3, direction), ("bg", types.Float3, normal), ("mix", types.Float, strength),
    ))
    for port in bump.GetInputs():
        bump.GetPrim().RemoveProperty(port.GetAttr().GetName())
    bump.GetIdAttr().Set("ND_normalize_vector3")
    bump.CreateInput("in", types.Float3).ConnectToSource(result)
    return source_kind


def repair_bumps(stage):
    repaired = {"image_bumps": 0, "procedural_bumps": 0}
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        fields = read_simready_properties(prim, "bump")
        if not fields or not has_materialx_surface(prim):
            continue
        if fields.pop("version", None) != 1:
            raise ValueError(f"Unsupported bump tags at {prim.GetPath()}")
        entries = {}
        for key, value in fields.items():
            index, _, field = key.partition(":")
            entries.setdefault(index, {})[field] = value

        candidates = []
        for child in Usd.PrimRange(prim):
            bump = UsdShade.Shader(child)
            if not bump or bump.GetIdAttr().Get() != "ND_normalmap_float":
                continue
            source = connected_output(bump.GetInput("in"))
            height = UsdShade.Shader(source.GetPrim()) if source else None
            if height and height.GetIdAttr().Get() == "ND_heighttonormal_vector3":
                candidates.append((bump, height))
        for entry in entries.values():
            name = re.escape(Tf.MakeValidIdentifier(entry["node_name"]))
            matches = [(bump, height) for bump, height in candidates
                       if re.fullmatch(rf"bnode_\d*_{name}", bump.GetPrim().GetName())]
            if not matches:
                matches = [(bump, height) for bump, height in candidates
                           if re.fullmatch(rf"bnode_\d*_{name}_\d{{3,}}", bump.GetPrim().GetName())]
            if len(matches) != 1:
                print(f"Bump skipped at {prim.GetPath()}: could not uniquely match {entry['node_path']}.")
                continue
            bump, height = matches[0]
            source_kind = rebuild_bump(bump, height, entry.get("filter_width", 0.1))
            if source_kind:
                print(f"MaterialX {source_kind} bump rebuilt: {bump.GetPath()}")
                repaired[source_kind + "_bumps"] += 1
            else:
                print(f"Bump skipped at {bump.GetPath()}: height must trace to a supported image or procedural noise.")
    return repaired


def repair_world_light(stage, override=None):
    layer = stage.GetRootLayer()
    asset = layer.customLayerData.get('blenderWorldEnvironment')
    if override:
        asset = override.resolve(strict=True).as_posix()
    domes = [p for p in stage.Traverse() if p.IsA(UsdLux.DomeLight)]
    if not asset and not domes:
        return
    root = stage.GetDefaultPrim()
    base = root.GetPath() if root else Sdf.Path.absoluteRootPath
    path = base.AppendChild('env_light')
    prim = next((p for p in domes if p.GetPath() == path), None)
    if not prim and len(domes) == 1:
        prim = domes[0]
    if not prim and (domes or stage.GetPrimAtPath(path)):
        print('World HDR skipped: ambiguous lights or occupied env_light path.')
        return
    if asset and not (Path(layer.realPath).parent / asset).is_file():
        print(f'World HDR missing: {asset}')
        asset = None
    if not prim and not asset:
        return
    light = UsdLux.DomeLight(prim) if prim else UsdLux.DomeLight.Define(stage, path)
    texture = light.GetTextureFileAttr().Get()
    if asset and (override or not texture or not texture.resolvedPath):
        light.CreateTextureFileAttr().Set(Sdf.AssetPath(asset))
    if asset and (override or light.GetTextureFormatAttr().Get() == 'automatic'):
        light.CreateTextureFormatAttr().Set('latlong')
    if not light.GetExposureAttr().GetNumTimeSamples():
        light.CreateExposureAttr().Set(10.0)
    if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z:
        if not prim:
            light.AddRotateXYZOp().Set(Gf.Vec3f(0, 0, 90))
        elif prim.GetName() == 'env_light':
            # Drop Blender's extra X quarter turn for Isaac's Z-up dome.
            rot = prim.GetAttribute('xformOp:rotateXYZ')
            v = rot.Get() if rot and not rot.GetNumTimeSamples() else None
            if v is not None and abs(v[0]-90) < 1e-4 and abs(v[1]) < 1e-4:
                rot.Set(Gf.Vec3f(0, 0, v[2]))
    print(f'World DomeLight {light.GetPath()} {light.GetTextureFileAttr().Get()} exposure={light.GetExposureAttr().Get()}')


def repair_prototype_scopes(stage):
    """Define Blender's local PointInstancer prototype containers only."""
    layer = stage.GetRootLayer()
    repairs = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.PointInstancer) or prim.IsInstance():
            continue
        path = prim.GetPath().AppendChild("Prototypes")
        spec = layer.GetPrimAtPath(path)
        if not spec or spec.specifier != Sdf.SpecifierOver or spec.typeName:
            continue
        parent = stage.GetPrimAtPath(path)
        if not parent or parent.IsDefined() or parent.GetTypeName() or not parent.IsActive():
            continue
        for target in UsdGeom.PointInstancer(prim).GetPrototypesRel().GetTargets():
            if target.GetParentPath() != path:
                continue
            child = stage.GetPrimAtPath(target)
            if child and child.IsActive() and child.GetSpecifier() == Sdf.SpecifierDef:
                repairs[path] = target
                break

    # Recompose only after traversal. Keep all references and point data intact.
    with Usd.EditContext(stage, layer):
        for path, target in repairs.items():
            UsdGeom.Scope.Define(stage, path)
            if not stage.GetPrimAtPath(target).IsDefined():
                raise RuntimeError(f"Prototype still undefined after scope repair: {target}")
    return len(repairs)


def write_copy(source, destination, *, repair_materialx=False, world_hdr=None):
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.parent != destination.parent or source.suffix != destination.suffix:
        raise ValueError("Write the output beside the source with the same USD extension, so relative assets stay resolvable.")
    if destination.exists():
        raise FileExistsError(destination)

    with tempfile.NamedTemporaryFile(
        dir=source.parent, prefix=".wafer_prepare_", suffix=source.suffix, delete=False
    ) as out:
        temporary = Path(out.name)
    stage = None
    try:
        shutil.copyfile(source, temporary)
        stage = Usd.Stage.Open(str(temporary))
        if not stage:
            raise ValueError(f"Cannot open USD: {source}")
        counts = author(stage)
        repair_world_light(stage, world_hdr)
        counts.update(materialx_surface_outputs=0, box_textures=0, object_normals=0,
                      image_bumps=0, procedural_bumps=0, rtx_materials=0)
        if repair_materialx:
            counts["materialx_surface_outputs"] = repair_materialx_surface_outputs(stage)
            counts["box_textures"] = len(repair_projections(stage))
            counts["object_normals"] = repair_object_normals(stage)
            counts.update(repair_bumps(stage))
            counts["rtx_materials"] = repair_rtx_normal_materials(stage)
        counts["prototype_scopes"] = repair_prototype_scopes(stage)
        if not stage.GetRootLayer().Save():
            raise IOError(f"Could not save USD: {temporary}")
        stage = None
        temporary.rename(destination)
    finally:
        stage = None
        temporary.unlink(missing_ok=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--world-hdr", type=Path, help="Explicit environment map for older exports without World metadata.")
    parser.add_argument("--repair-materialx", action="store_true",
                        help="Opt in to legacy MaterialX repairs. Defaults to leaving materials unchanged.")
    args = parser.parse_args()
    source = args.source.resolve()
    destination = args.output.resolve() if args.output else source.with_stem(source.stem + "_physics")
    counts = write_copy(source, destination, repair_materialx=args.repair_materialx, world_hdr=args.world_hdr)
    summary = (
        f"Saved {destination}: {counts['articulations']} playback articulations, "
        f"{counts['prismatic']} prismatic, {counts['revolute']} revolute, "
        f"{counts['position_samples']} joint position samples. "
        f"{counts['prototype_scopes']} PointInstancer prototype scopes repaired. "
    )
    if not args.repair_materialx:
        print(summary + "MaterialX repairs skipped. Materials unchanged.", flush=True)
        return
    print(
        summary +
        f"{counts['materialx_surface_outputs']} MaterialX surface connections repaired, "
        f"{counts['box_textures']} MaterialX Box textures repaired, "
        f"{counts['object_normals']} MaterialX object normals rebuilt, "
        f"{counts['image_bumps']} MaterialX image bumps rebuilt, "
        f"{counts['procedural_bumps']} MaterialX procedural bumps rebuilt, "
        f"{counts['rtx_materials']} RTX compatibility surfaces",
        flush=True,
    )


if __name__ == "__main__":
    main()
