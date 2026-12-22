"""Run through Blender in background mode on a saved scene. Creates a sibling copy."""
import bpy
from pathlib import Path
import sys

def prepare():
    source = Path(bpy.data.filepath)
    if not source.is_file() or source.suffix.lower() != ".blend":
        raise RuntimeError("Open a saved .blend")
    if bpy.context.mode != 'OBJECT':
        raise RuntimeError("Save the scene in Object Mode first")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    import usd_scene_toolkit as toolkit
    toolkit.register()
    try:
        for step in range(1,8):
            status = bpy.ops.wafer.confirm_prepare_step('EXEC_DEFAULT', step=step)
            if status != {'FINISHED'}:
                raise RuntimeError(f"Step {step} failed: {status}")
        output = Path(bpy.data.filepath).with_suffix('.usdc')
        if output.exists():
            raise FileExistsError(output)
        status = bpy.ops.wm.usd_export(
            filepath=str(output), export_animation=True, root_prim_path="/root",
            export_custom_properties=True, custom_properties_namespace="userProperties",
            evaluation_mode="RENDER", export_materials=True, generate_preview_surface=True,
            export_textures_mode='NEW', overwrite_textures=False, relative_paths=True,
            export_uvmaps=True, export_normals=True, merge_parent_xform=False,
            use_instancing=False, export_cameras=False, export_lights=True,
            convert_world_material=False, export_armatures=False, export_shapekeys=False)
        if status != {'FINISHED'}:
            raise RuntimeError(f"Export failed: {status}")
        print("Exported",output,flush=True)
    finally:
        toolkit.unregister()

if __name__ == '__main__':
    prepare()
