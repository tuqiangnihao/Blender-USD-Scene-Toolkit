# Blender USD Scene Toolkit

**Convert a Blender industrial animation into an OpenUSD scene with editable motion, material textures and inspectable joint data.** The wafer inspection example follows a transfer arm and its linear stages through a pick-and-place sequence.

<p align="center">
  <img width="720" src="../assets/wafer.gif" alt="Wafer transfer arm and inspection stages in motion">
</p>

[中文](../README.md) · [USDC with textures](https://github.com/tuqiangnihao/Blender-USD-Scene-Toolkit/releases/download/v1.0.0/wafer_test_prepared_02_physics.zip) · [Blender scene](https://github.com/tuqiangnihao/Blender-USD-Scene-Toolkit/releases/download/v1.0.0/wafer_test.blend) · [Add-on ZIP](https://github.com/tuqiangnihao/Blender-USD-Scene-Toolkit/releases/download/v1.0.0/usd_scene_toolkit.zip) · [Source ZIP](https://github.com/tuqiangnihao/Blender-USD-Scene-Toolkit/archive/refs/heads/main.zip)

*Accelerated Blender preview sampled every sixth frame. The camera and studio floor were added for the preview only.*

## Inspect the finished scene

1. Extract the entire [scene archive](https://github.com/tuqiangnihao/Blender-USD-Scene-Toolkit/releases/download/v1.0.0/wafer_test_prepared_02_physics.zip). Keep `preview_texture/` and `textures/` next to `wafer_test_prepared_02_physics.usdc`. The archive includes all 17 external assets, including the HDR environment.
2. Open the USDC in Isaac Sim or usdview. Select `/root` and press **F** to frame it. Scrub frames **1–464** and follow the gripper, slide and carrier.
3. Under `/Wafer_Joints/Armature_003` select `MOTION_Armature_003_Bone_007_Joint`. Compare `state:linear:physics:position` with the motion. This slide has **143 samples** spanning approximately **655 mm**.

**Playback and simulation** — Xform animation drives the demonstration. Rigid bodies, joints and articulation solving are disabled to avoid conflicting motion. Slide limits describe the range observed in the animation. Before enabling dynamics, check mechanical limits, collision shapes, masses and drives against equipment specifications and decide how control will transition from animation to physics.

| Check | Result |
| --- | --- |
| Scene | 507 meshes, 20 materials |
| Motion | 3 articulations, 7 prismatic joints, 7 revolute joints |
| Timing and units | 25 time codes per second, meters, Z up |
| Position data | 1,278 samples with matching Xform playback times |

## Reproduce the conversion

Use the add-on ZIP for interactive preparation. The source ZIP also includes headless preparation, USD post-processing and verification. Extract the source, create an empty `demo/` folder at the repository root and place [wafer_test.blend](https://github.com/tuqiangnihao/Blender-USD-Scene-Toolkit/releases/download/v1.0.0/wafer_test.blend) inside. The distributed scene contains packed images. Local CAD source paths have been removed.

### External Python environment

Run PowerShell from the repository root. Tested on Windows with Blender 5.2.2, Python 3.12 and an NVIDIA RTX 5070 Ti. Step 6 uses NVIDIA Warp and CUDA in a separate Python process.

```powershell
py -3.12 -m venv "$HOME\.usd-scene-toolkit"
$py = "$HOME\.usd-scene-toolkit\Scripts\python.exe"
& $py -m pip install -r requirements-gpu.txt
```

For another environment, set `USD_TEXTURE_PYTHON` to the full interpreter path before launching Blender from the same terminal. USD-only processing and verification need just `requirements.txt`. Viewing the finished scene requires neither setup.

### Headless workflow

Adjust the Blender executable path. The background script loads the add-on directly from the source tree.

```powershell
$blender = "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
& $blender -b --factory-startup --disable-autoexec .\demo\wafer_test.blend --python-exit-code 1 -P .\examples\prepare_scene.py
if ($LASTEXITCODE) { throw "Scene preparation failed" }
& $py .\src\author_wafer_joints.py .\demo\wafer_test_prepared.usdc
if ($LASTEXITCODE) { throw "Joint authoring failed" }
& $py .\examples\verify_scene.py .\demo\wafer_test_prepared_physics.usdc --wafer
```

The Blender command writes `_prepared.blend` and `_prepared.usdc`. Post-processing creates the sibling `_physics.usdc`. The final command checks dependencies, joint connections, playback samples and example counts. Repeated runs may add a suffix such as `_02`. Use the actual filenames in the last two commands. The published scene retains its original `_02` suffix.

### Interactive workflow

Go to **Edit → Preferences → Add-ons → Install from Disk**, select the add-on ZIP and enable **USD 场景准备**. Open a saved scene in Object Mode and press **N → USD 准备**. Check render visibility in the active view layer. Run the seven steps in order.

| Step | What it does and why |
| --- | --- |
| 1. Create a working copy | Create a sibling scene and take snapshots in `.usd_prepare_history` before steps 2–7. The arrow next to step 3 restores the scene from before that step. Keep separate backups of external textures. |
| 2. Convert mechanical motion | Transfer rigid bone motion to empties that export as Xforms. Parts mounted on the same slide can share its motion while gripper fingers retain local animation. |
| 3. Prepare meshes and hierarchy | Apply ordinary modifiers and remove redundant empties. Use collections ending in `_Modifier_Animation` to protect modifier-driven motion. |
| 4. Apply static scale | Handle static scale outside the 0.1–10 range while keeping animated scale. The export hook corrects local transforms on static children to reduce drift under scaled parents. |
| 5. Clean names and materials | Remove disconnected nodes, bypass shader bevels and handle transparency and emission masks separately to preserve material intent. |
| 6. Triangulate and process UVs and textures | Evaluate supported shader inputs on the GPU and encode object-space box projection as face UVs for USD Preview Surface. |
| 7. Tag joints | Identify single-axis slides and fixed-axis rotations. Store the parent body, axis, anchor and position samples as custom properties. Keep other motion as ordinary animation. |

<p align="center">
  <img width="720" src="../assets/detail.jpg" alt="Gripper and wafer stages at frame 274">
</p>

### Export and author joints

Keep the add-on enabled. Export USDC with animation, custom properties, UVs, normals, USD Preview Surface, textures and relative paths. Disable Merge Parent Xform. See [prepare_scene.py](../examples/prepare_scene.py) for the complete options. After a manual export, run the post-processing and verification commands above.

For a slide, the script reads `userProperties:simready:joint:*`, resolves the two bodies, converts the axis and anchor to local joint frames and creates a `PhysicsPrismaticJoint`. Joint position samples and the moving body's translation track let you compare numerical data and visible motion frame by frame. Revolute joints record angular positions. Confirm mechanical stops separately.

## Materials and scope

- The GPU worker evaluates supported Principled BSDF input chains. Standard output is 2K, with 4K for selected high-frequency normals. The worker retains supported ramps and ranges in the height input and uses bump strength and distance to compute OpenGL tangent-space normals. Normals use 16-bit PNG, ordinary color and roughness use JPEG, masks use PNG and bright emission can use EXR.
- Review `USD_Preview_Report` in Blender's Text Editor. Inspect box seams, procedural noise and texture scale on shared materials. The example computed 16 maps and updated UVs on 234 meshes.
- This workflow targets rigid mechanical assemblies. Deforming skins, coupled multi-axis mechanisms and arbitrary shader graphs require individual review. Omit `--wafer` for basic dependency checks on other self-contained scenes.

## Repository

| Path | Purpose |
| --- | --- |
| [src/usd_scene_toolkit/](../src/usd_scene_toolkit/) | Blender add-on, shader parser and GPU worker |
| [src/author_wafer_joints.py](../src/author_wafer_joints.py) | USD joints, playback transforms and environment |
| [examples/](../examples/) | Background conversion and scene checks |
| [tools/package_addon.py](../tools/package_addon.py) | Build `dist/usd_scene_toolkit.zip` |
| [Release](https://github.com/tuqiangnihao/Blender-USD-Scene-Toolkit/releases/tag/v1.0.0) | Blender source scene, USDC package, add-on and SHA-256 checksums |
