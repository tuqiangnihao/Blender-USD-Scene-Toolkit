# Blender USD Scene Toolkit

**将 Blender 里的工业设备动画转成可在 OpenUSD 中回放、检查和继续编辑的场景。** 以晶圆检测设备为例，保留机械臂的取放轨迹和滑台行程，把材质节点计算结果转成贴图，并将运动轴、关节位置和行程写入 USD。

<p align="center">
  <img width="70%" src=1280X1280.PNG alt="场景演示">
</p>

<p align="center">
  <img width="50%" src=assets/Snipaste_2026-12-22_19-41-34.jpg alt="场景演示">
</p>

[English](docs/README.en.md) · [下载 USDC 与贴图](https://github.com/tuqiangnihao/Blender-USD-Scene-Toolkit/releases/download/v1.0.0/wafer_test_prepared_02_physics.zip) · [下载 Blender 工程](https://github.com/tuqiangnihao/Blender-USD-Scene-Toolkit/releases/download/v1.0.0/wafer_test.blend) · [安装插件](https://github.com/tuqiangnihao/Blender-USD-Scene-Toolkit/releases/download/v1.0.0/usd_scene_toolkit.zip) · [源代码 ZIP](https://github.com/tuqiangnihao/Blender-USD-Scene-Toolkit/archive/refs/heads/main.zip)



## 直接查看晶圆检测设备

1. 完整解压 [场景包](https://github.com/tuqiangnihao/Blender-USD-Scene-Toolkit/releases/download/v1.0.0/wafer_test_prepared_02_physics.zip)。将 `preview_texture/`、`textures/` 和 `wafer_test_prepared_02_physics.usdc` 放在同一目录，保留子目录结构。包内含全部 **17 个外部资源**，包括环境光 HDR。
2. 在 Isaac Sim 或 usdview 打开 USDC，选中 `/root` 按 **F** 聚焦。拖动时间轴查看第 **1 到 464 帧**，观察机械臂取放时，夹爪、滑轨和承载台是否同步。
3. 展开 `/Wafer_Joints` 查看关节。在 `Armature_003` 下选择 `MOTION_Armature_003_Bone_007_Joint`，对照滑台动作查看 `state:linear:physics:position`。这条滑轨有 **143 个采样**，从 0 到约 **655 mm**。

**播放与物理求解**　示例由 Xform 动画回放。刚体、关节与关节系统的物理解算默认关闭，避免与原动画争夺部件位置。滑动限位取自动画覆盖范围。用于动力学仿真前，仍要按设备规格核对机械限位、碰撞体、质量和驱动参数，并处理好动画与驱动的切换。

| 成品检查项 | 结果 |
| --- | --- |
| 几何与材质 | 507 个 Mesh，20 个材质 |
| 运动结构 | 3 组关节系统，7 个滑动关节，7 个旋转关节 |
| 时间与单位 | 每秒 25 个时间码，米，Z 轴向上 |
| 关节位置 | 1,278 个采样，与对应 Xform 的回放采样时间一致 |

## 从 Blender 工程复现

[插件 ZIP](https://github.com/tuqiangnihao/Blender-USD-Scene-Toolkit/releases/download/v1.0.0/usd_scene_toolkit.zip) 用于在 Blender 内分步操作。[源码包](https://github.com/tuqiangnihao/Blender-USD-Scene-Toolkit/archive/refs/heads/main.zip) 还包含后台处理、USD 后处理和验证脚本。下载 [wafer_test.blend](https://github.com/tuqiangnihao/Blender-USD-Scene-Toolkit/releases/download/v1.0.0/wafer_test.blend) 后放到解压的源码根目录下新建的 `demo/` 中。发布版已打包工程所需的图像，移除了本机 CAD 来源路径。

### 配置外部 Python

在源码根目录启动 PowerShell。测试环境为 Windows、Blender 5.2.2、Python 3.12、NVIDIA RTX 5070 Ti。第 6 步使用 NVIDIA Warp 和 CUDA，在独立 Python 进程中计算贴图。

```powershell
py -3.12 -m venv "$HOME\.usd-scene-toolkit"
$py = "$HOME\.usd-scene-toolkit\Scripts\python.exe"
& $py -m pip install -r requirements-gpu.txt
```

使用其他环境时，先将 `USD_TEXTURE_PYTHON` 设为解释器的完整路径，再从同一个终端启动 Blender。只运行 USD 后处理和验证时，安装 `requirements.txt` 即可。单独浏览成品无需安装这些 Python 依赖。

### 后台完整运行

将 `$blender` 改为本机路径。首次运行使用空的工作目录，里面只放 `wafer_test.blend`。后台脚本会直接加载仓库源码。

```powershell
$blender = "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
& $blender -b --factory-startup --disable-autoexec .\demo\wafer_test.blend --python-exit-code 1 -P .\examples\prepare_scene.py
if ($LASTEXITCODE) { throw "Scene preparation failed" }
& $py .\src\author_wafer_joints.py .\demo\wafer_test_prepared.usdc
if ($LASTEXITCODE) { throw "Joint authoring failed" }
& $py .\examples\verify_scene.py .\demo\wafer_test_prepared_physics.usdc --wafer
```

第一条命令生成 `_prepared.blend` 和 `_prepared.usdc`。第二条在同目录生成 `_physics.usdc`。第三条检查资源引用、关节连接、播放采样与示例统计。重复运行时副本会带 `_02` 等编号，请按实际输出调整后两条命令。下载的成品保留了原工程的 `_02` 编号。

### 交互操作与七步设计

在 Blender **编辑 → 偏好设置 → 插件 → 从磁盘安装** 中选择插件 ZIP，启用 **USD 场景准备**。打开已保存的工程，在物体模式按 **N → USD 准备**。检查当前视图层的渲染可见范围，按顺序执行。

| 步骤 | 处理方式与目的 |
| --- | --- |
| 1. 建立处理副本 | 在源文件旁生成工作副本。第 2 至 7 步执行前在 `.usd_prepare_history` 保存快照。发现第 3 步有问题时，可用该行的回退按钮恢复到第 3 步之前。外部贴图需另行保留。 |
| 2. 转换机械动画 | 将刚性骨骼的运动转到空物体，导出后成为 Xform。装在同一滑台上的零件共用父级运动，夹爪自身的开合动画仍可保留。 |
| 3. 整理网格和层级 | 应用普通修改器，清理冗余空层级。仍靠修改器驱动的部件可放在名称以 `_Modifier_Animation` 结尾的集合中，避免定格。 |
| 4. 应用静态缩放 | 处理父子链中超出 0.1 至 10 范围的静态缩放，保留动画缩放。导出时校正静态子件的局部变换，减少小比例父级下的装配偏移。 |
| 5. 规范命名和清理材质 | 清理孤立节点、旁路着色器倒角，单独处理透明与发光混合遮罩，降低转换时误读材质分支的风险。 |
| 6. 三角化、UV 和 GPU 贴图 | 将支持的颜色、粗糙度、法线等节点运算写成贴图，将物体坐标下的方盒投射转为逐面 UV，让 USD Preview Surface 可以读取。 |
| 7. 写入关节和限位标签 | 从相对运动识别单轴滑动和定轴旋转，把父体、轴向、锚点与位置采样写入物体自定义属性。其他动画保留为普通变换。 |

<p align="center">
  <img width="720" src="assets/wafer.gif" alt="wafertest">
</p>

### 导出和写入 USD 关节

保持插件启用。导出 USDC 时开启**动画、自定义属性、UV、法线、USD Preview Surface 和相对路径**，导出贴图，关闭合并父级 Xform。完整导出参数见 [prepare_scene.py](examples/prepare_scene.py)。交互操作导出后，再运行上面的 `author_wafer_joints.py` 和验证命令。

以滑台为例，脚本读取 `userProperties:simready:joint:*`，找到固定侧和运动侧，将轴向和锚点换算成两个刚体各自的局部坐标，再写入 `PhysicsPrismaticJoint`。脚本同时记录关节位置和运动侧的平移曲线。这样既能在时间轴上看动作，也能逐帧核对数值。旋转关节记录角度，实际机械硬限位需另行确认。

## 材质和适用范围

- 贴图计算读取受支持的 Principled BSDF 输入链。常规输出为 2K，部分高频法线为 4K。转换器沿用高度输入中已有的色阶和映射，结合凹凸强度与距离生成 OpenGL 切线空间法线。法线用 16 位 PNG，普通颜色和粗糙度用 JPEG，透明遮罩用 PNG，超出常规范围的发光用 EXR。
- 在 Blender 文本编辑器中查看 `USD_Preview_Report`。优先复查方盒投射接缝、程序化噪声和共享材质的纹理尺度。本例重新计算了 16 张贴图，更新了 234 个网格的 UV。
- 这套流程适合刚性机械装配。软体蒙皮、多轴耦合机构和任意着色器网络都需要人工检查。`--wafer` 只用于此发布示例，检查其他自包含场景时去掉这个参数。

## 仓库文件

| 路径 | 用途 |
| --- | --- |
| [src/usd_scene_toolkit/](src/usd_scene_toolkit/) | Blender 插件、材质解析与 GPU 纹理计算 |
| [src/author_wafer_joints.py](src/author_wafer_joints.py) | 读取属性并写入 USD 关节、回放变换和环境光 |
| [examples/](examples/) | 后台运行与场景验证 |
| [tools/package_addon.py](tools/package_addon.py) | 从源码生成 `dist/usd_scene_toolkit.zip` |
| [发布页](https://github.com/tuqiangnihao/Blender-USD-Scene-Toolkit/releases/tag/v1.0.0) | 工程、成品场景、插件及 SHA-256 校验值 |
