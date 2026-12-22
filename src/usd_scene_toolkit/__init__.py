bl_info = {
    "name": "USD 场景准备",
    "author": "tuqiangnihao",
    "version": (1, 5, 6),
    "blender": (5, 2, 0),
    "location": "3D 视图 > 侧栏 > USD 准备",
    "description": "分步转换机械动画、整理场景并写入 USD 导出标签",
    "category": "Import-Export",
}

from .prepare_test_blender import register, unregister
