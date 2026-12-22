"""Blender-side USD Preview material compiler. No render or UV bake."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from collections import defaultdict
import bpy
from mathutils import Euler
import numpy as np

SIZE = 2048
HIGH_FREQ_NORMAL_SIZE = 4096
# At most four texels per noise cell on the 2K grid.
HIGH_FREQ_THRESHOLD = SIZE / 4
PYTHON = Path(os.environ.get('USD_TEXTURE_PYTHON', str(Path.home() / '.usd-scene-toolkit' / 'Scripts' / 'python.exe')))
WORKER = Path(__file__).resolve().with_name('usd_texture_gpu.py')
UV_NAME = 'USDPreviewUV'
MARK = 'USD Preview · '
KINDS = {'Base Color':'basecolor', 'Roughness':'roughness', 'Metallic':'metallic',
         'Normal':'normal_gl', 'Coat Normal':'coat_normal_gl', 'Alpha':'alpha',
         'Emission Color':'emission', 'Emission Strength':'emission'}
MATH = {'ADD','SUBTRACT','MULTIPLY','MULTIPLY_ADD','DIVIDE','MINIMUM','MAXIMUM',
        'LESS_THAN','GREATER_THAN','ABSOLUTE','POWER'}


class Unsupported(Exception):
    pass


def require(ok, reason):
    if not ok:
        raise Unsupported(reason)


def source(sock):
    while sock.is_linked:
        link = sock.links[0]
        require(not link.is_muted and link.is_valid and not link.from_node.mute, '静音或无效连线')
        if link.from_node.type != 'REROUTE':
            return link.from_socket
        sock = link.from_node.inputs[0]
    return None


def fixed(sock):
    require(not sock.is_linked, '动态参数 '+sock.name)
    return sock.default_value


def const(value):
    return ['constant',list(value)[:3] if hasattr(value,'__len__') else [float(value)]*3]


def coord(sock, procedural=False):
    src = source(sock)
    mapping = ()
    if src and src.node.type=='MAPPING':
        node = src.node
        mode = node.vector_type
        require(mode in ('POINT','TEXTURE','VECTOR'), '不支持法向 Mapping')
        mapping = (mode, *(tuple(fixed(i)) for i in list(node.inputs)[1:4]))
        if mapping[1:] == ((0,0,0),(0,0,0),(1,1,1)):
            mapping = ()
        src = source(node.inputs[0])
        require(src, 'Mapping 缺少坐标')
    if not src:
        return ('Generated' if procedural else 'UV','',mapping)
    n = src.node
    if n.type=='UVMAP' and not n.from_instancer:
        return ('UV',n.uv_map,mapping)
    require(n.type=='TEX_COORD' and src.name in ('Object','Generated','UV') and
            not n.from_instancer and not (src.name=='Object' and n.object), '外部或动态坐标')
    return (src.name,'',mapping)


class Graph:
    def __init__(self, mat, inputs):
        self.mat = mat
        self.inputs = inputs
        self.warnings = set()
        self.projection = None
        self.space = None
        self.radial = []
        self.count = 0
        self.vectors = {}
        self.object_normal = False
        self.box_images = set()
        self.box_normals = set()
        self.mix_surface = None
        self.mix_defaults = {}

    def set_coord(self, vec, proj=None, proc=False):
        c = coord(vec,proc)
        # Flat images can be processed in image space. Generated is not the
        # active UV: keep its actual vector link, including any Mapping/reroute.
        if c[0]=='Generated':
            require(not proc and proj=='FLAT','生成坐标仅支持平直图像纹理')
        if c[0] in ('UV','Generated') and self.channel not in self.vectors:
            require(not self.space or self.space[0] in ('UV','Generated'),'混用物体与平直贴图坐标')
            self.space = c
            self.vectors[self.channel] = (vec.links[0].from_socket if vec.is_linked else None, c[0], c[1])
        require(self.space in (None,c), '同材质使用不同坐标或 Mapping')
        self.space = c
        if proj:
            require(self.projection in (None,proj),
                    f'同材质投射不一致（{self.projection} / {proj}），无法共用一套 UV')
            self.projection = proj

    def image(self, node, out):
        self.set_coord(node.inputs[0],node.projection)
        angular = self.space[0]=='Object' and self.projection in ('SPHERE','TUBE')
        require((self.projection in ('FLAT','BOX') or angular) and node.extension=='REPEAT'
                and node.interpolation=='Linear', '非重复、非线性采样或特殊投影')
        if node.projection=='BOX' and node.projection_blend:
            self.warnings.add('Box 混合按主轴近似')
        im = node.image
        require(im and im.source=='FILE' and not im.is_dirty and im.alpha_mode!='PREMUL',
                '缺图、未保存、预乘或动态贴图')
        cs = im.colorspace_settings.name
        require(cs in ('sRGB','Non-Color','Raw','Linear Rec.709'), '特殊色彩空间 '+cs)
        if not im.packed_file:
            path = Path(bpy.path.abspath(im.filepath,library=im.library))
            if not path.is_file() and path.name and path.parent.name.lower()=='textures':
                local = Path(bpy.data.filepath).parent/'textures'/path.name
                if local.is_file():
                    path = local
                    self.warnings.add('源路径失效，改读 //textures/'+path.name)
            require(path.is_file(), '缺少贴图 '+str(path))
        if im not in self.inputs:
            if im.packed_file:
                content = im.packed_file.data
            else:
                content = path.read_bytes()
            key = hashlib.sha256(content).hexdigest()
            self.inputs[im] = (key,content)
        key,_ = self.inputs[im]
        return ['image',[key,cs=='sRGB',out.name=='Alpha']]

    def read(self, sock):
        self.count += 1
        require(self.count<70, '节点链过长')
        out = source(sock)
        if out is None:
            return const(sock.default_value)
        expr = self.node(out)
        if sock.type=='VALUE' and out.type=='RGBA':
            return ['gray',[],expr]
        require(not (sock.type=='VALUE' and out.type=='VECTOR'), '向量隐式转标量')
        return expr

    def node(self,out):
        n = out.node
        t = n.type
        i = n.inputs
        get = self.read
        if t=='TEX_IMAGE':
            return self.image(n,out)
        if t in ('VALUE','RGB'):
            return const(out.default_value)
        if t=='TEX_NOISE':
            dim = n.noise_dimensions
            require(dim in ('2D','3D') and out.name in ('Fac','Factor','Color') and
                    n.noise_type=='FBM' and n.normalize and fixed(i['Distortion'])==0,
                    '仅支持无扭曲、规范化 fBM 系数')
            self.set_coord(i['Vector'],'FLAT' if dim=='2D' else None,True)
            params = [float(fixed(i[k])) for k in ('Scale','Detail','Roughness','Lacunarity')]
            require(0<params[0]<=HIGH_FREQ_NORMAL_SIZE/2 and params[3]>0, '噪波频率超出贴图范围')
            if self.space[0]=='UV':
                self.set_coord(i['Vector'],'FLAT',True)
                mapping = self.space[2]
                z = 0.0
                if mapping and dim=='3D':
                    mode,loc,rot,scale = mapping
                    require(not any(rot[:2]), '噪波 UV 平面存在倾斜')
                    z = loc[2] if mode=='POINT' else -loc[2]/scale[2] if mode=='TEXTURE' else 0.0
                self.warnings.add('UV 噪波使用 Blender 原生采样')
                return ['uv_noise',params+[int(out.name=='Color'),dim,z]]
            self.warnings.add(dim+' 噪波采用周期性二维 fBM 近似')
            return ['noise',params+[int(out.name=='Color')]]
        if ((t=='VECT_MATH' and n.operation=='LENGTH') or
                (t=='TEX_GRADIENT' and n.gradient_type=='SPHERICAL')):
            self.set_coord(i[0],proc=True)
            params = []
            self.radial.append(params)
            length = ['radial',params]
            if t=='VECT_MATH':
                return length
            return ['MAXIMUM',[0],const(0),['SUBTRACT',[0],const(0.999999),length]]
        if t=='MAP_RANGE':
            types = ['LINEAR','SMOOTHSTEP','SMOOTHERSTEP']
            require(n.data_type=='FLOAT' and n.interpolation_type in types,'特殊映射范围')
            p = [fixed(v) for v in list(i)[1:5]]
            require(p[0]!=p[1],'映射范围为零')
            return ['range',p+[int(n.clamp),types.index(n.interpolation_type)],get(i[0])]
        if t=='MATH' and n.operation in MATH:
            return [n.operation,[int(n.use_clamp)],*(get(v) for v in i if v.enabled)]
        if t in ('MIX','MIX_RGB'):
            modes = ['MIX','MULTIPLY','ADD','SUBTRACT','LINEAR_LIGHT','OVERLAY','COLOR']
            rgba = t=='MIX_RGB' or n.data_type=='RGBA'
            require(rgba or n.data_type=='FLOAT','向量混合')
            mode = n.blend_type if rgba else 'MIX'
            require(mode in modes and not getattr(n,'use_alpha',False),'不支持的混合模式 '+mode)
            p = [int(getattr(n,'clamp_factor',True)),int(getattr(n,'clamp_result',False)
                 or getattr(n,'use_clamp',False)),modes.index(mode)]
            return ['mix',p,*(get(v) for v in i if v.enabled)]
        if t=='VALTORGB':
            ramp = n.color_ramp
            methods = ['LINEAR','EASE','CONSTANT']
            require(ramp.color_mode=='RGB' and ramp.interpolation in methods,'特殊颜色渐变')
            p = [methods.index(ramp.interpolation),len(ramp.elements)]
            for e in ramp.elements:
                p.extend([e.position,*([e.color[3]]*3 if out.name=='Alpha' else e.color[:3])])
            return ['ramp',p,get(i[0])]
        if t=='INVERT':
            return ['invert',[],get(i[1]),get(i[0])]
        if t=='GAMMA':
            return ['gamma',[],get(i[0]),get(i[1])]
        if t=='HUE_SAT':
            return ['hsv',[fixed(v) for v in list(i)[:4]],get(i['Color'])]
        if t=='SEPXYZ':
            return ['channel',[list(n.outputs).index(out)],get(i[0])]
        if t=='COMBXYZ':
            return ['rgb',[],*(get(v) for v in i)]
        if t=='BUMP':
            require(not i['Normal'].is_linked and i['Height'].is_linked,'叠加凹凸或法线')
            self.warnings.add('按 UV 尺度估算凹凸斜率')
            return ['bump',[float(fixed(i['Strength'])),float(fixed(i['Distance']))*
                            (-1 if n.invert else 1)],get(i['Height'])]
        if t=='NORMAL_MAP':
            require(n.space in ('TANGENT','OBJECT'),'世界空间法线')
            expr = get(i['Color'])
            require(self.space and self.space[0] in ('UV','Generated') and self.projection=='FLAT'
                    and (not n.uv_map or n.uv_map==self.space[1]), '法线使用不同切线基')
            if n.space=='OBJECT':
                self.object_normal = True
            elif self.space[2]:
                mode,loc,rot,scale = self.space[2]
                require(not any(rot) and min(scale)>0,'切线 UV 旋转或镜像')
            return ['object' if n.space=='OBJECT' else 'normal',
                    [float(fixed(i['Strength'])),-1.0 if n.convention=='DIRECTX' else 1.0],expr]
        raise Unsupported('未转换节点 '+n.name)

    def keep_direct(self, socket):
        # Coordinate nodes are upstream of the image. No data conversion
        # between the image and the shader means no new pixels are needed.
        src = source(socket)
        if not src:
            return False
        normal = None
        if socket.name in ('Normal','Coat Normal') and src.node.type=='NORMAL_MAP':
            normal = src.node
            src = source(normal.inputs['Color'])
        if not src or src.node.type!='TEX_IMAGE':
            return False
        tex = src.node
        if tex.projection=='BOX':
            self.set_coord(tex.inputs['Vector'],'BOX')
            require(self.space[0]=='Object','仅物体坐标方盒投射转 UV')
            self.box_images.add(tex)
            if normal and normal.space=='TANGENT':
                self.box_normals.add(normal)
            if tex.projection_blend:
                self.warnings.add('Box 混合按主轴近似')
        self.warnings.add(socket.name+' 保留原图')
        return True

    def mix_branches(self, node):
        """Plan one Mix Shader without rewiring anything until all images succeed."""
        factor, left, right = node.inputs
        weight = source(factor)
        self.mix_factor = factor
        self.mix_weight = None
        if not weight or weight.node.type=='VALUE':
            self.mix_weight = min(1.0,max(0.0,float((weight or factor).default_value)))
        branches = [left,right]
        if self.mix_weight in (0.0,1.0):
            branches = [branches[int(self.mix_weight)]]
        shaders = [source(s) for s in branches]
        require(all(s and s.node.type=='BSDF_PRINCIPLED' for s in shaders),
                'Mix Shader 仅支持两个原理化 BSDF')
        self.bs = shaders[0].node
        require(len(shaders[0].links)==1 or all(s==shaders[0] for s in shaders),
                'Mix Shader 的主 BSDF 还有其他使用者')
        if len(shaders)==1 or shaders[0]==shaders[1]:
            self.warnings.add('Mix Shader 保留有效分支')
            return {}
        other = shaders[1].node
        require(self.bs.distribution==other.distribution and
                self.bs.subsurface_method==other.subsurface_method,
                'Mix Shader 的 BSDF 模型不一致')
        changed = {}
        for a,b in zip(self.bs.inputs,other.inputs):
            require(a.name==b.name,'Mix Shader 输入接口不一致')
            if a.is_linked or b.is_linked:
                if source(a)==source(b):
                    continue
            elif np.array_equal(a.default_value,b.default_value):
                continue
            if self.mix_weight is not None and not a.is_linked and not b.is_linked and (
                    a.type in ('VALUE','RGBA') and not a.name.startswith('Emission')):
                w = self.mix_weight
                value = (1-w)*np.asarray(a.default_value)+w*np.asarray(b.default_value)
                self.mix_defaults[a.name] = float(value) if a.type=='VALUE' else tuple(value)
                continue
            require(a.name in KINDS,'Mix Shader 无法合并不同的 '+a.name)
            changed[a.name] = (a,b)
        if 'Emission Color' in changed or 'Emission Strength' in changed:
            changed.pop('Emission Strength',None)
            colors = (self.bs.inputs['Emission Color'],other.inputs['Emission Color'])
            strengths = (self.bs.inputs['Emission Strength'],other.inputs['Emission Strength'])
            if self.mix_weight is not None and not any(s.is_linked for s in colors+strengths):
                # Mix emitted radiance, not color and intensity separately.
                a,b = (np.asarray(c.default_value[:3])*s.default_value for c,s in zip(colors,strengths))
                rgb = (1-self.mix_weight)*a+self.mix_weight*b
                intensity = max(1.0,float(rgb.max()))
                self.mix_defaults['Emission Color'] = (*tuple(rgb/intensity),1.0)
                self.mix_defaults['Emission Strength'] = intensity
                changed.pop('Emission Color',None)
            else:
                changed['Emission Color'] = colors
        self.warnings.add('Mix Shader 按系数近似合并两个原理化 BSDF')
        return changed

    def mixed_input(self, kind, pair):
        # A mask and both branches share one texture domain for this channel.
        factor = self.read(self.mix_factor) if self.mix_weight is None else const(self.mix_weight)
        normals = kind in ('Normal','Coat Normal')
        def branch(sock):
            if normals:
                if not sock.is_linked:
                    return const((0.5,0.5,1.0))
                require(source(sock).node.type in ('NORMAL_MAP','BUMP'),'Mix Shader 特殊法线输入')
            expr = self.read(sock)
            if kind=='Emission Color':
                return ['scale',[],expr,self.read(sock.node.inputs['Emission Strength'])]
            return expr
        mixed = ['mix',[1,0,0],factor,*(branch(s) for s in pair)]
        # Both inputs are encoded tangent-space normals. Normalize after blending.
        return ['normal',[1.0,1.0],mixed] if normals else mixed

    def compile(self):
        tree = self.mat.node_tree
        require(self.mat.is_editable and tree.is_editable,'只读材质')
        for owner in (tree, self.mat):
            anim = owner.animation_data
            require(not anim or not (anim.action or anim.drivers or anim.nla_tracks),
                    '材质有动画或驱动')
        outputs = [n for n in tree.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output]
        require(len(outputs)==1 and not any(i.is_linked for i in list(outputs[0].inputs)[1:]),
                '多输出、体积或置换')
        src = source(outputs[0].inputs[0])
        mixed = {}
        if src and src.node.type=='MIX_SHADER':
            self.mix_surface = outputs[0].inputs[0]
            mixed = self.mix_branches(src.node)
        else:
            require(src and src.node.type=='BSDF_PRINCIPLED','非单一原理化 BSDF')
            self.bs = src.node
        sockets = self.bs.inputs
        exprs = {}
        for kind,pair in mixed.items():
            self.channel = kind
            exprs[kind] = self.mixed_input(kind,pair)
        for s in sockets:
            if not s.is_linked or s.name in mixed:
                continue
            if s.name=='Emission Strength' and 'Emission Color' in mixed:
                continue
            self.channel = s.name
            if self.keep_direct(s):
                continue
            require(s.name in KINDS, '暂不支持输入 '+s.name)
            if s.name in ('Normal','Coat Normal'):
                require(source(s) and source(s).node.type in ('BUMP','NORMAL_MAP'),'特殊法线输入')
            if not s.name.startswith('Emission'):
                exprs[s.name] = self.read(s)
        color,strength = sockets['Emission Color'],sockets['Emission Strength']
        if 'Emission Color' not in mixed and (strength.is_linked or
                (color.is_linked and source(color).node.type!='TEX_IMAGE')):
            self.channel = 'Emission Color'
            exprs['Emission Color'] = ['scale',[],self.read(color),self.read(strength)]
        if not exprs and not self.box_images:
            return {}  # A constant Mix Shader may still need rewiring, with no textures.
        require(self.space,'无纹理坐标')
        if self.radial:
            def has_sampler(expr):
                return expr[0] in ('image','noise','uv_noise') or any(has_sampler(c) for c in expr[2:])
            require(not any(has_sampler(e) for e in exprs.values()),'渐变与不同采样域混用')
        self.projection = 'FLAT' if self.radial else (self.projection or 'BOX')
        if self.space[0] in ('UV','Generated'):
            require(self.projection=='FLAT' and not self.radial and not self.object_normal,
                    '仅保留平直贴图坐标，特殊投射请单独处理')
            for _,space,_ in self.vectors.values():
                self.warnings.add(f'保留原 {space} 和 Mapping')
        else:
            require(self.space[0]=='Object' and self.projection=='BOX','仅物体坐标方盒投射生成新 UV')
        return exprs


def array(seq, attr, width=1, dtype=np.int32):
    a = np.empty(len(seq)*width,dtype=dtype)
    seq.foreach_get(attr,a)
    return a if width==1 else a.reshape(-1,width)


def axis_project(mesh, xyz, starts, count, warnings, rotated=False):
    # Match Cycles' signed box orientations, deciding one projection per face.
    fn = array(mesh.polygons,'normal',3,np.float32)
    cn = array(mesh.corner_normals,'vector',3,np.float32)
    smooth = array(mesh.polygons,'use_smooth',1,np.bool_)
    v = np.add.reduceat(cn,starts,axis=0)
    v[~smooth] = fn[~smooth]
    axes = np.abs(cn).argmax(axis=1)
    if (smooth & (np.minimum.reduceat(axes,starts)!=np.maximum.reduceat(axes,starts))).any():
        warnings.add('曲面跨投射方向，按面选轴')
    axis = np.abs(v).argmax(axis=1)
    row = np.arange(len(axis))
    deg = np.abs(fn[row,axis]) < 1.e-5
    axis[deg] = np.abs(fn[deg]).argmax(axis=1)
    v[deg] = fn[deg]
    if rotated:
        # A Mapping rotation can turn the chosen projection edge-on. Only
        # replace collapsed axes, using face areas in mapped coordinates.
        edges = xyz[starts+1] - xyz[starts]
        area = np.cross(edges, xyz[starts+2] - xyz[starts])
        largest = np.abs(area).max(axis=1)
        flat = np.abs(area[row,axis]) < 1.e-5*largest
        if flat.any():
            axis[flat] = np.abs(area[flat]).argmax(axis=1)
            v[flat] = area[flat]
            warnings.add('映射旋转导致投射退化的面已重新选轴')
    flip = np.repeat(np.where(axis==0,v[row,axis]<0,v[row,axis]>0),count)
    ax = np.repeat(axis,count)
    u = np.where(ax==1,xyz[:,0],xyz[:,1])
    return np.column_stack((np.where(flip,1-u,u), np.where(ax==2,xyz[:,0],xyz[:,2])))


def angular_project(xyz, starts, count, projection, wanted, warnings):
    # Match Cycles image texture coordinates after Mapping. The projection
    # axis passes through (0.5, 0.5), even for Object coordinates.
    x,y,z = xyz.T - 0.5
    radius = np.hypot(x,y)
    u = 0.5 - np.arctan2(x,y)/(2*np.pi)
    if projection=='SPHERE':
        v = 0.5 + np.arctan2(z,radius)/np.pi
        warnings.add('球形投射转 UV，面内按顶点插值')
    else:
        v = xyz[:,2]
        warnings.add('柱形投射转 UV，面内按顶点插值')
        if ((np.maximum.reduceat(v,starts)==np.minimum.reduceat(v,starts)) & wanted).any():
            warnings.add('柱形投射的等高端面仅采样同一行纹理')

    # Unwrap longitude independently per face. REPEAT permits U outside
    # [0,1]. Ignore poles until the adjacent longitudes are continuous.
    valid = radius > 1.e-7
    low = np.minimum.reduceat(np.where(valid,u,2.0),starts)
    high = np.maximum.reduceat(np.where(valid,u,-1.0),starts)
    u += np.repeat(high-low>0.5,count) & (u<0.5)
    if not valid.all():
        total = np.add.reduceat(np.where(valid,u,0.0),starts)
        n = np.add.reduceat(valid.astype(np.int32),starts)
        u = np.where(valid,u,np.repeat(total/np.maximum(1,n),count))
    span = np.maximum.reduceat(u,starts)-np.minimum.reduceat(u,starts)
    if ((span>0.50001) & wanted).any():
        warnings.add('存在跨投射轴的大面，建议细分后再转换')
    return np.column_stack((u,v)).astype(np.float32,copy=False)


def basis_for(mesh, uv, points, ids, loops):
    # A single object-space normal image is reusable only with a common TBN.
    require(len(ids)>0,'空的物体空间法线区域')
    a,b,c = points[ids[0]:ids[0]+3]
    p,q,r = uv[ids[0]:ids[0]+3]
    delta = np.stack([q-p,r-p])
    require(abs(np.linalg.det(delta))>1.e-12,'物体空间法线 UV 退化')
    tangent,bitangent = np.linalg.solve(delta,np.stack([b-a,c-a]))
    normals = array(mesh.corner_normals,'vector',3,np.float32)[loops]
    normal = normals[0]
    require(np.allclose(normals,normal,atol=1.e-4),'物体空间法线涉及不同法向，保留标签')
    tangent -= normal*np.dot(tangent,normal)
    require(np.linalg.norm(tangent)>1.e-10,'切向量退化')
    tangent /= np.linalg.norm(tangent)
    other = np.cross(normal,tangent)
    if np.dot(other,bitangent)<0:
        other *= -1
    # Reject rotated or flipped islands, including different triangles on the same plane.
    duv = np.stack([uv[ids+1]-uv[ids],uv[ids+2]-uv[ids]],axis=1)
    require((np.abs(np.linalg.det(duv))>1.e-12).all(),'物体空间法线存在退化 UV')
    dp = np.stack([points[ids+1]-points[ids],points[ids+2]-points[ids]],axis=1)
    frames = np.linalg.solve(duv,dp)
    require((frames[:,1]@other>0).all() and (frames[:,0]@tangent>0).all()
            and (np.abs(frames[:,0]@other)<1.e-4*np.linalg.norm(frames[:,0],axis=1)).all(),
            '物体空间法线的 UV 切线不统一，保留标签')
    return np.stack([tangent,other,normal])


def plan_uv(graph, mesh, slots, basis):
    require(mesh.is_editable and not mesh.is_editmode,'只读或编辑中的网格')
    existing = mesh.uv_layers.get(UV_NAME)
    if existing:
        require(any(mat and mat.node_tree and any(
            n.type=='UVMAP' and n.uv_map==UV_NAME and n.label.startswith(MARK)
            for n in mat.node_tree.nodes) for mat in mesh.materials), '已有同名 UV，请先改名')
    require(existing or (len(mesh.uv_layers)<8 and UV_NAME not in mesh.attributes),'UV 通道已满或名称冲突')
    indices = array(mesh.polygons,'material_index')
    wanted = np.isin(indices,slots)
    if not wanted.any():
        return None,basis
    starts = array(mesh.polygons,'loop_start')
    count = np.diff(np.append(starts,len(mesh.loops)))
    loops = np.repeat(wanted,count)
    kind,uvname,mapping = graph.space
    points = array(mesh.vertices,'co',3,np.float32)
    vi = array(mesh.loops,'vertex_index')
    if kind=='UV':
        layer = mesh.uv_layers.get(uvname) if uvname else next(
            (l for l in mesh.uv_layers if l.active_render),None)
        require(layer,'缺少源 UV '+mesh.name)
        xyz = np.zeros((len(vi),3),np.float32)
        xyz[:,:2] = array(layer.uv,'vector',2,np.float32)
    else:
        if kind=='Generated':
            require(mesh.use_auto_texspace and not mesh.shape_keys,'自定义或动态生成坐标')
            center = np.asarray(mesh.texspace_location,dtype=np.float32)
            span = np.asarray(mesh.texspace_size,dtype=np.float32)
            require((span>0).all(),'生成坐标范围为零')
            points = (points-center)/(2*span)+0.5
        xyz = points[vi]
    if mapping:
        mode,loc,rot,scale = mapping
        r = np.asarray(Euler(rot).to_matrix(),dtype=np.float32)
        scale = np.asarray(scale,dtype=np.float32)
        loc = np.asarray(loc,dtype=np.float32)
        if mode=='TEXTURE':
            require((np.abs(scale)>1.e-10).all(),'纹理映射零缩放')
            xyz = ((xyz-loc)@r)/scale
        else:
            xyz = (xyz*scale)@r.T
            if mode=='POINT':
                xyz += loc
    if graph.projection=='BOX':
        uv = axis_project(mesh,xyz,starts,count,graph.warnings,rotated=bool(mapping and any(rot)))
    elif graph.projection in ('SPHERE','TUBE'):
        uv = angular_project(xyz,starts,count,graph.projection,wanted,graph.warnings)
    else:
        uv = xyz[:,:2]
    require(np.isfinite(uv).all(),'无效 UV')
    if graph.radial:
        region = xyz[loops]
        require(np.ptp(region[:,2])<1.e-6,'三维球形渐变不能合并为单张平面贴图')
        low = region.min(axis=0)
        span = np.maximum(np.ptp(region[:,:2],axis=0),1.e-6)
        for p in graph.radial:
            if not p:
                # One texel border to keep bilinear filtering away from the opposite edge.
                pad = span/(SIZE-2)
                p.extend([float(low[0]-pad[0]),float(low[1]-pad[1]),float(low[2]),
                          float(span[0]+2*pad[0]),float(span[1]+2*pad[1])])
            require(abs(p[2]-float(low[2]))<1.e-6,'渐变切面不一致')
            uv = (xyz[:,:2]-np.float32(p[:2]))/np.float32(p[3:])
            require(uv[loops].min()>=0 and uv[loops].max()<=1,'渐变范围不一致')
    if graph.object_normal:
        frame = basis_for(mesh,uv,points[vi],starts[wanted],loops)
        require(basis is None or np.allclose(basis,frame,atol=1.e-4),'共享网格的切线基不一致')
        basis = frame
    return (mesh,loops,uv[loops]),basis


def users(objects):
    by_mat = defaultdict(dict)
    conflicts = set()
    for ob in objects:
        for index,slot in enumerate(ob.material_slots):
            mat = slot.material
            if not mat or not mat.node_tree:
                continue
            if ob.type!='MESH' or slot.link!='DATA':
                conflicts.add(mat)
                if ob.type=='MESH' and index<len(ob.data.materials):
                    conflicts.add(ob.data.materials[index])
                continue
            by_mat[mat].setdefault(ob.data,set()).add(index)
    return by_mat,conflicts


def apply_uv(plans):
    # Merge all material regions on a shared mesh before changing the render UV.
    grouped = defaultdict(list)
    for plan in plans:
        for mesh,mask,values in plan['uv']:
            grouped[mesh].append((mask,values))
    for mesh,regions in grouped.items():
        active = mesh.uv_layers.active and mesh.uv_layers.active.name
        render = next((l.name for l in mesh.uv_layers if l.active_render),None)
        layer = mesh.uv_layers.get(UV_NAME)
        if not layer:
            old = next((l for l in mesh.uv_layers if l.active_render),None)
            coords = (array(old.uv,'vector',2,np.float32) if old else
                      np.zeros((len(mesh.loops),2),np.float32))
            layer = mesh.uv_layers.new(name=UV_NAME,do_init=False)
        else:
            coords = array(layer.uv,'vector',2,np.float32)
        for mask,uv in regions:
            coords[mask] = uv
        layer.uv.foreach_set('vector',coords.ravel())
        if active:
            mesh.uv_layers.active_index = mesh.uv_layers.find(active)
        if render:
            mesh.uv_layers[render].active_render = True
        mesh.update()
    return len(grouped)


def previous_box_maps(mesh):
    """Recover only proven Box regions. Never rescale a user UV or arbitrary atlas."""
    layer = mesh.uv_layers.get(UV_NAME)
    if not layer or not mesh.polygons:
        return []
    current = array(layer.uv,'vector',2,np.float32)
    found = []
    for index, mat in enumerate(mesh.materials):
        if not mat or not mat.node_tree:
            continue
        readers = [n for n in mat.node_tree.nodes if n.type=='UVMAP' and
                   n.uv_map==UV_NAME and n.label==MARK+'UV' and n.outputs[0].is_linked]
        if len(readers)!=1:
            continue
        graph = Graph(mat,{})
        graph.projection = 'BOX'
        def project(mapping):
            graph.space = ('Object','',mapping)
            data,_ = plan_uv(graph,mesh,[index],None)
            return data
        try:
            raw = readers[0].get('preview_box_mapping')
            if raw is not None:
                mapping = json.loads(raw)
            else:
                # Older builds did not keep Mapping. Signed box projection
                # is affine in uniform scale, including the 1-u side.
                unit = project(())
                if not unit:
                    continue
                _,mask,one = unit
                _,_,zero = project(('POINT',(0,0,0),(0,0,0),(0,0,0)))
                direction = (one-zero).astype(np.float64)
                norm = np.sum(direction*direction)
                if norm<1.e-12:
                    continue
                k = float(np.sum((current[mask]-zero)*direction)/norm)
                if not np.isfinite(k) or k<=0:
                    continue
                mapping = ('POINT',(0,0,0),(0,0,0),(k,k,k))
            test = project(mapping)
            if not test:
                continue
            _,mask,expected = test
            # Millimetre CAD exports may carry ~1e-3 rounding near UV zero
            # when other corners span thousands of repeats.
            tol = min(.0012, max(2.e-5,float(np.abs(expected).max())*1.e-6))
            if np.allclose(current[mask],expected,rtol=2.e-5,atol=tol):
                found.append((index,graph))
            else:
                print("保留未匹配的旧 UV",mesh.name,mat.name,flush=True)
        except (Unsupported,ValueError,TypeError):
            print("保留无法验证的旧 UV",mesh.name,mat.name,flush=True)
    return found


def refresh_box_maps(mesh, maps):
    regions = []
    for index,graph in maps:
        data,_ = plan_uv(graph,mesh,[index],None)
        if data:
            regions.append(data)
    if regions:
        apply_uv([{'uv':regions}])
    return len(regions)


def output_key(name, kind, output):
    # Reuse the most recent legacy output for this material/channel. Its
    # suffix used to depend on both the full script and the node graph.
    prefix = re.sub('[^a-zA-Z0-9_-]', '_', name)[:48]
    stem = f'{prefix}_{KINDS[kind]}'
    # Sanitizing, truncating, or case folding must not alias other materials.
    identity = hashlib.sha256((name + '\0' + kind).encode()).hexdigest()[:16]
    stable = f'{stem}_id{identity}'
    if prefix != name or (kind == 'Normal' and name.endswith('_coat')):
        return stable
    exts = (('.png',) if kind in ('Normal','Coat Normal','Alpha') else
            ('.exr','.jpg') if kind=='Emission Color' else ('.jpg',))
    if any((output/(stable + ext)).is_file() for ext in exts):
        return stable
    candidates = [p for p in output.glob(stem + '_*')
                  if p.suffix in exts and re.fullmatch(stem + r'_[a-f0-9]{16}', p.stem)
                  and p.is_file() and not p.is_symlink()]
    if candidates:
        return max(candidates, key=lambda p: (p.stat().st_mtime_ns, p.name)).stem
    return stable


def noise_bands(expr, max_base):
    """Yield active fBM frequencies, including noise below ramps and math nodes."""
    op, params, *children = expr
    if op in ('noise','uv_noise'):
        freq, detail, rough, lac = params[:4]
        require(freq <= max_base, '噪波频率超出贴图范围')
        for k in range(16):  # same octave limit and fractional detail as the GPU
            if k >= 1 + detail or (k and rough <= 0):
                break
            yield freq
            freq *= lac
    for child in children:
        yield from noise_bands(child, max_base)


def texture_size(kind, expr, warnings):
    normal = kind in ('Normal', 'Coat Normal')
    limit = (HIGH_FREQ_NORMAL_SIZE if normal else SIZE) / 2
    peak = max(noise_bands(expr, limit), default=0)
    if normal and peak >= HIGH_FREQ_THRESHOLD:
        if peak > HIGH_FREQ_NORMAL_SIZE / 2:
            warnings.add(f'{kind} 超出 4K 采样上限的噪波层已略过')
        return HIGH_FREQ_NORMAL_SIZE
    return SIZE


def build_plan(mat, meshes, inputs, output):
    graph = Graph(mat,inputs)
    exprs = graph.compile()
    if not exprs and not graph.box_images and graph.mix_surface is None:
        return
    uv, basis = [],None
    assigned = False
    for mesh,slots in meshes.items():
        if graph.space is None or graph.space[0] in ('UV','Generated'):
            if np.isin(array(mesh.polygons,'material_index'),list(slots)).any():
                assigned = True
                for _,space,name in graph.vectors.values():
                    if space=='Generated':
                        continue
                    require(mesh.uv_layers.get(name) if name else any(u.active_render for u in mesh.uv_layers),
                            '缺少源 UV '+mesh.name)
            continue
        data,basis = plan_uv(graph,mesh,list(slots),basis)
        if data:
            uv.append(data)
    require(uv or assigned,'未分配到任何面')
    tasks = {}
    sources = {Path(bpy.path.abspath(n.image.filepath, library=n.image.library)).resolve()
               for n in mat.node_tree.nodes if n.type=='TEX_IMAGE' and n.image and n.image.filepath}
    for kind,expr in exprs.items():
        # Pass the authored height expression verbatim, including any authored
        # ramps / ranges. The worker applies signed Distance and Strength once.
        size = texture_size(kind, expr, graph.warnings)
        if expr[0]=='bump':
            strength, distance = expr[1]
            graph.warnings.add(f'{kind} 凹凸强度 {strength:g}、有向距离 {distance:g} 已写入法线')
        if expr[0]=='object':
            expr[1].extend(basis.ravel().tolist())
        key = output_key(mat.name,kind,output)
        # Never write a second conversion over its own source image.
        while any((output/(key+ext)).resolve() in sources for ext in ('.png','.jpg','.exr')):
            key += '_edited'
        tasks[kind] = {'key':key,'kind':kind,'expr':expr,'size':size}
    return dict(graph=graph,uv=uv,tasks=tasks)


def sample_uv_noise(params, size, path):
    """Evaluate Blender fBM at texel centers in strips, without a render or UV bake."""
    freq, detail, rough, lac, color, dim, z = params
    mesh = bpy.data.meshes.new('_PreviewNoise')
    obj = bpy.data.objects.new('_PreviewNoise', mesh)
    tree = bpy.data.node_groups.new('_PreviewNoise','GeometryNodeTree')
    try:
        bpy.context.scene.collection.objects.link(obj)
        for direction in ('INPUT','OUTPUT'):
            tree.interface.new_socket(name='Geometry',in_out=direction,socket_type='NodeSocketGeometry')
        add = tree.nodes.new
        link = tree.links.new
        noise = add('ShaderNodeTexNoise')
        noise.noise_dimensions,noise.noise_type,noise.normalize = dim,'FBM',True
        for key,val in zip(('Scale','Detail','Roughness','Lacunarity','Distortion'),(freq,detail,rough,lac,0)):
            noise.inputs[key].default_value = val
        link(add('GeometryNodeInputPosition').outputs[0],noise.inputs['Vector'])
        store = add('GeometryNodeStoreNamedAttribute')
        store.domain = 'POINT'
        store.data_type = 'FLOAT_VECTOR' if color else 'FLOAT'
        store.inputs['Name'].default_value = 'sample'
        link(add('NodeGroupInput').outputs[0],store.inputs['Geometry'])
        link(noise.outputs['Color'] if color else noise.outputs[0],store.inputs['Value'])
        link(store.outputs['Geometry'],add('NodeGroupOutput').inputs[0])
        obj.modifiers.new('Sample','NODES').node_group = tree
        rows = min(256,size)
        mesh.vertices.add(rows*size)
        co = np.empty((rows,size,3),np.float32)
        co[:,:,0] = (np.arange(size)+0.5)/size
        co[:,:,2] = z
        result = np.empty(rows*size*(3 if color else 1),np.float32)
        with path.open('wb') as f:
            for start in range(0,size,rows):
                co[:,:,1] = 1-(start+np.arange(rows)[:,None]+0.5)/size
                mesh.vertices.foreach_set('co',co.ravel())
                mesh.update()
                ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
                ev.data.attributes['sample'].data.foreach_get('vector' if color else 'value',result)
                result.tofile(f)
    finally:
        bpy.data.objects.remove(obj,do_unlink=True)
        bpy.data.meshes.remove(mesh)
        bpy.data.node_groups.remove(tree)


def run_gpu(tasks, inputs, output):
    results = {}
    # Recompute every requested output. The worker writes into a temporary
    # directory and only successfully encoded files replace their targets.
    pending = list(tasks)
    if not pending:
        return results, '无需转换', 0
    if len({t['key'].casefold() for t in pending}) != len(pending):
        raise RuntimeError('预览贴图重名，未覆盖文件。请检查材质名称。')
    if not PYTHON.is_file():
        raise RuntimeError('找不到 GPU Python，请设置 USD_TEXTURE_PYTHON，当前为 '+str(PYTHON))
    output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.gpu_',dir=output) as work:
        tmp = Path(work)
        data = {key:content for key,content in inputs.values()}
        def stage(expr,size):
            op,params,*children = expr
            if op=='uv_noise':
                path = tmp/hashlib.sha256(json.dumps([params,size]).encode()).hexdigest()
                if not path.exists():
                    sample_uv_noise(params,size,path)
                return ['samples',[str(path),params[4]]]
            if op=='image':
                path = tmp/params[0]
                if not path.exists():
                    path.write_bytes(data[params[0]])
                params = [str(path),*params[1:]]
            return [op,params,*(stage(c,size) for c in children)]
        manifest = tmp/'job.json'
        jobs = [dict(t,expr=stage(t['expr'],t.get('size',SIZE))) for t in pending]
        manifest.write_text(json.dumps(dict(size=SIZE,tasks=jobs),allow_nan=False),encoding='utf8')
        env = {k:v for k,v in os.environ.items() if k.upper() not in
               ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','PYTHONUSERBASE')}
        proc = subprocess.run([str(PYTHON),'-I','-X','utf8',str(WORKER),str(manifest)],
                              cwd=tmp,env=env,capture_output=True,encoding='utf8',errors='replace',
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=1800)
        print(proc.stdout,flush=True)
        if proc.returncode:
            print(proc.stderr,flush=True)
            raise RuntimeError('外部 GPU 进程失败，未切换材质。'+(proc.stderr or proc.stdout)[-320:])
        report = json.loads((tmp/'result.json').read_text('utf8'))
        for task in pending:
            key = task['key']
            entry = report['results'][key]
            if 'error' in entry:
                results[key] = entry['error']
                continue
            filename = key+entry['ext']
            dest = output/filename
            (tmp/filename).replace(dest)
            results[key] = dest
    return results,report['gpu'],sum(isinstance(v,Path) for v in results.values())


def load_image(file,kind,size=SIZE):
    require(isinstance(file,Path),str(file))
    cs = ('Non-Color' if kind in ('Normal','Coat Normal') else 'Linear Rec.709' if file.suffix=='.exr' else 'sRGB' if
          kind in ('Base Color','Emission Color') else 'Non-Color')
    pic = bpy.data.images.load(str(file), check_existing=True)
    if pic.has_data and not pic.packed_file:
        pic.reload()
    require(tuple(pic.size)==(size,size),'贴图尺寸错误 '+file.name)
    if pic.users and pic.colorspace_settings.name!=cs:
        pic = bpy.data.images.load(str(file),check_existing=False)
    pic.colorspace_settings.name = cs
    pic.filepath = '//preview_texture/'+file.name
    return pic


def replace(plan):
    graph = plan['graph']
    tree,bs = graph.mat.node_tree,graph.bs
    def node(cls,x,y,kind):
        n = tree.nodes.new(cls)
        n.parent = bs.parent
        n.location = (bs.location.x+x,bs.location.y+y)
        n.label = MARK+kind
        return n
    old = set()
    protected = graph.box_images | graph.box_normals
    def collect(socket):
        for link in socket.links:
            n = link.from_node
            if n in old or n in protected:
                continue
            old.add(n)
            for s in n.inputs:
                collect(s)
    if graph.mix_surface is not None:
        collect(graph.mix_surface)
        tree.links.new(bs.outputs[0],graph.mix_surface)
        for name,value in graph.mix_defaults.items():
            bs.inputs[name].default_value = value
    if plan['uv']:
        uv = node('ShaderNodeUVMap',-800,0,'UV')
        uv.uv_map = UV_NAME
        uv["preview_box_mapping"] = json.dumps(graph.space[2])
        for tex in graph.box_images:
            tex.projection = 'FLAT'
            tree.links.new(uv.outputs[0],tex.inputs['Vector'])
        for normal in graph.box_normals:
            normal.uv_map = UV_NAME
    for j,(kind,pic) in enumerate(plan['pics'].items()):
        dst = bs.inputs[kind]
        collect(dst)
        tex = node('ShaderNodeTexImage',-530,-325*j,kind)
        tex.image = pic
        tex.extension = 'REPEAT'
        tex.projection = 'FLAT'
        if plan['uv']:
            vector,uv_name = uv.outputs[0],UV_NAME
        else:
            vector,_,uv_name = graph.vectors.get(kind,(None,'UV',''))
        if vector is not None:
            tree.links.new(vector,tex.inputs[0])
        out = tex.outputs['Color']
        if kind in ('Normal','Coat Normal'):
            nm = node('ShaderNodeNormalMap',-238,-325*j,kind)
            nm.space = 'TANGENT'
            nm.uv_map = uv_name
            nm.convention = 'OPENGL'
            nm.inputs['Strength'].default_value = 1
            tree.links.new(out,nm.inputs['Color'])
            out = nm.outputs[0]
        if kind=='Emission Color':
            s = bs.inputs['Emission Strength']
            collect(s)
            for link in list(s.links):
                tree.links.remove(link)
            s.default_value = 1
        tree.links.new(out,dst)
    # Remove only superseded branches. Preserve unrelated nodes and shared outputs.
    while old:
        remove = [n for n in old if not any(o.is_linked for o in n.outputs)]
        if not remove:
            break
        for n in remove:
            old.remove(n)
            tree.nodes.remove(n)


def convert(objects=None, failed=None):
    output = Path(bpy.data.filepath).parent/'preview_texture'
    targets,conflicts = users(bpy.context.scene.objects if objects is None else objects)
    inputs,plans,skips = {},[],{}
    for mat,meshes in targets.items():
        try:
            require(mat not in conflicts,'对象级材质覆盖或非网格使用者')
            plan = build_plan(mat,meshes,inputs,output)
            if plan:
                plans.append(plan)
        except (Unsupported,OSError) as e:
            skips[mat.name] = str(e)
    tasks = [task for p in plans for task in p['tasks'].values()]
    print('USD Preview 待处理材质',len(plans),'贴图',len(tasks),flush=True)
    results,gpu,generated = run_gpu(tasks,inputs,output)
    ready = []
    for p in plans:
        try:
            p['pics'] = {k:load_image(results[t['key']],k,t['size']) for k,t in p['tasks'].items()}
            ready.append(p)
        except (Unsupported,RuntimeError) as e:
            skips[p['graph'].mat.name] = str(e)
    count = apply_uv(ready)
    report = [f'设备 {gpu}，新计算 {generated} 张贴图，处理 {len(ready)} 个材质，更新 {count} 个网格']
    for p in ready:
        replace(p)
        graph = p['graph']
        notes = '，'.join(sorted(graph.warnings))
        channels = ', '.join(f"{k} {t['size']}px" for k,t in p['tasks'].items())
        report.append(f'{graph.mat.name}  {channels}  {notes}')
    if failed is not None:
        failed.update(skips)
    for mat,why in skips.items():
        report.append(f'保留 {mat}  {why}')
    print('\n'.join(report),flush=True)
    title = 'USD_Preview_Report'
    block = bpy.data.texts.get(title)
    if block and not block.as_string().startswith('# USD Preview GPU\n'):
        block = None
    block = block or bpy.data.texts.new(title)
    block.use_fake_user = True
    # Keep the previous conversion details when a repeat run has no new work.
    previous = block.as_string().partition('## 上次转换')[0] if not ready else ''
    if previous.startswith('# USD Preview GPU\n') and '## 本次转换' in previous:
        previous = previous.partition('## 本次转换')[2]
    elif not ready and '## 上次转换' in block.as_string():
        previous = block.as_string().partition('## 上次转换')[2]
    else:
        previous = ''
    header = '## 本次转换' if ready else '## 本次检查'
    block.from_string('# USD Preview GPU\n'+header+'\n'+'\n'.join(report)+
                      ('\n## 上次转换'+previous if previous else ''))
    notice = ('未转换材质（'+str(len(skips))+'）：'+'、'.join(sorted(skips))+'。') if skips else ''
    return notice + f'新计算 {generated} 张贴图，更新 {count} 个网格的 UV，详见 {block.name}。'
