"""Standalone NVIDIA Warp worker. Input is a job list, not Python from the .blend."""
import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import warp as wp

wp.config.enable_backward = False
V = wp.vec3
A = wp.array(dtype=V)
F = wp.array(dtype=float)


@wp.func
def linear(x: float):
    if x <= 0.04045:
        return x / 12.92
    return wp.pow((x + 0.055) / 1.055, 2.4)


@wp.func
def encoded(x: float):
    if x <= 0.0031308:
        return 12.92 * x
    return 1.055 * wp.pow(x, 1.0 / 2.4) - 0.055


@wp.func
def pixel(src: A, w: int, h: int, x: int, y: int, srgb: int):
    c = src[((y+h)%h)*w+(x+w)%w]
    if srgb == 1:
        return V(linear(c[0]), linear(c[1]), linear(c[2]))
    return c


@wp.kernel
def sample(src: A, w: int, h: int, srgb: int, size: int, out: A):
    i = wp.tid()
    x = (float(i%size)+0.5)*float(w)/float(size)-0.5
    y = (float(i//size)+0.5)*float(h)/float(size)-0.5
    u, v = int(wp.floor(x)), int(wp.floor(y))
    a = wp.lerp(pixel(src,w,h,u,v,srgb),pixel(src,w,h,u+1,v,srgb),x-float(u))
    b = wp.lerp(pixel(src,w,h,u,v+1,srgb),pixel(src,w,h,u+1,v+1,srgb),x-float(u))
    out[i] = wp.lerp(a,b,y-float(v))


@wp.kernel
def noise(size: int, freq: float, detail: float, rough: float, lac: float, color: int, out: A):
    # Periodic 2D analogue of fBM. Band-limit octaves above the texture Nyquist limit.
    i = wp.tid()
    uv = wp.vec2(float(i%size)+0.5, float(size-i//size)-0.5)/float(size)
    value, total, weight = V(0.0), float(0.0), float(1.0)
    f = float(freq)
    for k in range(16):
        a = weight * wp.clamp(1.0+detail-float(k),0.0,1.0)
        if f > float(size)*0.5 or a <= 0.0:
            break
        n = wp.max(1, int(wp.round(f)))
        q = uv*float(n)
        channels = V(wp.pnoise(wp.rand_init(913),q,n,n))
        if color == 1:
            channels[1] = wp.pnoise(wp.rand_init(1619),q,n,n)
            channels[2] = wp.pnoise(wp.rand_init(1877),q,n,n)
        value += a*channels
        total += a
        weight *= rough
        f *= lac
    for channel in range(3):
        value[channel] = wp.clamp(0.5+0.5*value[channel]/wp.max(total,1.0e-8),0.0,1.0)
    out[i] = value


@wp.kernel
def radial(size: int, x: float, y: float, z: float, w: float, h: float, out: A):
    i = wp.tid()
    px = x+w*(float(i%size)+0.5)/float(size)
    py = y+h*(float(size-i//size)-0.5)/float(size)
    out[i] = V(wp.length(V(px,py,z)))


@wp.kernel
def constant(c: V, out: A):
    out[wp.tid()] = c


@wp.func
def hue_rgb(h: float):
    t = h-wp.floor(h)
    return wp.vec3(wp.clamp(wp.abs(t*6.0-3.0)-1.0,0.0,1.0),
                   wp.clamp(2.0-wp.abs(t*6.0-2.0),0.0,1.0),
                   wp.clamp(2.0-wp.abs(t*6.0-4.0),0.0,1.0))


@wp.func
def adjust(rgb: V, hue: float, sat: float, val: float):
    r,g,b = rgb[0], rgb[1], rgb[2]
    v = wp.max(r, wp.max(g,b))
    d = v-wp.min(r, wp.min(g,b))
    if d < 1.0e-10:
        return rgb*val
    h = (g-b)/d
    if v != r:
        if v == g:
            h = 2.0+(b-r)/d
        else:
            h = 4.0+(r-g)/d
    return wp.lerp(V(1.0),hue_rgb(h/6.0+hue-0.5),wp.clamp(sat*d/v,0.0,1.0))*(v*val)


@wp.kernel
def combine(op: int, aa: A, bb: A, cc: A, p: F, out: A):
    i = wp.tid()
    a,b,c = aa[i],bb[i],cc[i]
    x,y = a[0], b[0]
    z = V(0.0)
    if op == 0:
        z = V(wp.dot(a,V(0.2126,0.7152,0.0722)))
    elif op == 1:
        f = (x-p[0])/(p[1]-p[0])
        if p[4] > 0.0 or p[5] > 0.0:
            f = wp.clamp(f,0.0,1.0)
        if p[5] == 1.0:
            f = f*f*(3.0-2.0*f)
        elif p[5] == 2.0:
            f = f*f*f*(f*(f*6.0-15.0)+10.0)
        z = V(p[2]+(p[3]-p[2])*f)
    elif op == 2:
        fac = x
        if p[0] > 0.0:
            fac = wp.clamp(fac,0.0,1.0)
        target = c
        if p[2] == 1.0:
            target = wp.cw_mul(b,c)
        elif p[2] == 2.0:
            target = b+c
        elif p[2] == 3.0:
            target = b-c
        elif p[2] == 4.0:  # Linear Light
            target = b+2.0*c-V(1.0)
        elif p[2] == 5.0:  # Overlay
            target = V(0.0)
            for k in range(3):
                if b[k] < 0.5:
                    target[k] = 2.0*b[k]*c[k]
                else:
                    target[k] = 1.0-2.0*(1.0-b[k])*(1.0-c[k])
        elif p[2] == 6.0:  # Color: B hue/saturation with A value, in scene linear RGB.
            value_a = wp.max(b[0],wp.max(b[1],b[2]))
            value_b = wp.max(c[0],wp.max(c[1],c[2]))
            target = b
            if value_b > 0.0 and value_b > wp.min(c[0],wp.min(c[1],c[2])):
                target = (c/value_b)*value_a
        z = wp.lerp(b,target,fac)
        if p[1] > 0.0:
            for k in range(3):
                z[k] = wp.clamp(z[k],0.0,1.0)
    elif op == 3:
        z = wp.lerp(a,V(1.0)-a,y)
    elif op == 4:
        for k in range(3):
            z[k] = wp.pow(wp.max(a[k],0.0),y)
    elif op == 5:
        z = wp.lerp(a,adjust(a,p[0],p[1],p[2]),p[3])
    elif op == 6:
        z = V(x,y,c[0])
    elif op == 7:
        z = V(a[int(p[0])])
    elif op == 8:
        # RGB ColorRamp: interpolation, stop count, then position and RGB.
        z = V(p[3],p[4],p[5])
        for j in range(1,int(p[1])):
            k = 2+j*4
            if x >= p[k]:
                z = V(p[k+1],p[k+2],p[k+3])
            else:
                if p[0] != 2.0 and x > p[k-4]:
                    f = (x-p[k-4])/(p[k]-p[k-4])
                    if p[0] == 1.0:
                        f = f*f*(3.0-2.0*f)
                    z = wp.lerp(z,V(p[k+1],p[k+2],p[k+3]),f)
                break
    elif op == 9:
        z = a*y
    else:
        s = float(0.0)
        if op == 10:
            s = x+y
        elif op == 11:
            s = x-y
        elif op == 12:
            s = x*y
        elif op == 13:
            s = x*y+c[0]
        elif op == 14 and y != 0.0:
            s = x/y
        elif op == 15:
            s = wp.min(x,y)
        elif op == 16:
            s = wp.max(x,y)
        elif op == 17 and x < y:
            s = 1.0
        elif op == 18 and x > y:
            s = 1.0
        elif op == 19:
            s = wp.abs(x)
        elif op == 20:
            s = wp.pow(wp.max(0.0,x),y)
        if p[0] > 0.0:
            s = wp.clamp(s,0.0,1.0)
        z = V(s)
    out[i] = z


@wp.kernel
def normals(src: A, size: int, mode: int, strength: float, distance: float, frame: F, out: A):
    i = wp.tid()
    flat = V(0.0,0.0,1.0)
    if mode == 1:
        x,y = i%size,i//size
        dx = src[y*size+(x+1)%size][0]-src[y*size+(x+size-1)%size][0]
        dy = src[(i+size)%(size*size)][0]-src[(i+size*size-size)%(size*size)][0]
        # Raster rows go down. Tangent OpenGL +Y goes up.
        gain = 0.5*distance*float(size)
        n = wp.normalize(V(-dx*gain,dy*gain,1.0))
        out[i] = wp.normalize(wp.lerp(flat,n,strength))*0.5+V(0.5)
    else:
        v = src[i]*2.0-V(1.0)
        v[1] *= distance
        if mode == 2:
            v = V(wp.dot(v,V(frame[0],frame[1],frame[2])),
                  wp.dot(v,V(frame[3],frame[4],frame[5])),
                  wp.dot(v,V(frame[6],frame[7],frame[8])))
        out[i] = wp.normalize(wp.lerp(flat,v,strength))*0.5+V(0.5)


@wp.kernel
def quantize(src: A, srgb: int, scale: float, out: A):
    i = wp.tid()
    c = src[i]
    for k in range(3):
        v = wp.clamp(c[k],0.0,1.0)
        if srgb != 0:
            v = encoded(v)
        c[k] = wp.round(v*scale)
    out[i] = c


OPS = ['gray','range','mix','invert','gamma','hsv','rgb','channel','ramp','scale',
       'ADD','SUBTRACT','MULTIPLY','MULTIPLY_ADD','DIVIDE','MINIMUM','MAXIMUM',
       'LESS_THAN','GREATER_THAN','ABSOLUTE','POWER']


def compute(expr, size):
    op, params, *args = expr
    n = size*size
    if op == 'samples':
        pixels = np.fromfile(params[0],dtype=np.float32).reshape(n,3 if params[1] else 1)
        return wp.array(pixels if params[1] else pixels.repeat(3,axis=1),dtype=V)
    out = wp.empty(n, dtype=V)
    if op == 'image':
        filename, srgb, alpha = params
        img = cv2.imdecode(np.fromfile(filename, np.uint8),cv2.IMREAD_UNCHANGED)
        if img is None or img.dtype not in (np.uint8, np.uint16):
            raise ValueError('Unsupported input image or bit depth')
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if alpha:
            if img.shape[2] != 4:
                raise ValueError('Missing alpha')
            img = np.repeat(img[:,:,3:],3,axis=2)
            srgb = False
        rgb = np.ascontiguousarray(img[:,:,2::-1],dtype=np.float32)
        rgb /= np.iinfo(img.dtype).max
        buf = wp.array(rgb.reshape(-1,3),dtype=V)
        wp.launch(sample,n,[buf,img.shape[1],img.shape[0],int(srgb),size,out])
    elif op == 'noise':
        wp.launch(noise,n,[size,*params,out])
    elif op == 'radial':
        wp.launch(radial,n,[size,*params,out])
    elif op == 'constant':
        wp.launch(constant,n,[V(*params),out])
    elif op in ('bump','normal','object'):
        a = compute(args[0],size)
        frame = wp.array(np.asarray(params[2:] or [0],dtype=np.float32),dtype=float)
        wp.launch(normals,n,[a,size,('normal','bump','object').index(op),*params[:2],frame,out])
    else:
        arrays = [compute(child,size) for child in args]
        arrays += [arrays[0]]*(3-len(arrays))
        p = wp.array(np.array(params or [0],dtype=np.float32),dtype=float)
        wp.launch(combine,n,[OPS.index(op),*arrays,p,out])
    return out


def process(task, size):
    buf = compute(task['expr'],size)
    kind = task['kind']
    color = kind in ('Base Color','Emission Color')
    if kind == 'Emission Color':
        data = buf.numpy().reshape(size,size,3)
        if not np.isfinite(data).all():
            raise ValueError('Non-finite emission')
        if data.max() > 1.0:
            return '.exr',data[:,:,::-1]
    high = kind in ('Normal','Coat Normal')
    scale = 65535.0 if high else 255.0
    wp.launch(quantize,size*size,[buf,int(color),scale,buf])
    result = buf.numpy().reshape(size,size,3)
    if not np.isfinite(result).all():
        raise ValueError('Invalid pixel values')
    result = result.astype(np.uint16 if high else np.uint8)
    return ('.png' if high or kind=='Alpha' else '.jpg',
            result[:,:,::-1] if high or color else result[:,:,0])


def main():
    job = Path(sys.argv[1])
    spec = json.loads(job.read_text('utf8'))
    wp.init()
    gpu = wp.get_device('cuda:0')
    print('GPU:', gpu.name, flush=True)
    results = {}
    with wp.ScopedDevice(gpu):
        for task in spec['tasks']:
            key = task['key']
            try:
                # Compute the whole branch at the output resolution, including
                # noise octaves and the pixel step used for bump derivatives.
                ext, pixels = process(task,task.get('size',spec['size']))
                options = [cv2.IMWRITE_JPEG_QUALITY,100] if ext=='.jpg' else []
                ok, data = cv2.imencode(ext,pixels,options)
                if not ok:
                    raise ValueError('Image encode failed')
                data.tofile(str(job.parent/(key+ext)))
                results[key] = {'ext':ext}
            except (ValueError,cv2.error) as e:
                results[key] = {'error':str(e)}
    (job.parent/'result.json').write_text(json.dumps({'gpu':gpu.name,'results':results}),encoding='utf8')


if __name__ == '__main__':
    main()
