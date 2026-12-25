"""Exact Fourier integrals for disjoint extruded CAD contours."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.special import j1

import volume

SEPARATION_ANGLES=np.arange(64)*np.pi/64
SEPARATION_AXES=np.column_stack((np.cos(SEPARATION_ANGLES),np.sin(SEPARATION_ANGLES)))


@dataclass(frozen=True)
class Shape:
    tag: int
    center: tuple
    half: tuple
    cosine: float
    sine: float
    ellipse: bool

    @property
    def rotation(self):
        return np.array([[self.cosine,-self.sine],[self.sine,self.cosine]])

    def support(self, axes):
        local=(axes@self.rotation)*self.half
        return (np.linalg.norm(local,axis=-1) if self.ellipse
                else np.sum(abs(local),axis=-1))

    def indicator(self, m, n, period):
        kx,ky=2*np.pi*m/period[0],2*np.pi*n/period[1]
        a,b=self.half
        u=a*(self.cosine*kx+self.sine*ky)
        v=b*(-self.sine*kx+self.cosine*ky)
        if self.ellipse:
            q=np.hypot(u,v)
            form=np.divide(2*j1(q),q,out=np.ones_like(q),where=q!=0)
            area=np.pi*a*b
        else:
            form=np.sinc(u/np.pi)*np.sinc(v/np.pi)
            area=4*a*b
        phase=np.exp(-1j*(kx*self.center[0]+ky*self.center[1]))
        return area/np.prod(period)*form*phase

    def full_axes(self,period):
        aligned=not self.ellipse and min(abs(self.cosine),abs(self.sine))<1.e-13
        extent=self.support(np.eye(2))
        return aligned & (abs(np.asarray(self.center))<1.e-10*np.asarray(period)) & (
            abs(2*extent-period)<1.e-10*np.asarray(period))

    def boundary(self,step,period):
        a,b=self.half
        if self.ellipse:
            t=np.linspace(0,2*np.pi,max(16,math.ceil(4*np.pi*max(a,b)/step)),endpoint=False)
            unit=np.column_stack((np.cos(t),np.sin(t)))
            points=unit*self.half
            normals=unit/self.half
            normals/=np.linalg.norm(normals,axis=1,keepdims=True)
        else:
            nx,ny=(max(1,math.ceil(4*r/step)) for r in self.half)
            x=(np.arange(nx)+.5)*(2*a/nx)-a
            y=(np.arange(ny)+.5)*(2*b/ny)-b
            points=np.concatenate([np.column_stack((np.full_like(y,sign*a),y)) for sign in (-1,1)]
                                  +[np.column_stack((x,np.full_like(x,sign*b))) for sign in (-1,1)])
            normals=np.repeat([[-1,0],[1,0],[0,-1],[0,1]],[len(y)]*2+[len(x)]*2,axis=0)
        rotation=self.rotation.T
        normals=normals@rotation
        real_faces=~np.any((abs(normals)>.5)&self.full_axes(period),axis=1)
        return points[real_faces]@rotation+self.center,normals[real_faces]


@dataclass(frozen=True)
class Section:
    background: int
    shapes: tuple

    def active(self, material):
        return tuple(shape for shape in self.shapes if material[shape.tag]!=material[self.background])


def separated(first, second, tolerance):
    displacement=np.asarray(second.center)-first.center
    axes_xy=np.eye(2)
    if np.any(abs(displacement)>=first.support(axes_xy)+second.support(axes_xy)-tolerance):
        return True
    axes=np.vstack((first.rotation.T,second.rotation.T,SEPARATION_AXES))
    length=np.linalg.norm(displacement)
    if length:
        axes=np.vstack((axes,displacement/length))
    return np.any(abs(axes@displacement)>=first.support(axes)+second.support(axes)-tolerance)


def stack(c):
    """Return sections and exact thicknesses, or a reason a voxel fallback is needed."""
    period=np.array([c['px'],c['py']])
    tolerance=1.e-10*max(period)
    depth=c['depth']
    objects=[]
    for tag,obj in enumerate(c['objects'],1):
        if not obj['enabled']:
            continue
        for key in volume.KEYS:
            volume.number(obj[key])
        a,b,h=(obj[k] for k in ('a','b','h'))
        if min(a,b,h)<=0:
            raise ValueError(f'Проверьте размеры объекта {tag}.')
        if obj['op']!='add' or obj['shape'] not in ('box','cylinder') or obj['rx'] or obj['ry']:
            return None,'нужны добавленные вертикальные блоки или эллиптические цилиндры'
        lo=max(0.,obj['z']-h/2)
        hi=min(depth,obj['z']+h/2)
        if hi<=lo:
            continue
        angle=math.radians(obj['rz'])
        shape=Shape(tag,(obj['x'],obj['y']),(a/2,b/2),math.cos(angle),math.sin(angle),
                    obj['shape']=='cylinder')
        extent=shape.support(np.eye(2))
        offset=np.abs(shape.center)
        full=(not shape.ellipse and min(abs(shape.cosine),abs(shape.sine))<1.e-13
              and np.all(extent-offset>=period/2-tolerance))
        if not full and np.any(extent+offset>period/2+tolerance):
            return None,'контур пересекает боковую границу ячейки'
        objects.append((lo,hi,shape,full))
    cuts=sorted({0.,depth,*[z for lo,hi,_,_ in objects for z in (lo,hi)]})
    layers=[]
    for lo,hi in zip(cuts,cuts[1:]):
        background=0
        shapes=[]
        for bottom,top,shape,full in objects:
            if bottom<=lo and hi<=top:
                if full:
                    background=shape.tag
                    shapes.clear()
                else:
                    shapes.append(shape)
        for i,first in enumerate(shapes):
            if any(not separated(first,second,tolerance) for second in shapes[i+1:]):
                return None,'контуры в одном слое пересекаются или не удалось подтвердить их разделение'
        section=Section(background,tuple(shapes))
        if layers and layers[-1][0]==section:
            layers[-1]=(section,layers[-1][1]+hi-lo)
        else:
            layers.append((section,hi-lo))
    return layers,None


def uniform_axes(shapes,period):
    return np.all([s.full_axes(period) for s in shapes],axis=0)


def raster(section, shapes, c):
    dx=c['dx']
    nx,ny=round(c['px']/dx),round(c['py']/dx)
    x,y=np.ogrid[:nx,:ny]
    x=(x+.5)*dx-c['px']/2
    y=(y+.5)*dx-c['py']/2
    tags=np.full((nx,ny),section.background,dtype=np.int32)
    for s in shapes:
        X,Y=x-s.center[0],y-s.center[1]
        u=s.cosine*X+s.sine*Y
        v=-s.sine*X+s.cosine*Y
        a,b=s.half
        inside=((u/a)**2+(v/b)**2<=1 if s.ellipse
                else (u>=-a)&(u<a)&(v>=-b)&(v<b))
        tags[inside]=s.tag
    return tags
