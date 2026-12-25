"""Periodic continuation of analytical CAD normals on a horizontal RCWA slice."""
import numpy as np
from scipy.spatial import cKDTree

import volume


def surface(points, obj, *, gradient=False):
    """Signed implicit constraints and, on demand, the active local gradient."""
    x,y,z=points.T
    shape=obj['shape']
    if shape in ('box','pyramid'):
        width=(1+z)/2 if shape=='pyramid' else 1
        values=np.column_stack((abs(x)-width,abs(y)-width,abs(z)-1))
        if not gradient:
            return values.max(axis=1)
        active=values.argmax(axis=1)
        result=np.zeros_like(points)
        result[np.arange(len(points)),active]=np.sign(points[np.arange(len(points)),active])
        if shape=='pyramid':
            result[active!=2,2]=-.5
        return result
    if shape=='ellipsoid':
        return 2*points if gradient else np.einsum('ij,ij->i',points,points)-1
    width=(1+z)/2 if shape=='cone' else 1
    constraints=[x*x+y*y-width**2,abs(z)-1]
    if shape=='ring':
        inner_x=1-2*obj['wall']/obj['a']
        inner_y=1-2*obj['wall']/obj['b']
        constraints.append(1-(x/inner_x)**2-(y/inner_y)**2)
    values=np.column_stack(constraints)
    if not gradient:
        return values.max(axis=1)
    active=values.argmax(axis=1)
    result=np.column_stack((2*x,2*y,-width if shape=='cone' else np.zeros_like(z)))
    cap=active==1
    result[cap]=0
    result[cap,2]=np.sign(z[cap])
    if shape=='ring':
        hole=active==2
        result[hole,0]=-2*x[hole]/inner_x**2
        result[hole,1]=-2*y[hole]/inner_y**2
    return result


def crossings(faces,axis,c,z,obj):
    """Locate a real boundary between unlike voxel centers. Return valid roots only."""
    step=c['dx']
    rotation=volume.rotation(obj)
    scale=2/np.array([obj[name] for name in ('a','b','h')])
    centers=np.array([c['px']/2+obj['x'],c['py']/2+obj['y'],obj['z']])
    position=np.column_stack((faces*step,np.full(len(faces),z)))
    local=((position-centers)@rotation)*scale
    direction=rotation[axis]*scale*step
    lo=np.full(len(faces),-.5)
    hi=-lo
    left=surface(local+lo[:,None]*direction,obj)
    right=surface(local+hi[:,None]*direction,obj)
    valid=((left<=0)!=(right<=0))|(left==0)|(right==0)
    valid&=(faces[:,axis]!=0)&np.isfinite(left)&np.isfinite(right)
    # The active additive solid must cross the link joining the two centers.
    for _ in range(24):
        middle=(lo+hi)/2
        value=surface(local+middle[:,None]*direction,obj)
        same=(value<=0)==(left<=0)
        lo=np.where(same,middle,lo)
        hi=np.where(same,hi,middle)
    root=(lo+hi)/2
    root=np.where(abs(left)<1.e-13,-.5,np.where(abs(right)<1.e-13,.5,root))
    gradient=surface(local+root[:,None]*direction,obj,gradient=True)
    normal=((gradient*scale)@rotation.T)[:,:2]
    length=np.linalg.norm(normal,axis=1)
    valid&=(length>1.e-14)&np.isfinite(length)
    return valid,root[valid],normal[valid]/length[valid,None]


def boundary_projector(section,canonical,c,z,refinement=2):
    """Return Pxx and Pxy on the refined quadrature mesh. Pyy is 1−Pxx."""
    nx,ny=section.shape
    samples=[]
    directions=[]
    for axis in (0,1):
        other=np.roll(section,1,axis=axis)
        i,j=np.nonzero(canonical[section]!=canonical[other])
        owners=np.maximum(section[i,j],other[i,j])-1
        faces=np.column_stack((i,j)).astype(float)
        faces[:,1-axis]+=.5
        normals=np.zeros_like(faces)
        normals[:,axis]=1.
        for owner in np.unique(owners):
            obj=c['objects'][owner]
            if obj['shape'] not in volume.SHAPES:
                continue
            indices=np.flatnonzero(owners==owner)
            valid,root,normal=crossings(faces[indices],axis,c,z,obj)
            faces[indices[valid],axis]+=root
            normals[indices[valid]]=normal
        samples.append(faces)
        directions.append(normals)
    return extend_projector(np.concatenate(samples),np.concatenate(directions),nx,ny,refinement)


def extend_projector(points,normals,nx,ny,refinement=2):
    tree=cKDTree(points%(nx,ny),boxsize=(nx,ny))
    tensor=np.column_stack((normals[:,0]**2,normals[:,0]*normals[:,1]))
    qx,qy=refinement*nx,refinement*ny
    result=np.empty((2,qx*qy))
    # Limit temporary KNN storage even for a million CAD voxels.
    for start in range(0,result.shape[1],16384):
        end=min(start+16384,result.shape[1])
        cell=np.arange(start,end)
        queries=(np.column_stack(np.divmod(cell,qy))+.5)/refinement
        distance,index=tree.query(queries,k=min(4,len(tree.data)))
        distance,index=distance.reshape(len(cell),-1),index.reshape(len(cell),-1)
        weight=1/np.maximum(distance,1.e-8)**2
        weight/=weight.sum(axis=1,keepdims=True)
        result[:,start:end]=np.einsum('ij,ijk->ki',weight,tensor[index])
    return result.reshape(2,qx,qy)
