"""Ionisation from thermalised free-bound groups, weighted PIC pair creation."""
import numpy as np
from scipy.constants import c,e,m_e

KERNELS = r"""
// Count and scatter in blocks, preserving increasing free-slot order.
__kernel void photo_count(__global const double *D,__global int *block,int first,int size){
    int b=get_global_id(0),start=first+128*b,n=0;
    for(int i=start;i<min(size,start+128);i++)
        if(!D[16*i+6]&&!D[16*i+14])n++;
    block[b]=n;
}
// Exclusive Blelloch scan of 64 values per group, then recurse on group sums.
__kernel void photo_scan(__global int *block,int base,int n){
    __local int v[64];
    int lane=get_local_id(0),start=64*get_group_id(0),i=start+2*lane;
    v[2*lane]=i<n?block[base+i]:0;
    v[2*lane+1]=i+1<n?block[base+i+1]:0;
    for(int d=1;d<64;d*=2){
        barrier(CLK_LOCAL_MEM_FENCE);
        int j=(lane+1)*2*d-1;
        if(j<64)v[j]+=v[j-d];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if(!lane){
        block[base+n+get_group_id(0)]=v[63];
        v[63]=0;
    }
    for(int d=32;d;d/=2){
        barrier(CLK_LOCAL_MEM_FENCE);
        int j=(lane+1)*2*d-1;
        if(j<64){
            int t=v[j-d];
            v[j-d]=v[j];
            v[j]+=t;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if(i<n)block[base+i]=v[2*lane];
    if(i+1<n)block[base+i+1]=v[2*lane+1];
}
__kernel void photo_add(__global int *block,int base,int n){
    int i=get_global_id(0);
    block[base+i]+=block[base+n+i/64];
}
__kernel void pic_photo(__global double *D,__global double *cfg,__global const double *packet,
                        __global const int *block,int first,int size,int count,int total){
    int b=get_global_id(0),start=first+128*b,j=block[b];
    if(block[total]<count||j>=count||(b+1<get_global_size(0)&&j==block[b+1]))return;
    for(int i=start;i<min(size,start+128)&&j<count;i++){
        __global double *p=D+16*i;
        if(p[6]||p[14])continue;
        __global const double *r=packet+11*j;
        cfg[92+i]=r[0];
        p[6]=p[14]=1.;
        p[7]=p[15]=r[1];
        for(int a=0;a<3;a++){
            p[a]=p[8+a]=r[2+a];
            p[3+a]=r[5+a];
            p[11+a]=r[8+a];
        }
        j++;
    }

}
"""


def levels(n):
    base = 0
    while n:
        groups = (n+63)//64
        yield base,n,groups
        if groups==1:
            break
        base += n
        n = groups


def capacity(pairs):
    return 4*(1+sum(n for _,n,_ in levels((pairs+127)//128)))


def scan(card,offsets,blocks):
    from particle_gpu import I,S,check
    from kinetic_gpu import launch,ct
    stages = list(levels(blocks))
    fn = card.kernels['photo_scan']
    for base,n,groups in stages:
        for index,arg in enumerate((offsets,I(base),I(n))):
            check(card.cl.clSetKernelArg(fn,index,ct.sizeof(arg),ct.byref(arg)),'photo_scan')
        check(card.cl.clEnqueueNDRangeKernel(card.queue,fn,1,None,ct.byref(S(32*groups)),
                                             ct.byref(S(32)),0,None,None),'photo_scan')
    total = base+n
    for base,n,_ in reversed(stages[:-1]):
        launch(card,'photo_add',n,offsets,I(base),I(n))
    return total


def insert(p,j,cell,weight,ve,vi):
    g = p.grid
    pos = (g.cells[cell,:3]+.5*g.cells[cell,3,None])*g.spacing/g.factor
    if np.any(np.linalg.norm(ve,axis=1)>.3*c):
        raise ValueError('Энергия фотоэлектрона выходит за нерелятивистский предел PIC.')
    fail = 'Недостаточно мест для фотоионизации. Увеличьте число слотов PIC или частиц на ячейку.'
    if p.gpu:
        from kinetic_gpu import launch,P,I
        card = p.gpu
        data = np.column_stack((np.full(len(cell),j),weight,pos,ve,vi))
        packet = P(card.scratch[0])
        offsets = P(card.static['photo_blocks'])
        blocks = (len(p.data)-p.n+127)//128
        if not blocks:
            raise ValueError(fail)
        if data.nbytes>card.sizes[0]:
            raise ValueError('Недостаточно места для фотоэлектронов.')
        card.upload(packet,data,'pic_photo')
        pairs = P(card.static['pic_pairs'])
        launch(card,'photo_count',blocks,pairs,offsets,I(p.n),I(len(p.data)))
        total = scan(card,offsets,blocks)
        launch(card,'pic_photo',blocks,pairs,P(card.static['pic_args']),
               packet,offsets,I(p.n),I(len(p.data)),I(len(cell)),I(total))
        available = np.empty(1,dtype=np.int32)
        card.read(offsets,4*total,available,'pic_photo')
        if available[0]<len(cell):
            raise ValueError(fail)
    else:
        a = p.data
        ix = p.n+np.flatnonzero((a[p.n:,6]==0)&(a[p.n:,14]==0))[:len(cell)]
        if len(ix)<len(cell):
            raise ValueError(fail)
        a[ix,:3] = a[ix,8:11] = pos
        a[ix,3:6],a[ix,11:14] = ve,vi
        a[ix,6] = a[ix,14] = 1.
        a[ix,7] = a[ix,15] = weight
        p.kind[ix],p.mi[ix] = j,p.masses[j]
    p.ke += .5*m_e*(weight@np.sum(ve*ve,axis=1))
    p.ki += .5*p.masses[j]*(weight@np.sum(vi*vi,axis=1))
    p.count += len(cell)
    p.ion_count += len(cell)
    p.histogram[0] += len(cell)
    p.inventory[j] += weight.sum()
    for field in (p.electrons,p.ions_n,p.background):
        field[cell] += weight


def ionize(f,j,absorbed,energy,threshold):
    p,q = f.p,f.q[j]
    numbers = absorbed/energy[:,None]
    count = numbers.sum(axis=0)
    cell = np.flatnonzero(count>0)
    if not len(cell):
        return
    w = count[cell]
    level = 20+f.indices[j][0]
    if np.any(w>=p.bath[cell,level]):
        raise ArithmeticError('Фотоионизация исчерпала основной уровень. Сократите шаг газа.')
    excess = (np.maximum(energy-threshold,0.)[:,None]*numbers[:,cell]).sum(axis=0)
    mass = p.masses[j]
    v = q[cell,1:4]/q[cell,:1]
    # Preserve atom momentum and kinetic energy despite using the same heavy
    # mass before and after ionisation. Photon momentum is neglected.
    centre = v*(mass/(mass+m_e))
    mu = mass*m_e/(mass+m_e)
    if f.photo_edges.size:
        # Keep separate monochromatic sources even inside a common output bin.
        for group in np.flatnonzero(numbers.any(axis=1)):
            if f.progress:
                f.progress()
            weights = numbers[group,cell]
            take = weights>0
            emit(f,j,cell[take],weights[take],max(energy[group]-threshold,0.),
                 v[take],centre[take],mu,group)
    else:
        emit(f,j,cell,w,excess/w,v,centre,mu,0)
    p.bath[cell,level] -= w
    m = mass*w
    kinetic = .5*m*np.sum(v*v,axis=1)
    q[cell,:5] -= np.column_stack((m,m[:,None]*v,kinetic))/p.grid.volume[cell,None]
    f.exchange_J -= kinetic.sum()
    f.impulse[j] -= (m[:,None]*v).sum(axis=0)
    f.ionized[j] += w.sum()
    f.photo_counts[:,j] += numbers.sum(axis=1)
    f.photo_energy[:,j] += absorbed.sum(axis=1)
    f.photo_excess[j] += excess.sum()
    p.ledger[2] += threshold*w.sum()


def emit(f,j,cell,w,excess,v,centre,mu,group):
    from kinetic_pic import random01
    p = f.p
    speed = np.sqrt(2.*excess/mu+np.sum(v*v,axis=1))
    channel = 92+2*j+8*int(group)
    z = 2*random01(cell,p.tick,channel,p.seed)-1
    phi = 2*np.pi*random01(cell,p.tick,channel+1,p.seed)
    r = np.sqrt(1-z*z)
    direction = np.column_stack((r*np.cos(phi),r*np.sin(phi),z))
    momentum = (mu*speed)[:,None]*direction
    ve = centre+momentum/m_e
    insert(p,j,cell,w,ve,centre-momentum/p.masses[j])
    if f.photo_edges.size:
        kinetic = .5*m_e*np.sum(ve*ve,axis=1)
        bins = np.searchsorted(f.photo_edges,kinetic/e,side='right')
        for col,weight in enumerate((w,w*kinetic)):
            f.photo_hist[j,:,col] += np.bincount(bins,weight,minlength=len(f.photo_edges)+1)
