"""Ionisation from thermalised free-bound groups, weighted PIC pair creation."""
import numpy as np
from scipy.constants import c,e,m_e

KERNELS = r"""
// Deterministic compaction: preserve CPU slot order without downloading particles.
// Only called for steps that actually produced photoelectrons.
__kernel void pic_photo(__global double *D,__global double *cfg,__global const double *packet,
                        __global int *ok,int first,int size,int count){
    int j=0;
    for(int i=first;i<size&&j<count;i++){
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
    *ok=j==count;
}
"""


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
        packet,flag = map(P,card.scratch[:2])
        if data.nbytes>card.sizes[0]:
            raise ValueError('Недостаточно места для фотоэлектронов.')
        card.upload(packet,data,'pic_photo')
        launch(card,'pic_photo',1,P(card.static['pic_pairs']),P(card.static['pic_args']),
               packet,flag,I(p.n),I(len(p.data)),I(len(cell)))
        ok = np.empty(1,dtype=np.int32)
        card.read(flag,0,ok,'pic_photo')
        if not ok[0]:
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
    # Combine groups per cell at their mean excess energy. All photons taken
    # out of the radiation field either make a pair or trigger a step failure.
    from kinetic_pic import random01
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
    speed = np.sqrt(2.*excess/(w*mu)+np.sum(v*v,axis=1))
    z = 2*random01(cell,p.tick,92+2*j,p.seed)-1
    phi = 2*np.pi*random01(cell,p.tick,93+2*j,p.seed)
    r = np.sqrt(1-z*z)
    direction = np.column_stack((r*np.cos(phi),r*np.sin(phi),z))
    momentum = (mu*speed)[:,None]*direction
    insert(p,j,cell,w,centre+momentum/m_e,centre-momentum/mass)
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
