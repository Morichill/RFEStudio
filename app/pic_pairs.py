"""Leaf-local random matching, small-angle collisions and charge-changing events."""
import numpy as np
from scipy.constants import e,m_e,epsilon_0
from electron_pic import locate
from lxcat import sigma


def scatter(v,w,ma,mb,variance,normal,azimuth):
    """Rotate relative velocity, preserving macro momentum and kinetic energy."""
    u = v-w
    speed = np.linalg.norm(u,axis=1)
    unit = u/np.maximum(speed,1.e-100)[:,None]
    ref = np.eye(3)[(np.abs(unit[:,2])<.9).astype(int)*2]
    t = np.cross(unit,ref)
    t /= np.maximum(np.linalg.norm(t,axis=1),1.e-100)[:,None]
    tangent = np.cos(azimuth)[:,None]*t+np.sin(azimuth)[:,None]*np.cross(unit,t)
    delta = normal*np.sqrt(variance)
    turn = (2*delta/(1+delta*delta))[:,None]*(speed[:,None]*tangent-delta[:,None]*u)
    return v+(mb/(ma+mb))[:,None]*turn,w-(ma/(ma+mb))[:,None]*turn


def match(pic,h):
    from kinetic_pic import random01
    g,a = pic.grid,pic.data
    groups = []
    for t in (0,1):
        d = t*8
        ids = np.flatnonzero(a[:,d+6])
        cell = locate(g,a[ids,d:d+3])
        order = np.lexsort((random01(ids,pic.tick,8+t,pic.seed),cell))
        counts = np.bincount(cell,minlength=g.n)
        groups.append((ids[order],counts,counts.cumsum()-counts))
    for mode in range(3):
        if not pic.s.get('coulomb') and mode!=2:
            continue
        left,right = (0,1) if mode==2 else (mode,mode)
        aa,na,sa = groups[left]
        bb,nb,sb = groups[right]
        count = np.minimum(na,nb) if mode==2 else na//2
        cell = np.repeat(np.arange(g.n),count)
        if not len(cell):
            continue
        rank = np.arange(len(cell))-(count.cumsum()-count)[cell]
        off = rank if mode==2 else 2*rank
        i,j = aa[sa[cell]+off],bb[sb[cell]+off+(mode!=2)]
        rand = lambda channel: random01(i,pic.tick,channel+mode*8,pic.seed)
        if pic.s.get('coulomb'):
            x,y = 8*left,8*right
            ma,mb = (pic.mass if left else m_e),(pic.mass if right else m_e)
            v,w = a[i,x+3:x+6],a[j,y+3:y+6]
            charges = a[i,x+6]*a[j,y+6]
            speed = np.maximum(np.linalg.norm(v-w,axis=1),1.e-12)
            density = (pic.electrons,pic.ions_n,np.minimum(pic.electrons,pic.ions_n))[mode]
            variance = density[cell]/g.volume[cell]*pic.s.get('ln_lambda',8.)*h*(charges*e**2*(1/ma+1/mb))**2/(8*np.pi*epsilon_0**2*speed**3)
            normal = np.sqrt(-2*np.log(rand(11)))*np.cos(2*np.pi*rand(12))
            a[i,x+3:x+6],a[j,y+3:y+6] = scatter(v,w,ma*a[i,15-x],mb*a[j,15-y],
                                                   variance,normal,2*np.pi*rand(13))
            pic.stats[mode] += len(i)
            pic.stats[3] += (variance>.1).sum()
        if mode!=2 or not pic.local:
            continue
        z = a[j,14].astype(int)
        we,wi = a[i,15],a[j,7]
        n = pic.ions_n[cell]/g.volume[cell]
        energy = .5*m_e*(a[i,3:6]**2).sum(axis=1)
        loss = np.zeros_like(energy)
        cross = np.zeros_like(energy)
        for stage in range(1,pic.s.get('z_max',1)):
            use = z==stage
            loss[use] = e*pic.xs[4*(2+stage)+2]
            cross[use] = sigma(pic.xs,2+stage,energy[use]/e)
        capture = (we>=wi*(1-1.e-13))&(rand(14)<-np.expm1(-h*pic.rates[4]*n))
        up = (~capture)&(we*energy>wi*loss)&(rand(15)<-np.expm1(-h*n*cross*np.sqrt(2*energy/m_e)))
        # Merge the emitted electron at the incident particle, preserving total kinetic
        # energy less threshold. Both partners occupy the same NGP control volume.
        ratio = (we[up]*energy[up]-wi[up]*loss[up])/((we[up]+wi[up])*energy[up])
        a[i[up],3:6] *= np.sqrt(ratio)[:,None]
        a[i[up],15] += wi[up]
        a[j[up],14] += 1
        remainder = we[capture]-wi[capture]
        a[i[capture],15] = np.where(remainder>1.e-13*wi[capture],remainder,0.)
        a[i[capture],6] = a[i[capture],15]>0
        a[j[capture],14] -= 1
        pic.stats[4] += up.sum()
        pic.events[3] += capture.sum()
        pic.stats[5] += (capture&(i!=j)).sum()
        pic.stats[6] += (wi[up]*loss[up]).sum()
        if pic.s.get('pic_heat'):
            np.add.at(pic.release,cell[capture],wi[capture]*energy[capture])
