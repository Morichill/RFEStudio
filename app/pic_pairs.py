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
            ma,mb = (pic.mi[i] if left else m_e),(pic.mi[j] if right else m_e)
            v,w = a[i,x+3:x+6],a[j,y+3:y+6]
            charges = a[i,x+6]*a[j,y+6]
            speed = np.maximum(np.linalg.norm(v-w,axis=1),1.e-12)
            density = (pic.electrons,pic.ions_n,np.minimum(pic.electrons,pic.ions_n))[mode]
            log = pic.s.get('ln_lambda',8.)
            dense = pic.s.get('dense_pairs')
            if dense:
                from mixture import screen
                T = max(pic.s.get('pic_K',300.),1.)
                log,ef = screen(pic.electrons[cell]/g.volume[cell],T,1/(1/ma+1/mb),speed,charges)
            variance = density[cell]/g.volume[cell]*log*h*(charges*e**2*(1/ma+1/mb))**2/(8*np.pi*epsilon_0**2*speed**3)
            normal = np.sqrt(-2*np.log(rand(11)))*np.cos(2*np.pi*rand(12))
            va,vb = scatter(v,w,ma*a[i,15-x],mb*a[j,15-y],
                                                   variance,normal,2*np.pi*rand(13))
            if dense and mode!=1:
                from scipy.constants import k
                from quantum import eta
                mu = k*T*eta(ef/k,np.full_like(ef,T))
                def vacancy(v):
                    return 1/(1+np.exp(np.minimum(700,(mu-.5*m_e*(v*v).sum(axis=1))/(k*T))))
                accept = rand(16)<vacancy(va)*(vacancy(vb) if not mode else 1.)
                pic.ledger[7] += (~accept).sum()
                va[~accept],vb[~accept] = v[~accept],w[~accept]
            a[i,x+3:x+6],a[j,y+3:y+6] = va,vb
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
            threshold,section = pic.ladder[pic.kind[j],stage-1].T
            own = use&(threshold>0.)
            loss[own] = e*threshold[own]
            cross[own] = section[own]*(energy[own]>loss[own])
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
        pic.ledger[9] += (wi[up]*loss[up]).sum()
        js = j[capture]
        released = wi[capture]*(energy[capture]+(a[js,14]==0)*.5*pic.mi[js]*(a[js,11:14]**2).sum(axis=1))
        if pic.feedback:
            final = a[js,14]==0
            pic.fluids.capture(cell[capture][final],i[capture][final],js[final])
            released[final] = 0.
        pic.ledger[4] += released.sum()
        if pic.s.get('pic_heat'):
            np.add.at(pic.release,cell[capture],released)
