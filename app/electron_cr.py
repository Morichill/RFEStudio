"""Implicit local CR step at frozen empirical EEDF. SI units."""
import numpy as np
from scipy.constants import k


def solve(pop,edges,rates):
    """rates[cell,edge,up/down] already includes electron density and dt."""
    count,levels = pop.shape
    mat = np.broadcast_to(np.eye(levels),(count,levels,levels)).copy()
    for i,(l,u) in enumerate(edges):
        up,down = rates[:,i].T
        mat[:,l,l] += up
        mat[:,u,l] -= up
        mat[:,u,u] += down
        mat[:,l,u] -= down
    after = np.linalg.solve(mat,pop[:,:,None])[:,:,0]
    if (not np.isfinite(after).all() or (after<0).any() or
            not np.allclose(after.sum(1),pop.sum(1),rtol=1.e-10,atol=0.)):
        raise ArithmeticError('Неустойчивая матрица ФРЭЭ–CR. Уменьшите шаг газа.')
    return after,after[:,np.asarray(edges)]*rates


def advance(f,mom,extra,dt):
    p = f.p
    w = mom[:,0]
    volume = p.grid.volume
    thermal = 1.5*k*w*mom[:,4]
    # No direction for a thermal rescaling in a cold or single-particle cell.
    active = np.flatnonzero((np.asarray(extra['effective'])>1.+1.e-9)&(mom[:,4]>1.e-12))
    count = len(f.edges)
    pairs = [(l,u) for _,l,u,*_ in f.edges]
    gaps = np.array([edge[3] for edge in f.edges])
    coeff = np.array([r['coefficient_m3s'] for r in extra['rates'][-2*count:]]).T
    coeff = coeff.reshape(len(w),count,2)
    scale = np.ones_like(w)
    for start in range(0,len(active),512):
        if f.progress:
            f.progress()
        idx = active[start:start+512]
        pop = np.column_stack([q[idx,5:] for q in f.q])
        rates = coeff[idx]*(dt*w[idx]/volume[idx])[:,None,None]
        after,events = solve(pop,pairs,rates)
        events *= volume[idx,None,None]
        need = (events[:,:,0]-events[:,:,1])@gaps
        # Bound the entire update by the available random energy. Convex
        # blending preserves each species and the net count on every edge.
        limited = need>thermal[idx]
        if limited.any():
            fraction = thermal[idx][limited]/need[limited]
            after[limited] = pop[limited]*(1.-fraction[:,None])+after[limited]*fraction[:,None]
            events[limited] *= fraction[:,None,None]
            need[limited] = thermal[idx][limited]
            f.cr_limited += int(limited.sum())
        scale[idx] = np.sqrt(1.-need/thermal[idx])
        for q,ids in zip(f.q,f.indices):
            q[idx,5:] = after[:,ids]
        f.eedf_counts += events.sum(0)
    if not active.size:
        return
    if p.gpu:
        from kinetic_gpu import launch,geometry,P
        card = p.gpu
        state = P(card.static['rate_input'])
        card.upload(state,np.column_stack((mom[:,1:4],scale)),'cr_rescale')
        launch(card,'cr_rescale',len(p.data),P(card.static['pic_pairs']),geometry(p),state)
    else:
        from electron_pic import locate
        live = p.data[:,6]>0
        cell = locate(p.grid,p.data[live,:3])
        v = p.data[live,3:6]
        p.data[live,3:6] = v+(scale[cell,None]-1.)*(v-mom[cell,1:4])
    p.ke -= ((f.eedf_counts[:,0]-f.eedf_counts[:,1])@gaps)
