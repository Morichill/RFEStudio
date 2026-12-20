"""Implicit local CR step at frozen empirical EEDF. SI units."""
import numpy as np
from scipy.constants import k,m_e
import cr_device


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


def reshape_cpu(p,state):
    from electron_pic import locate
    ids = np.flatnonzero(p.data[:,6]>0)
    cell = locate(p.grid,p.data[ids,:3])
    mask = state[cell,5]>0
    cell,ids = cell[mask],ids[mask]
    v,w = p.data[ids,3:6],p.data[ids,15]
    u = state[cell,:3]
    d = v-u
    start = 6+3*len(p.fluids.q)
    loss = np.zeros(len(ids))
    for j,(g,_,_,gap,up,down,_) in enumerate(p.edges):
        speed = np.linalg.norm(v-state[cell,6+3*g:9+3*g],axis=1)
        E = .5*m_e*speed**2
        l,h = state[cell,start+2*j:start+2*j+2].T
        loss += gap*speed/np.maximum(E,1.e-60)*(np.where(E>gap,up*l,0.)-down*h)
    en = .5*m_e*np.sum(d*d,1)
    y = d*np.sqrt(np.maximum(0.,1.-np.divide(loss,en,out=np.zeros_like(loss),where=en>0)))[:,None]
    def average(x):
        return np.bincount(cell,w*x,minlength=len(state))[cell]/state[cell,3]
    mean = np.column_stack([average(a) for a in y.T])
    second = average(np.sum(y*y,1))
    var = second-np.sum(mean*mean,1)
    good = var>1.e-13*second
    z = d*state[cell,-1,None]
    z[good] = (y-mean)[good]*np.sqrt(state[cell[good],4]/var[good])[:,None]
    p.data[ids,3:6] = u+z


def update_velocities(f,mom,scale,targets,active):
    p = f.p
    if targets is not None:
        gas = np.column_stack([q[:,1:4]/q[:,:1] for q in f.q])
        state = np.column_stack((mom[:,1:4],mom[:,0],3*k/m_e*mom[:,4]*scale**2,
                                 active,gas,targets,scale))
        if p.gpu:
            cr_device.reshape(p,state)
        else:
            reshape_cpu(p,state)
    elif p.gpu:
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


def advance(f,mom,extra,dt):
    from electron_spectra import sample
    p = f.p
    volume = p.grid.volume
    fraction = p.s.get('gas_cr_fraction',0.)
    selective = p.s.get('gas_cr_selective',False)
    pairs = [(l,u) for _,l,u,*_ in f.edges]
    gaps = np.array([edge[3] for edge in f.edges])
    count = len(pairs)
    size = cr_device.batch(len(f.levels))
    # Integer ticks on a dyadic mesh prevent drift at gas synchronization.
    ticks = 32 if fraction else 1
    remaining = np.full(len(volume),ticks)
    while True:
        thermal = 1.5*k*mom[:,0]*mom[:,4]
        remaining[(np.asarray(extra['effective'])<=1.+1.e-9)|(mom[:,4]<=1.e-12)] = 0
        active = np.flatnonzero(remaining)
        if not active.size:
            break
        if not p.gpu:
            coeff = np.array([r['coefficient_m3s'] for r in extra['rates'][-2*count:]]).T
            coeff = coeff.reshape(len(volume),count,2)
        scale = np.ones(len(volume))
        targets = np.zeros((len(volume),2*count)) if selective else None
        touched = np.zeros(len(volume))
        f.cr_steps += 1
        for start in range(0,len(active),size):
            idx = active[start:start+size]
            step = remaining[idx].copy()
            while idx.size:
                if f.progress:
                    f.progress()
                pop = np.column_stack([q[idx,5:] for q in f.q])
                h = dt*step/ticks
                if p.gpu:
                    after,events = cr_device.solve(p,pop,idx,h/volume[idx])
                    f.cr_gpu += len(idx)
                    if (not np.isfinite(after).all() or (after<0).any() or
                            not np.allclose(after.sum(1),pop.sum(1),rtol=1.e-10,atol=0.)):
                        raise ArithmeticError('Неустойчивая матрица CR на GPU. Уменьшите шаг газа.')
                else:
                    rates = coeff[idx]*(h*mom[idx,0]/volume[idx])[:,None,None]
                    after,events = solve(pop,pairs,rates)
                events *= volume[idx,None,None]
                need = (events[:,:,0]-events[:,:,1])@gaps
                if not np.isfinite(need).all():
                    raise ArithmeticError('Недопустимый обмен энергией ФРЭЭ–CR.')
                over = (need>fraction*thermal[idx]) if fraction else np.zeros(len(idx),bool)
                retry = over&(step>1)
                f.cr_retries += int(retry.sum())
                f.cr_floor += int((over&~retry).sum())
                ok = ~retry
                cells = idx[ok]
                if cells.size:
                    remaining[cells] -= step[ok]
                    f.cr_min = min(f.cr_min,float(step[ok].min()/ticks))
                    cost = need[ok]
                    energy = thermal[cells]
                    limited = cost>energy
                    factor = np.ones_like(cost)
                    factor[limited] = energy[limited]/cost[limited]
                    f.cr_limited += int(limited.sum())
                    scale[cells] = np.sqrt(np.maximum(0.,1.-cost/energy))
                    if selective:
                        targets[cells] = (after[ok][:,np.asarray(pairs)]*
                                          (h[ok]*factor)[:,None,None]).reshape(len(cells),-1)
                        touched[cells] = 1.
                    updated = after[ok]*factor[:,None]+pop[ok]*(1.-factor[:,None])
                    for q,ids in zip(f.q,f.indices):
                        q[cells,5:] = updated[:,ids]
                    f.eedf_counts += (events[ok]*factor[:,None,None]).sum(0)
                idx,step = idx[retry],step[retry]//2
        update_velocities(f,mom,scale,targets,touched)
        if not remaining.any():
            break
        extra = {}
        mom,_ = sample(p,(),extra,kinetics_only=True)
    p.ke -= (f.eedf_counts[:,0]-f.eedf_counts[:,1])@gaps
