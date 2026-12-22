"""Implicit local CR step with optional midpoint empirical EEDF. SI units."""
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


def double_step(pop,pairs,rates,levels=False,refresh=None,weights=None,budget=None,causes=None):
    full,direct = solve(pop,pairs,rates)
    mid,first = solve(pop,pairs,.5*rates)
    revised = refresh(first,mid) if refresh else rates
    end,second = solve(mid,pairs,.5*revised)
    total = np.maximum(pop.sum(1),1.e-100)
    diff = np.abs(end-full)
    error = diff.sum(1)/total
    if levels:
        reference = np.maximum(np.maximum(end,full),1.e-12*total[:,None])
        scaled = diff/reference
        if weights is not None:
            scaled *= weights
        error = np.maximum(error,scaled.max(1))
    result = end,.5*(mid+end),first+second,error
    if budget is None:
        return result
    gaps,available,*groups = budget
    delta = first+second-direct
    changes = (delta[:,:,0]-delta[:,:,1])*gaps
    maximum = np.abs(changes.sum(1))
    if causes is not None:
        causes[0] = maximum/available
    if groups:
        if len(groups)>1:
            ratio = maximum/available/groups[1]
        for gas in np.unique(groups[0]):
            part = np.abs(changes[:,groups[0]==gas].sum(1))
            maximum = np.maximum(maximum,part)
            if causes is not None:
                causes[1+gas] = part/available
            if len(groups)>1:
                ratio = np.maximum(ratio,part/available/groups[2][gas])
        if len(groups)>1:
            return (*result,maximum/available,ratio)
    return (*result,maximum/available)


def particle_order(p):
    from electron_pic import locate
    live = np.flatnonzero(p.data[:,6]>0)
    cell = locate(p.grid,p.data[live,:3])
    return live[np.argsort(cell,kind='stable')],np.r_[0,np.bincount(cell,minlength=p.grid.n).cumsum()]


def midpoint_cpu(p,idx,state,h,first,gaps,energy,order=None,shape=None):
    """Trial dilation about the local electron mean, without mutating PIC."""
    ids,bounds = order if order is not None else particle_order(p)
    counts = bounds[idx+1]-bounds[idx]
    row = np.repeat(np.arange(len(idx)),counts)
    offsets = bounds[idx]-np.cumsum(counts)+counts
    live = ids[offsets[row]+np.arange(len(row))]
    v,w = p.data[live,3:6],p.data[live,15]
    loss = (first[:,:,0]-first[:,:,1])@gaps
    scale = np.sqrt(np.maximum(0.,1.-loss/energy))
    offset = 0.
    if shape is not None:
        mid,mom = shape
        offset = trial_shape(p,idx,state,h,mid,mom,row,v,w,scale)
    r = np.empty_like(first)
    for j,(g,_,_,gap,up,down,_) in enumerate(p.edges):
        u,d = np.split(state[idx[row],6*g:6*g+6],2,axis=1)
        speed = np.linalg.norm(v-u+(scale[row,None]-1.)*(v-d)+offset,axis=1)
        E = .5*m_e*speed**2
        flux = w*speed/np.maximum(E,1.e-60)
        r[:,j,0] = np.bincount(row,flux*(E>gap),minlength=len(idx))*up
        r[:,j,1] = np.bincount(row,flux,minlength=len(idx))*down
    return r*(h/p.grid.volume[idx])[:,None,None]


def trial_shape(p,idx,state,h,mid,mom,row,v,w,scale):
    """Difference from affine prediction. No state changes during a retry."""
    cells = idx[row]
    d = v-mom[cells,1:4]
    loss = np.zeros(len(v))
    for g,l,u,gap,up,down,_ in p.edges:
        speed = np.linalg.norm(v-state[cells,6*g:6*g+3],axis=1)
        E = .5*m_e*speed**2
        loss += gap*speed/np.maximum(E,1.e-60)*(np.where(E>gap,up*mid[row,l],0.)-down*mid[row,u])
    en = .5*m_e*np.sum(d*d,1)
    ratio = np.divide(.5*h[row]*loss,en,out=np.zeros_like(loss),where=en>0.)
    y = d*np.sqrt(np.maximum(0.,1.-ratio))[:,None]
    def mean(x):
        return np.bincount(row,w*x,minlength=len(idx))[row]/mom[cells,0]
    centre = np.column_stack([mean(c) for c in y.T])
    second = mean(np.sum(y*y,1))
    var = second-np.sum(centre*centre,1)
    good = var>1.e-13*second
    offset = np.zeros_like(v)
    offset[good] = scale[row[good],None]*((y-centre)[good]*
        np.sqrt(3*k/m_e*mom[cells[good],4]/var[good])[:,None]-d[good])
    return offset


def relative(f,mom,coeff=None):
    mass = np.column_stack([q[:,0] for q in f.q])
    weights = mass/mass.sum(1,keepdims=True)
    if f.p.s.get('gas_cr_species'):
        # Partition a common impulse by occupied collision strengths.
        actual = f.p.s.get('gas_cr_rate_recoil',False)
        if f.p.gpu:
            strength = cr_device.activity(f.p,actual)
        else:
            strength = np.zeros_like(mass)
            pop = np.column_stack([q[:,5:] for q in f.q])
            for i,(g,l,u,_,up,down,_) in enumerate(f.edges):
                if actual:
                    up,down = coeff[:,i].T
                strength[:,g] += pop[:,l]*up+pop[:,u]*down
        total = strength.sum(1,keepdims=True)
        np.divide(strength,total,out=weights,where=total>0)
    rho = 1./np.sum(weights**2/mass,axis=1)
    gas = sum(weights[:,j,None]*q[:,1:4]/q[:,:1] for j,q in enumerate(f.q))
    factors = weights*rho[:,None]/mass
    me = m_e*mom[:,0]
    mg = rho*f.p.grid.volume
    delta = mom[:,1:4]-gas
    reduced = me*mg/(me+mg)
    return .5*reduced*np.sum(delta**2,1),delta,me/(me+mg),factors


def drift_exchange(f,delta,share,scale,factors):
    p = f.p
    base = ((1.-scale)*share)[:,None]*delta
    for j,q in enumerate(f.q):
        shift = base*factors[:,j,None]
        work = np.sum(shift*(q[:,1:4]+.5*q[:,:1]*shift),1)
        q[:,1:4] += q[:,:1]*shift
        q[:,4] += work
        J = work@p.grid.volume
        f.exchange_J += J
        f.cr_work += J
        f.cr_component_J[j] += J
        p.ke -= J
    dv = ((scale-1.)*(1.-share))[:,None]*delta
    if p.gpu:
        from kinetic_gpu import launch,geometry,P
        card = p.gpu
        state = P(card.static['rate_input'])
        card.upload(state,dv,'cr_shift')
        launch(card,'cr_shift',len(p.data),P(card.static['pic_pairs']),geometry(p),state)
    else:
        from electron_pic import locate
        live = p.data[:,6]>0
        p.data[live,3:6] += dv[locate(p.grid,p.data[live,:3])]


def advance(f,mom,extra,dt):
    from electron_spectra import sample
    p = f.p
    volume = p.grid.volume
    fraction = p.s.get('gas_cr_fraction',0.)
    selective = p.s.get('gas_cr_selective',False)
    pairs = [(l,u) for _,l,u,*_ in f.edges]
    gaps = np.array([edge[3] for edge in f.edges])
    groups = (np.array([edge[0] for edge in f.edges]),) if p.s.get('gas_cr_components') else ()
    count = len(pairs)
    size = cr_device.batch(len(f.levels))
    # Integer ticks on a dyadic mesh prevent drift at gas synchronization.
    tol = p.s.get('gas_cr_tol',0.)
    drift = p.s.get('gas_cr_drift',False)
    mid = p.s.get('gas_cr_mid',False)
    levels = p.s.get('gas_cr_levels',False)
    etol = p.s.get('gas_cr_energy_tol',0.)
    limits = p.s.get('gas_energy_tols',[])
    if limits:
        groups += (etol,limits)
    estimate = bool(tol or etol)
    ticks = 32 if fraction or estimate else 1
    remaining = None if p.gpu else np.full(len(volume),ticks)
    if p.s.get('gas_leaf_rates'):
        f.leaf_trials = np.zeros((len(volume),2),dtype=np.int64)
        f.leaf_boxes = p.grid.cells.copy()
    initial = ticks
    order = particle_order(p) if mid and not p.gpu else None
    from multifluid import level_weights
    weights = level_weights(p.s,f.levels)
    if p.gpu:
        cr_device.begin(f,weights)
    while True:
        coeff = None
        if not p.gpu:
            coeff = np.array([r['coefficient_m3s'] for r in extra['rates'][-2*count:]]).T
            coeff = coeff.reshape(len(volume),count,2)
        thermal = 1.5*k*mom[:,0]*mom[:,4]
        if drift:
            reservoir,delta,share,factors = relative(f,mom,coeff)
            thermal += reservoir
        state = None
        if mid:
            fields = []
            for j,q in enumerate(f.q):
                correction = ((1.-share+share*factors[:,j])[:,None]*delta if drift else 0.)
                fields.extend((q[:,1:4]/q[:,:1],mom[:,1:4]-correction))
            state = np.column_stack(fields)
        if p.gpu:
            active = cr_device.queue(p,initial,state)
            initial = 0
            f.cr_queued += len(active)
        else:
            remaining[(np.asarray(extra['effective'])<=1.+1.e-9)|(mom[:,4]<=1.e-12)] = 0
            active = np.flatnonzero(remaining)
        if not active.size:
            break
        scale = np.ones(len(volume))
        targets = np.zeros((len(volume),0 if p.gpu else 2*count)) if selective else None
        touched = np.zeros(len(volume))
        f.cr_steps += 1
        for start in range(0,len(active),size):
            idx = active[start:start+size]
            step = np.zeros(len(idx)) if p.gpu else remaining[idx].copy()
            while idx.size:
                if f.progress:
                    f.progress()
                pop = None if p.gpu else np.column_stack([q[idx,5:] for q in f.q])
                h = dt*step/ticks
                if p.gpu:
                    after,avg,events,meta = cr_device.solve(p,pop,idx,dt/ticks/volume[idx],
                                                           step,thermal[idx]/volume[idx],fraction,tol,start,levels,mid,dt/ticks,etol)
                    step = meta[0].astype(int)
                    h = dt*step/ticks
                    error,energy_error = meta[2:4]
                    rejected = int(meta[1].sum())
                    if rejected:
                        mask = meta[1]>0
                        f.record_retries(idx[mask],meta[1,mask],meta[5:12,mask])
                    if mid:
                        f.cr_mid += len(idx)+rejected
                    f.cr_gpu += (len(idx)+rejected)*(3 if estimate else 1)
                else:
                    rates = coeff[idx]*(h*mom[idx,0]/volume[idx])[:,None,None]
                    energy_error = np.zeros(len(idx))
                    if estimate:
                        refresh = None
                        if mid:
                            f.cr_mid += len(idx)
                            def refresh(first,mid_pop):
                                return midpoint_cpu(p,idx,state,h,first,gaps,thermal[idx]/volume[idx],order,
                                                    (mid_pop,mom) if selective else None)
                        causes = np.zeros((5,len(idx))) if etol else None
                        trial = double_step(pop,pairs,rates,levels,refresh,weights,
                                            (gaps,thermal[idx]/volume[idx],*groups) if etol else None,causes)
                        after,avg,events,error = trial[:4]
                        if etol:
                            energy_error = trial[4]
                    else:
                        after,events = solve(pop,pairs,rates)
                        avg,error = after,np.zeros(len(idx))
                events *= volume[idx,None,None]
                need = (events[:,:,0]-events[:,:,1])@gaps
                if not np.isfinite(need).all():
                    raise ArithmeticError('Недопустимый обмен энергией ФРЭЭ–CR.')
                over = (need>fraction*thermal[idx]) if fraction else np.zeros(len(idx),bool)
                if not np.isfinite(error).all() or not np.isfinite(energy_error).all():
                    raise ArithmeticError('Недопустимая оценка ошибки CR.')
                excessive = (tol>0)&(error>tol)
                if limits:
                    usage = meta[4] if p.gpu else trial[5]
                    if not np.isfinite(usage).all():
                        raise ArithmeticError('Недопустимая относительная ошибка энергии газа.')
                    energy_excess = usage>1.
                else:
                    energy_excess = energy_error>etol
                retry = (over|excessive|energy_excess)&(step>1) if not p.gpu else np.zeros(len(idx),bool)
                if p.s.get('gas_leaf_rates'):
                    rejected_counts = meta[1].astype(np.int64) if p.gpu else retry.astype(np.int64)
                    f.leaf_trials[idx,0] += rejected_counts
                    f.leaf_trials[idx,1] += rejected_counts+~retry
                if limits:
                    f.cr_energy_usage = max(f.cr_energy_usage,float(usage[~retry].max(initial=0.)))
                f.cr_energy_floor += int((energy_excess&~retry).sum())
                f.cr_energy_error = max(f.cr_energy_error,float(energy_error[~retry].max(initial=0.)))
                f.cr_error_floor += int((excessive&~retry).sum())
                f.cr_error = max(f.cr_error,float(error[~retry].max(initial=0.)))
                if retry.any():
                    rejected = np.zeros((7,int(retry.sum())),np.int64)
                    rejected[0],rejected[1] = over[retry],excessive[retry]
                    if etol:
                        bounds = np.array([etol,*limits,*([etol]*(4-len(limits)))])
                        rejected[2:] = causes[:,retry]>bounds[:,None]
                    f.record_retries(idx[retry],np.ones(rejected.shape[1],np.int64),rejected)
                f.cr_floor += int((over&~retry).sum())
                ok = ~retry
                cells = idx[ok]
                if cells.size:
                    if not p.gpu:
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
                        if not p.gpu:
                            selected = avg[ok][:,np.asarray(pairs)]
                            targets[cells] = (selected*(h[ok]*factor)[:,None,None]).reshape(len(cells),-1)
                        touched[cells] = 1.
                    if not p.gpu:
                        updated = after[ok]*factor[:,None]+pop[ok]*(1.-factor[:,None])
                        for q,ids in zip(f.q,f.indices):
                            q[cells,5:] = updated[:,ids]
                    f.eedf_counts += (events[ok]*factor[:,None,None]).sum(0)
                idx,step = idx[retry],step[retry]//2
        update_velocities(f,mom,scale,targets,touched)
        if drift:
            drift_exchange(f,delta,share,scale,factors)
        if not (cr_device.pending(p) if p.gpu else remaining.any()):
            break
        extra = {}
        mom,_ = sample(p,(),extra,kinetics_only=True)
    if p.gpu:
        cr_device.finish(f)
    p.ke -= (f.eedf_counts[:,0]-f.eedf_counts[:,1])@gaps
