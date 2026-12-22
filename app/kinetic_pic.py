"""Multispecies, variable-charge PIC-MCC on leaf cells. SI unless labeled."""
import numpy as np
from scipy.constants import atomic_mass,c,e,m_e,k,epsilon_0
from electron_pic import locate,boris,Electrons
import neutral_gas
import dcs


def ion_products(incoming,target,mass,threshold,direction,opal,draw,second=None):
    """Three products in the lab. M is shared by neutral and ion in this model."""
    ratio = m_e/(mass+2*m_e)
    offset = incoming-2*target
    center = target+ratio[:,None]*offset
    relative = incoming-target
    excess = .5*m_e*((relative*relative).sum(1)+(target*target).sum(1)
                     -ratio*(offset*offset).sum(1))-threshold
    if np.any(excess<=0.):
        raise ArithmeticError('Недостаточная энергия ионизации в системе центра масс.')
    sec = .5*excess
    if opal:
        sec = opal*np.tan(draw*np.arctan(sec/opal))
    a,b = np.sqrt(2*(excess-sec)/m_e),np.sqrt(2*sec/m_e)
    if second is None:
        second = -direction
    one,two = a[:,None]*direction,b[:,None]*second
    pair = one+two
    scale = np.sqrt(excess/(excess+.5*m_e*(m_e/mass)*(pair*pair).sum(1)))
    return (center+one*scale[:,None],center+two*scale[:,None],
            center-((m_e/mass)*scale)[:,None]*pair,sec*scale**2)


def recoil_velocity(incoming,rotated,energy,loss,mass):
    """Target frame. rotated already has the fixed-target outgoing speed."""
    b = 1./(1.+m_e/mass)
    factor = np.sqrt(np.maximum(0.,b*(b*energy-loss))/np.maximum(energy-loss,1.e-300))
    return (1.-b[:,None])*incoming+factor[:,None]*rotated


def angular(v,z,phi,g):
    """Henyey–Greenstein polar cosine about incoming gas-frame velocity."""
    axis = v/np.linalg.norm(v,axis=1)[:,None]
    ref = np.zeros_like(axis)
    ref[:,2] = 1.
    ref[np.abs(axis[:,2])>.9] = [1.,0.,0.]
    a = np.cross(axis,ref)
    a /= np.linalg.norm(a,axis=1)[:,None]
    mu = np.clip((2*z+g*(3+z*z+g*(2*z+g*(z*z-1))))/(2*(1+g*z)**2),-1.,1.)
    tangent = np.cos(phi)[:,None]*a+np.sin(phi)[:,None]*np.cross(axis,a)
    return mu[:,None]*axis+np.sqrt(1-mu**2)[:,None]*tangent


def random01(indices,tick,channel,seed):
    # Counter hash, identical unsigned operations in OpenCL and NumPy.
    x = indices.astype(np.uint32) ^ np.uint32((seed+tick*0x9e3779b9+channel*0x85ebca6b)&0xffffffff)
    x ^= x>>16
    x *= np.uint32(0x7feb352d)
    x ^= x>>15
    x *= np.uint32(0x846ca68b)
    return ((x^(x>>16)).astype(float)+.5)/4294967296.


def divergence(faces,E):
    return np.trace((faces.ops[1]@E).reshape(-1,3,3),axis1=1,axis2=2)/c


def relax(wave,p,steps):
    # D is skew-adjoint per direction in the volume norm (zero exterior trace).
    from leaf_wave import SPLIT
    g = wave.g
    alpha = .8/np.sum((g.factor/g.spacing)**2)
    for j in range(steps+1):
        E = wave.u.sum(axis=1)[:,:3]
        r = divergence(wave.faces,E)-p.charge/(epsilon_0*g.volume)
        if j in (0,steps):
            value = epsilon_0*np.sqrt(g.volume@(r*r)/g.volume.sum())
            if not j:
                p.before = value
            if j==steps:
                p.after = value
                break
        grad = (wave.faces.ops[1]@r).reshape(-1,3)/c
        wave.u[:,:,:3] += alpha*grad[:,None,:]*SPLIT[:,:3]


class Kinetic:
    def __init__(self,g,ne,s):
        self.s = s
        self.corr_tables = neutral_gas.correlation_tables(s)
        self.corr_pack = neutral_gas.pack_correlations(self.corr_tables)
        self.mass = s.get('ion_u',40.)*atomic_mass
        self.tick = self.error = self.crossings = self.before = self.after = 0
        self.events = np.zeros(5)
        self.stats = np.zeros(8)
        self.xs,self.targets = neutral_gas.parameters(s)
        self.dcs = dcs.pack(s)
        self.dcs_report = dcs.audit(s)
        self.partial_dcs = dcs.partial_measurements(s["gas_partial_dcs"]) if s.get("gas_partial_dcs") else []
        self.dcs_experiment = dcs.experimental_convergence() if s.get('gas_dcs_experiment') else None
        self.line = s.get('cr_transition',0)
        self.gap = self.ratio_cr = 0.
        self.local = s.get('local_pairs',False) or s.get('z_max',1)>1
        self.links = None
        self.gpu = None
        self.grid = g
        self.mobile = s.get('ions',False)
        self.mcc = s.get('mcc',False)
        self.seed = s.get('pic_seed',271828)
        self.rates = np.array([s.get(x,0.) for x in ('neutral_m3','elastic_m2','cx_m2','impact_m2','alpha_m3s')],float)
        if not self.mcc:
            self.rates.fill(0.)
        self.threshold = s.get('threshold_eV',15.)*e
        init = Electrons(g,ne,np.full(g.n,s.get('pic_K',300.)),s.get('ppc',8),s.get('pic_initial_seed',271828))
        self.n = len(init.w)
        self.slots = s.get('pic_slots',8) if self.mcc and neutral_gas.births(s) else 1
        self.data = np.zeros((self.n*self.slots,16))
        a = self.data[:self.n]
        a[:,:3] = a[:,8:11] = init.x
        a[:,3:6] = init.v
        a[:,6] = a[:,14] = 1.
        a[:,7] = a[:,15] = init.w
        import mixture
        mixture.load(self,init)
        if self.mobile:
            v = np.random.default_rng(self.seed).normal(size=(self.n//2,3))*np.sqrt(k*s.get('ion_K',300.)/self.mi[::2,None][:self.n//2])
            a[::2,11:14],a[1::2,11:14] = v,-v
        import multifluid
        self.moving = s.get('gas_motion',False)
        self.feedback = s.get('gas_feedback',False)
        self.stride = multifluid.stride(s)
        self.fluids = multifluid.Fluids(self) if self.stride>16 else None
        self.edges = self.fluids.edges if self.fluids else []
        self.total = init.w.sum()
        self.rebin(g)

    def rebin(self,g):
        self.grid = g
        if self.links is not g.links:
            self.links = g.links
            self.bath = np.zeros((g.n,self.stride))
            self.release = np.zeros(g.n)
            self.wall = np.zeros(g.n)
            self.pending_current = None
            self._current = np.zeros(len(g.a))
            self.lookup = None
        if self.gpu is not None:
            from kinetic_gpu import refresh
            refresh(self)
            return
        a = self.data
        def collect(d):
            return np.bincount(locate(g,a[:,d:d+3]),a[:,15-d]*a[:,d+6],minlength=g.n)
        self.electrons = collect(0)
        self.background = collect(8)
        self.ions_n = np.bincount(locate(g,a[:,8:11]),a[:,7]*(a[:,14]>0),minlength=g.n)
        self.histogram = np.bincount(a[:,14].astype(int),minlength=5)[1:].tolist()
        self.charge = e*(self.background-self.electrons)
        self.count = int(a[:,6].sum())
        self.ion_count = int(np.count_nonzero(a[:,14]))
        self.ke = .5*m_e*np.sum((a[:,15]*a[:,6])[:,None]*a[:,3:6]**2)
        self.inventory = np.column_stack([np.bincount(self.kind,weights=a[:,7]*v,minlength=len(self.labels))
                                          for v in (a[:,14]>0,a[:,14])])
        self.ki = .5*np.sum((self.mi*a[:,7]*(a[:,14]>0))[:,None]*a[:,11:14]**2)

    @property
    def current(self):
        if self.pending_current is not None:
            self.gpu.read(self.gpu.static['pic_flux'],0,self._current,'pic_current')
            self._current /= self.grid.face_area*self.pending_current
            self.pending_current = None
        return self._current

    def collide(self,h):
        a,g = self.data,self.grid
        idx = np.flatnonzero(a[:,6])
        cell = locate(g,a[idx,:3])
        u = lambda channel: random01(idx,self.tick,channel,self.seed)
        neutral,elastic,cx,impact,alpha = self.rates
        paired = (a[idx,14]>0)&(locate(g,a[idx,8:11])==cell)
        recombine = paired&(u(0)<-np.expm1(-h*alpha*self.background[cell]/g.volume[cell]))
        if self.local:
            recombine[:] = False
        if self.slots>1:
            free = ((a[:,6]==0)&(a[:,14]==0)).reshape(self.slots,self.n)
            free[0] = False
        a[idx[recombine],6] = a[idx[recombine],14] = 0.
        self.events[3] += recombine.sum()
        js = idx[recombine]
        loss_i = .5*self.mi[js]*a[js,7]*(a[js,11:14]**2).sum(axis=1)
        speed = np.linalg.norm(a[idx,3:6],axis=1)
        energy = .5*m_e*speed**2
        if self.feedback:
            previous = a[idx,3:6].copy()
        atoms = neutral_gas.targets(self,cell,u,40) if self.moving else None
        transition = np.zeros(len(idx),int) if self.dcs.size else None
        kind,event,loss,linked = neutral_gas.sample(self,idx,cell,energy,speed,h,u,~recombine,atoms,transition)
        if atoms:
            drift = np.asarray(atoms)[kind,np.arange(len(idx))]
            active = event>0
            a[idx[active],3:6] -= drift[active]
            speed = np.linalg.norm(a[idx,3:6],axis=1)
            energy = .5*m_e*speed**2
        birth,excited,down,scatter = (event==j for j in range(1,5))
        a[idx[excited],3:6] *= np.sqrt(1-loss[excited]/energy[excited])[:,None]
        self.stats[7] += excited.sum()
        a[idx[down],3:6] *= np.sqrt(1+loss[down]/energy[down])[:,None]
        self.ledger[0] += down.sum()
        up,reverse = excited&~linked,down&~linked
        self.ledger[10] += a[idx[reverse],15]@loss[reverse]
        self.ledger[3] += a[idx[up],15]@loss[up]-a[idx[reverse],15]@loss[reverse]
        if self.feedback:
            self.fluids.capture(cell[recombine],js,js)
        else:
            self.ledger[4] += loss_i.sum()+a[js,15]@energy[recombine]
        if self.s.get('pic_heat'):
            np.add.at(self.release,cell[up],a[idx[up],15]*loss[up])
            if not self.feedback:
                np.add.at(self.release,cell[recombine],a[js,15]*energy[recombine]+loss_i)
        z,phi = 2*u(3)-1,2*np.pi*u(4)
        r = np.sqrt(1-z*z)
        direction = np.column_stack((r*np.cos(phi),r*np.sin(phi),z))
        g = self.s.get('gas_scatter_g',0.)
        if g or self.dcs.size:
            mask = event>0
            if g:
                direction[mask] = angular(a[idx[mask],3:6],z[mask],phi[mask],g)
            else:
                mask = np.zeros_like(scatter)
            if self.dcs.size:
                hits = np.flatnonzero(event>0)
                picked = np.array([dcs.scatter(self.dcs,kind[i],event[i],transition[i],
                                              energy[i]/e,.5*(z[i]+1)) for i in hits],float)
                valid = np.isfinite(picked)
                hit = hits[valid]
                direction[hit] = angular(a[idx[hit],3:6],picked[valid],phi[hit],0.)
                mask[hit] = True
            inelastic = (excited|down)&mask
            a[idx[inelastic],3:6] = np.linalg.norm(a[idx[inelastic],3:6],axis=1)[:,None]*direction[inelastic]
        a[idx[scatter],3:6] = speed[scatter,None]*direction[scatter]
        finite = self.s.get('gas_finite_mass',False)
        if finite:
            use = scatter|excited|down
            incoming = previous[use]-drift[use] if atoms else previous[use]
            signed = np.where(excited,loss,np.where(down,-loss,0.))
            a[idx[use],3:6] = recoil_velocity(incoming,a[idx[use],3:6],energy[use],signed[use],self.masses[kind[use]])
        self.events[0] += scatter.sum()
        ion_recoil = self.s.get('gas_ion_recoil',False)
        if birth.any():
            # One work item per family on GPU. Match its order even for simultaneous events.
            dest = np.full(len(idx),-1)
            for layer in np.unique(idx[birth]//self.n):
                selected = np.flatnonzero(birth&(idx//self.n==layer))
                family = idx[selected]%self.n
                target = np.argmax(free[:,family],axis=0)
                dest[selected] = np.where(target>0,target*self.n+family,-1)
                free[target,family] = False
            self.events[4] += (birth&(dest<0)).sum()
            birth &= dest>=0
            if self.feedback:
                for row in np.flatnonzero(birth):
                    if not self.fluids.reserve(kind[row],cell[row],a[idx[row],15]):
                        birth[row] = False
                        self.bath[cell[row],0] += 1
                        self.bath[cell[row],4+kind[row]] -= 1
            ids = idx[birth]
            available = energy[birth]-loss[birth]
            sec = .5*available
            if self.opal:
                sec = self.opal*np.tan(u(6)[birth]*np.arctan(sec/self.opal))
            self.ledger[2] += a[ids,15]@loss[birth]
            if ion_recoil:
                target_v = drift[birth] if atoms else np.zeros((len(ids),3))
                corr = neutral_gas.ion_correlation(self.corr_tables,kind[birth],energy[birth]/e,
                                                   self.s.get('gas_ion_cos',-1.))
                partner = -direction[birth]
                varying = corr!=-1.
                if varying.any():
                    partner[varying] = angular(direction[birth][varying],2*u(60)[birth][varying]-1,
                                               2*np.pi*u(61)[birth][varying],corr[varying])
                primary,secondary,ion_v,sec = ion_products(previous[birth],target_v,self.masses[kind[birth]],
                                                          loss[birth],direction[birth],self.opal,u(6)[birth],partner)
            self.ledger[6] += a[ids,15]@sec
            v = direction[birth]*np.sqrt(2*sec[:,None]/m_e)
            a[ids,3:6] = direction[birth]*np.sqrt(2*(available-sec)[:,None]/m_e)
            child = dest[birth]
            self.kind[child] = kind[birth]
            self.mi[child] = self.masses[kind[birth]]
            np.add.at(self.bath,(cell[birth],12+kind[birth]),1.)
            a[child,:3] = a[child,8:11] = a[ids,:3]
            a[child,3:6] = -v
            a[child,11:14] = 0.
            if ion_recoil:
                a[ids,3:6] = primary-target_v
                a[child,3:6] = secondary
                a[child,11:14] = ion_v
            a[child,7] = a[child,15] = a[ids,15]
            a[child,6] = a[child,14] = 1.
            self.events[2] += len(ids)
            if self.feedback:
                z,phi = 2*u(38)[birth]-1,2*np.pi*u(39)[birth]
                r = np.sqrt(1-z*z)
                axis = np.column_stack((r*np.cos(phi),r*np.sin(phi),z))
                for j in range(len(self.targets)):
                    mask = kind[birth]==j
                    rows = cell[birth][mask]
                    pool = self.fluids.pool(j)
                    mean = pool[rows,6:9]
                    thermal = np.sqrt(np.maximum(0.,pool[rows,9]-(mean*mean).sum(axis=1)))
                    vi = drift[birth][mask] if atoms else mean+thermal[:,None]*axis[mask]
                    if ion_recoil:
                        vi = target_v[mask]
                    else:
                        a[child[mask],11:14] = vi
                    mass = self.masses[j]*a[child[mask],7]
                    np.add.at(pool[:,3:6],rows,-mass[:,None]*vi)
                    np.add.at(pool[:,10],rows,-.5*mass*(vi*vi).sum(axis=1))
                if atoms and not ion_recoil:
                    a[child,3:6] += drift[birth]
                previous[birth] -= a[child,3:6]
        if atoms:
            # Failed births retain the incoming electron in the laboratory frame.
            a[idx[active],3:6] += drift[active]
        if self.feedback:
            for j in range(len(self.targets)):
                mask = (kind==j)&(birth|scatter|excited|down)
                if ion_recoil:
                    mask &= ~birth
                momentum = (previous[mask]-a[idx[mask],3:6])*m_e*a[idx[mask],15,None]
                np.add.at(self.fluids.pool(j)[:,3:6],cell[mask],momentum)
                if finite:
                    kick = ~birth[mask]
                    heat = (momentum[kick]**2).sum(1)/(2*self.masses[j]*a[idx[mask][kick],15])
                    np.add.at(self.fluids.pool(j)[:,10],cell[mask][kick],heat)
                if atoms:
                    work = (momentum*drift[mask]).sum(axis=1)
                    work += .5*m_e*a[idx[mask],15]*birth[mask]*(drift[mask]**2).sum(axis=1)
                    np.add.at(self.fluids.pool(j)[:,10],cell[mask],work)
        if self.mobile:
            idx = np.flatnonzero(a[:,14])
            neutral_gas.heavy(self,idx,h,u)

    def push(self,g,E,B,h,bias=None):
        if self.lookup is None:
            self.lookup = {}
            for f,(i,j,d,s) in enumerate(zip(g.a,g.b,g.axis,g.sign)):
                self.lookup[i,j,d,s] = (f,1)
                if j>=0:
                    self.lookup[j,i,d,-1] = (f,-1)
        a = self.data
        if self.local or self.s.get('coulomb'):
            from pic_pairs import match
            match(self,h)
        if self.mcc:
            self.collide(h)
        J = np.zeros((g.n,3))
        self.current.fill(0.)
        size = g.spacing*np.array(g.shape[::-1])
        for d,q,m in ((0,-e,m_e),(8,e,self.mass)):
            if d and not self.mobile:
                break
            ids = np.flatnonzero(a[:,d+6])
            cell = locate(g,a[ids,d:d+3])
            mass = self.mi[ids,None] if d else m_e
            factor = -q*m_e/(mass*e)
            v = boris(a[ids,d+3:d+6],E[cell],B[cell],h*factor*a[ids,d+6,None])
            if np.any(np.linalg.norm(v,axis=1)>.3*c):
                raise ValueError('PIC: скорость выше 0,3c.')
            mid = .5*(v+a[ids,d+3:d+6])
            dq = q*h*a[ids,15-d]*a[ids,d+6]
            self.ledger[1] += dq@np.sum(mid*E[cell],axis=1)
            if bias is not None:
                self.ledger[8] += dq@(mid@bias)
            a[ids,d+3:d+6] = v
            for axis in range(3):
                start = a[ids,d+axis]
                dx = h*a[ids,d+3+axis]
                end = start+dx
                keep = (end>=0)&(end<size[axis])
                a[ids,d+axis] = np.clip(end,0.,np.nextafter(size[axis],0.))
                other = locate(g,a[ids,d:d+3])
                change = (other!=cell)|~keep
                self.crossings += int(change.sum())
                weight = q*a[ids,15-d]*a[ids,d+6]
                valid = change&keep
                for x in np.flatnonzero(change):
                    face,orientation = self.lookup[cell[x],other[x] if keep[x] else -1,axis,1 if dx[x]>0 else -1]
                    self.current[face] += orientation*weight[x]
                part = np.ones(len(ids))
                leaves = g.cells[cell[change]]
                wall = (leaves[:,axis]+leaves[:,3]*(dx[change]>0))*g.spacing[axis]/g.factor
                part[change] = np.clip((wall-start[change])/dx[change],0.,1.)
                val = weight*a[ids,d+3+axis]
                J[:,axis] += np.bincount(cell,part*val,minlength=g.n)
                J[:,axis] += np.bincount(other[valid],((1-part)*val)[valid],minlength=g.n)
                out = ids[~keep]
                self.ledger[5] += .5*np.sum((self.mi[out] if d else m_e)*a[out,15-d]*(a[out,d+3:d+6]**2).sum(axis=1))
                if axis==2 and self.s.get('pic_heat'):
                    bottom = end<0
                    ix = ids[bottom]
                    np.add.at(self.wall,cell[bottom],.5*(self.mi[ix] if d else m_e)*a[ix,15-d]*(a[ix,d+3:d+6]**2).sum(axis=1))
                a[ids[~keep],d+6] = 0.
                ids,cell = ids[keep],other[keep]
        self._current /= h*g.face_area
        delta = h*(g.incidence@self.current)
        old = self.charge
        self.rebin(g)
        self.tick += 1
        self.error = max(self.error,float(abs(self.charge-old-delta).sum()/(e*self.total)))
        return J/g.volume[:,None]
