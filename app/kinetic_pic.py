"""Two-species, variable-charge PIC-MCC on leaf cells. SI unless labeled."""
import numpy as np
from scipy.constants import atomic_mass,c,e,m_e,k,epsilon_0
from electron_pic import locate,boris,Electrons
from lxcat import pack,sigma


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
        self.mass = s.get('ion_u',40.)*atomic_mass
        self.tick = self.error = self.crossings = self.before = self.after = 0
        self.events = np.zeros(5)
        self.stats = np.zeros(8)
        self.xs = pack(s)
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
        init = Electrons(g,ne,np.full(g.n,s.get('pic_K',300.)),s.get('ppc',8))
        self.n = len(init.w)
        self.slots = s.get('pic_slots',8) if self.mcc and (self.rates[3] or 'impact' in s.get('lxcat',{})) else 1
        self.data = np.zeros((self.n*self.slots,16))
        a = self.data[:self.n]
        a[:,:3] = a[:,8:11] = init.x
        a[:,3:6] = init.v
        a[:,6] = a[:,14] = 1.
        a[:,7] = a[:,15] = init.w
        if self.mobile:
            v = np.random.default_rng(self.seed).normal(size=(self.n//2,3))*np.sqrt(k*s.get('ion_K',300.)/self.mass)
            a[::2,11:14],a[1::2,11:14] = v,-v
        self.total = init.w.sum()
        self.rebin(g)

    def rebin(self,g):
        self.grid = g
        if self.links is not g.links:
            self.links = g.links
            self.release = np.zeros(g.n)
            self.wall = np.zeros(g.n)
            self.current = np.zeros(len(g.a))
            self.lookup = {}
            for f,(i,j,d,s) in enumerate(zip(g.a,g.b,g.axis,g.sign)):
                self.lookup[i,j,d,s] = (f,1)
                if j>=0:
                    self.lookup[j,i,d,-1] = (f,-1)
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
        self.ki = .5*self.mass*np.sum((a[:,7]*(a[:,14]>0))[:,None]*a[:,11:14]**2)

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
        speed = np.linalg.norm(a[idx,3:6],axis=1)
        energy = .5*m_e*speed**2
        elastic,excite,ion = (sigma(self.xs,j,energy/e) for j in range(3))
        total = elastic+excite+ion
        hit = (~recombine)&(u(1)<-np.expm1(-h*neutral*total*speed))
        choice = u(2)*total
        birth = hit&(choice<ion)
        excited = hit&~birth&(choice<ion+excite)
        scatter = hit&~birth&~excited
        loss = self.xs[6]*e
        a[idx[excited],3:6] *= np.sqrt(1-loss/energy[excited])[:,None]
        self.stats[7] += excited.sum()
        if self.s.get('pic_heat'):
            np.add.at(self.release,cell[excited],a[idx[excited],15]*loss)
            np.add.at(self.release,cell[recombine],a[idx[recombine],15]*energy[recombine])
        z,phi = 2*u(3)-1,2*np.pi*u(4)
        r = np.sqrt(1-z*z)
        direction = np.column_stack((r*np.cos(phi),r*np.sin(phi),z))
        a[idx[scatter],3:6] = speed[scatter,None]*direction[scatter]
        self.events[0] += scatter.sum()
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
            ids = idx[birth]
            v = direction[birth]*np.sqrt((energy[birth,None]-self.xs[10]*e)/m_e)
            a[ids,3:6] = v
            child = dest[birth]
            a[child,:3] = a[child,8:11] = a[ids,:3]
            a[child,3:6] = -v
            a[child,11:14] = 0.
            a[child,7] = a[child,15] = a[ids,15]
            a[child,6] = a[child,14] = 1.
            self.events[2] += len(ids)
        if self.mobile:
            idx = np.flatnonzero(a[:,14])
            exchange = u(5)<-np.expm1(-h*neutral*cx*np.linalg.norm(a[idx,11:14],axis=1))
            if self.s.get('pic_heat'):
                js = idx[exchange]
                np.add.at(self.release,locate(g,a[js,8:11]),.5*self.mass*a[js,7]*(a[js,11:14]**2).sum(axis=1))
            a[idx[exchange],11:14] = 0.
            self.events[1] += exchange.sum()

    def push(self,g,E,B,h):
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
            factor = -q*m_e/(m*e)
            v = boris(a[ids,d+3:d+6],E[cell],B[cell],h*factor*a[ids,d+6,None])
            if np.any(np.linalg.norm(v,axis=1)>.3*c):
                raise ValueError('PIC: скорость выше 0,3c.')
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
                if axis==2 and self.s.get('pic_heat'):
                    bottom = end<0
                    ix = ids[bottom]
                    np.add.at(self.wall,cell[bottom],.5*m*a[ix,15-d]*(a[ix,d+3:d+6]**2).sum(axis=1))
                a[ids[~keep],d+6] = 0.
                ids,cell = ids[keep],other[keep]
        self.current /= h*g.face_area
        delta = h*(g.incidence@self.current)
        old = self.charge
        self.rebin(g)
        self.tick += 1
        self.error = max(self.error,float(abs(self.charge-old-delta).sum()/(e*self.total)))
        return J/g.volume[:,None]
