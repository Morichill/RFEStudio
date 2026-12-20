"""Size sections and diagnostic inertial grains on a common AMR flow."""
import numpy as np
from scipy.constants import epsilon_0, k
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree
from grid_ops import gather


def regroup(state, rho):
    n, bins, _ = state.shape
    m, count = state[:,:,0], state[:,:,1]
    diameter = 2e9*np.cbrt(3*np.divide(m,count,out=np.zeros_like(m),where=count>0)/(4*np.pi*rho))
    index = np.searchsorted(np.geomspace(.5,100,bins-1),diameter)
    result = np.zeros_like(state)
    np.add.at(result,(np.arange(n)[:,None],index),state)
    return result


def field_operators(g, screening):
    """Integrated screened Poisson operator. Exterior faces held at zero volts."""
    i, axis, inside = g.a, g.axis, ~g.open
    j = np.maximum(g.b, 0)
    width = np.asarray(g.width)
    left = width[axis,i]
    right = width[axis,j]*inside
    conductance = 2*g.face_area/(left+right)
    u,v = i[inside],j[inside]
    off = -conductance[inside]
    diag = g.volume/screening**2 + np.bincount(i,conductance,minlength=g.n)
    diag += np.bincount(v,-off,minlength=g.n)
    matrix = diags(diag,format='csr') + csr_matrix((np.r_[off,off],
                        (np.r_[u,v],np.r_[v,u])),shape=(g.n,g.n))
    # Linear face potential, shared by both leaves of every subface.
    d = axis[inside]
    f = g.face_area[inside]/(left[inside]+right[inside])
    a,b = f*right[inside],f*left[inside]
    rows = np.r_[3*u+d,3*u+d,3*v+d,3*v+d]
    grad = csr_matrix((np.r_[-a,-b,a,b]/g.volume[rows//3],
                       (rows,np.r_[u,v,u,v])),shape=(3*g.n,g.n))
    return matrix, diags(1/diag), grad


def solve_field(grid, charge, screen_nm):
    if not screen_nm or not charge.any():
        return np.zeros((grid.n,3))
    cache = getattr(grid,'field_cache',None)
    if cache is None or cache[0] is not grid.ids or cache[1] != screen_nm:
        cache = grid.field_cache = (grid.ids,screen_nm,*field_operators(grid,screen_nm*1e-9))
    matrix,pre,grad = cache[2:]
    scale = np.max(np.abs(charge))
    potential,info = cg(matrix,charge/scale,M=pre,rtol=1e-10,atol=0.,maxiter=1000)
    if info:
        raise ArithmeticError('Не сошлось решение уравнения Пуассона на AMR.')
    potential *= scale/epsilon_0
    return (grad@potential).reshape(-1,3)


def contacts(pos, v, r, mass):
    hits = 0
    for i,j in cKDTree(pos).query_pairs(2*r.max(),output_type='ndarray'):
        dx = pos[i]-pos[j]
        length = np.linalg.norm(dx)
        if length == 0 or length >= r[i]+r[j]:
            continue
        normal = dx/length
        speed = normal@(v[i]-v[j])
        if speed < 0:
            impulse = 2*speed*normal/(mass[i]+mass[j])
            v[i] -= mass[j]*impulse
            v[j] += mass[i]*impulse
            hits += 1
    return hits


class Sections:
    def __init__(self, cfg, gas, rho):
        self.s, self.o = cfg['series'], cfg['nano']
        bins = self.s['bins']
        self.data = np.zeros((gas.grid.n,bins,3))
        self.deposit = np.zeros((gas.nr,bins,3))
        self.rho = rho
        self.rng = np.random.default_rng(42)
        self.pos = None
        self.paths = []
        self.hits = 0
        self.peak_field = 0.

    def remap(self, matrix, volume, grid, gpu):
        values = self.data.reshape(len(volume),-1)/volume[:,None]
        self.data = ((gather(matrix,values,gpu))*(grid.area*grid.weight[:,None])).reshape(grid.n,-1,3)

    def growth(self, gas, dm, y, old, data, params):
        # Moment closure: distribute the common mass increment by exposed area.
        m,n = self.data[:,:,0], self.data[:,:,1]
        born = np.maximum(0.,y[:,1]+y[:,-1]-old[:,1])
        born = np.where(dm>0,born,0.)
        # Same critical volume as the cell kinetics, including its atomic floor.
        kt = k*data[:,2]
        sat = 101325*np.exp(np.clip(params[4]*gas.atom/k*(1/params[3]-1/data[:,2]),-600,100))
        pressure = data[:,1]*kt/(data[:,0]*gas.atom)
        ls = np.log(np.maximum(pressure/sat,1.))
        rc = 2*params[5]*(gas.atom/self.rho)/(kt*np.maximum(1e-15,ls))
        seed = np.minimum(dm, born*np.maximum(gas.atom,4*np.pi*self.rho/3*rc**3))
        seed = np.where(old[:,1]>0,seed,dm)
        area = np.cbrt(m*m*n)
        share = np.divide(area,area.sum(axis=1)[:,None],out=np.zeros_like(area),
                          where=area.sum(axis=1)[:,None]>0)
        m += share*(dm-seed)[:,None]
        # Constant-kernel solution: an initial particle remains unmerged with
        # probability (N_final/N_initial)^2. Pool products at their mean mass.
        initial = n.sum(axis=1)+born
        ratio = np.minimum(1.,np.divide(y[:,1],initial,out=np.ones(len(n)),where=initial>0))
        remain = ratio**2
        self.data *= remain[:,None,None]
        seeds = np.zeros_like(self.data)
        seeds[:,0,0],seeds[:,0,1] = seed*remain,born*remain
        seeds[:,1,0] = (old[:,0]+dm)*(1-remain)
        seeds[:,1,1] = y[:,1]*(1-ratio)
        self.data = regroup(self.data,self.rho)+regroup(seeds,self.rho)
        self.data[:,:,2] = self.data[:,:,1]*np.divide(y[:,2],y[:,1],out=np.zeros(len(n)),
                                                       where=y[:,1]>0)[:,None]

    def track(self, g, dt, velocity, electric, time):
        count = self.s['tracers']
        weight = self.data[:,:,0].ravel()
        if not count or (self.pos is None and not weight.any()):
            return
        if self.pos is None:
            ids = self.rng.choice(weight.size,count,p=weight/weight.sum())
            i = ids//self.data.shape[1]
            cells = g.cells[i]
            self.pos = (cells[:,:3]+self.rng.random((count,3))*cells[:,3:4])*g.spacing/g.factor
            self.vel = velocity[i].copy()
            m,n,q = self.data.reshape(-1,3)[ids].T
            self.mass = m/n
            self.q = q/n
            self.r = np.cbrt(3*self.mass/(4*np.pi*self.rho))
            self.live = np.ones(count,bool)
        where = np.flatnonzero(self.live)
        if not where.size:
            return
        xyz = np.floor(self.pos[where]*g.factor/g.spacing).astype(int)
        i = g.ids[tuple(np.clip(xyz[:,::-1],0,np.asarray(g.ids.shape)-1).T)]
        drag = 6*np.pi*self.o['viscosity']*self.r[where]/self.o['slip']
        a = drag/self.mass[where]
        q = self.q[where]/self.mass[where]
        # Exact linear drag and rotation for frozen local fluid and fields.
        b = q*self.o['Bz']
        force = velocity[i]*a[:,None]+q[:,None]*electric[i]
        for axes,rate in [((0,1),a+1j*b),((2,),a)]:
            j = axes[0]
            v = self.vel[where,j]
            f = force[:,j]
            if j == 0:
                v = v+1j*self.vel[where,1]
                f = f+1j*force[:,1]
            target = f/rate
            dx = target*dt-(v-target)*np.expm1(-dt*rate)/rate
            end = target+(v-target)*np.exp(-dt*rate)
            self.pos[where,j] += dx.real
            self.vel[where,j] = end.real
            if j == 0:
                self.pos[where,1] += dx.imag
                self.vel[where,1] = end.imag
        self.live &= ((self.pos>=0)&(self.pos<g.spacing*g.shape[::-1])).all(axis=1)
        if self.live.any():
            v = self.vel[self.live]
            self.hits += contacts(self.pos[self.live],v,self.r[self.live],self.mass[self.live])
            self.vel[self.live] = v
        if not hasattr(self,'samples'):
            self.samples,self.every = 0,1
        if self.samples%self.every == 0:
            if len(self.paths)==128:
                self.paths = self.paths[::2]
                self.every *= 2
            self.paths.append([time*1e9,(self.pos*1e6).tolist(),self.live.tolist()])
        self.samples += 1

    def result(self):
        return dict(leaves=self.data.tolist(),surface=self.deposit.tolist(),
                    sizes=self.data.sum(axis=0).tolist(),edges_nm=np.geomspace(.5,100,self.s['bins']-1).tolist(),
                    hits=self.hits,paths=self.paths,peak_field=self.peak_field)
