"""Periodic 3D Maxwell–Drude split solver. E, cB and J/(eps0*omega_p) in V/m."""
import numpy as np
from scipy.constants import c,e,m_e,epsilon_0
from scipy.fft import fftn,ifftn,fftfreq


def material(omega,nu,h):
    """Exact exponential of [[0,-omega],[omega,-nu]], including critical damping."""
    a = .5*nu
    w = np.sqrt(np.abs((omega-a)*(omega+a)))
    dec = np.exp(-a*h)
    co = dec*np.cos(w*h)
    si = dec*h*np.sinc(w*h/np.pi)
    slow = omega<a
    if slow.any():
        r = w[slow]
        v = np.exp(-h*omega[slow]**2/(a+r))
        co[slow] = v*(1+np.exp(-2*r*h))*.5
        si[slow] = v*(-np.expm1(-2*r*h))/(2*r)
    return np.column_stack((co+a*si,omega*si,co-a*si))


def driven(omega,nu,h):
    """Exact constant-current forcing, and time integral of the electric field."""
    x,y = omega*h,nu*h
    root = np.sqrt((.5*y)**2-x*x+0j)
    lo = -.5*y-root
    hi = np.divide(x*x,lo,out=np.zeros_like(lo),where=lo!=0)
    def integrals(z):
        small = abs(z)<1.e-3
        a = np.where(small,1.,z)
        u = np.expm1(a)/a
        v = (u-1)/a
        a = z[small]
        v[small] = .5+a*(1/6+a*(1/24+a*(1/120+a/720)))
        u[small] = 1+a*v[small]
        return u,v
    f1,l1 = integrals(hi)
    f2,l2 = integrals(lo)
    same = abs(root)<1e-6
    df = np.divide(f1-f2,2*root,out=f1-l1,where=~same)
    dl = np.divide(l1-l2,2*root,out=np.zeros_like(l1),where=~same)
    if same.any():
        z = hi[same]
        dl[same] = np.divide(f1[same]-2*l1[same],z,out=np.full_like(z,1/6),where=abs(z)>1e-7)
    return np.column_stack((f1-hi*df,x*df,l1-hi*dl)).real


def modes(shape,spacing):
    axes = []
    for n,d in zip(shape,spacing[::-1]):
        k = 2*np.pi*fftfreq(n,d)
        if n%2==0:
            k[n//2] = 0.  # odd derivative of the real Nyquist mode
        axes.append(k)
    wave = np.stack(np.meshgrid(*axes,indexing='ij')[::-1],axis=-1).reshape(-1,3)
    norm = np.linalg.norm(wave,axis=1)
    return wave/np.where(norm>0,norm,1)[:,None],norm*c


def vacuum(state,shape,unit,co,si):
    spectral = fftn(state[:,:6].reshape(*shape,2,3),axes=(0,1,2)).reshape(-1,2,3)
    cross = np.cross(unit[:,None,:],spectral)
    longitudinal = np.sum(unit[:,None,:]*spectral,axis=2,keepdims=True)*unit[:,None,:]
    out = longitudinal+co[:,None,None]*(spectral-longitudinal)
    out[:,0] += 1j*si[:,None]*cross[:,1]
    out[:,1] -= 1j*si[:,None]*cross[:,0]
    state[:,:6] = ifftn(out.reshape(*shape,6),axes=(0,1,2)).real.reshape(-1,6)


def evolve(state,shape,unit,co,si,coeff,kick,steps,progress=None):
    E,Q = state[:,:3],state[:,6:9]
    a,b,d,f,g,l = (v[:,None] for v in coeff.T)
    def plasma():
        old = np.sum(E*E+Q*Q,axis=1)
        work = 2*np.sum(kick*(f*E-g*Q+l*kick),axis=1)
        state[:,10] += work
        E[:],Q[:] = a*E-b*Q+f*kick,b*E+d*Q+g*kick
        state[:,9] += np.maximum(0.,old+work-np.sum(E*E+Q*Q,axis=1))
    for j in range(steps):
        if progress and j and j%8==0:
            progress()
        plasma()
        vacuum(state,shape,unit,co,si)
        plasma()
    return state


class Maxwell:
    def __init__(self,shape,spacing,probe):
        self.shape = tuple(shape)
        self.spacing = np.asarray(spacing)
        self.unit,self.freq = modes(self.shape,self.spacing)
        self.volume = np.prod(spacing)
        self.state = np.zeros((len(self.freq),11))
        wave = probe*np.cos(2*np.pi*np.arange(shape[0])/shape[0])
        self.state[:,0] = np.repeat(wave,shape[1]*shape[2])
        self.state[:,4] = self.state[:,0]
        self.time = 0.
        self.restart()

    def energy(self):
        return .5*epsilon_0*self.volume*np.sum(self.state[:,:9]**2)

    def restart(self):
        self.start = self.energy()
        self.heat = self.work = self.removed = self.phase = 0.
        self.history = []
        self.j = np.zeros_like(self.state[:,:3])

    def step(self,ne,current,nu,dt,count,gpu=None,progress=None):
        h = dt/count
        omega = np.sqrt(ne)*np.sqrt(e*e/(m_e*epsilon_0))
        self.phase = max(self.phase,h*max(self.freq.max(),omega.max()))
        absent = ne==0
        self.removed += .5*epsilon_0*self.volume*np.sum(self.state[absent,6:9]**2)
        self.state[absent,6:9] = 0.
        self.state[:,9:] = 0.
        coeff = np.column_stack((material(omega,nu,.5*h),driven(omega,nu,.5*h)))
        co,si = np.cos(self.freq*h),np.sin(self.freq*h)
        kick = -.5*h/epsilon_0*current
        if gpu:
            self.state = gpu.maxwell(self.state,self.shape,self.unit,co,si,coeff,kick,count,progress)
        else:
            evolve(self.state,self.shape,self.unit,co,si,coeff,kick,count,progress)
        self.time += dt
        self.work += .5*epsilon_0*self.volume*self.state[:,10].sum()
        heat = .5*epsilon_0*self.volume*self.state[:,9]
        self.heat += heat.sum()
        self.j = self.state[:,6:9]*(epsilon_0*omega[:,None])
        return heat

    def advance(self,gas,cloud,velocity,dt):
        from nanoflow import divide
        g = gas.grid
        s = cloud.pop.s
        def total(v):
            return np.bincount(g.parent,v,minlength=g.parents)
        electrons = gas.ne*g.volume
        number = total(electrons)
        slip = divide(cloud.dust,cloud.mom[:,0,None])-velocity
        current = np.column_stack([total(x*cloud.mom[:,2]) for x in slip.T])/self.volume
        heat = self.step(number/self.volume,current,gas.cfg['collision_Hz'],dt,s.get('em_steps',1),
                         gas.gpu,cloud.progress)
        received = heat[g.parent]*divide(electrons,number[g.parent])
        gas.ee += received/gas.area
        gas.state()
        return self.state[g.parent,:3].copy(),self.state[g.parent,3:6]/c

    def sample(self,time):
        peak = lambda v: float(np.linalg.norm(v,axis=1).max())
        self.history.append([time*1e9,peak(self.state[:,:3]),peak(self.state[:,3:6])/c,
                             peak(self.j),self.energy()*1e12,self.heat*1e12,self.work*1e12])

    def result(self):
        E = self.state[:,:3]
        B = self.state[:,3:6]/c
        flux = np.cross(E,B)*(epsilon_0*c*c)
        def divergence(v):
            spec = fftn(v.reshape(*self.shape,3),axes=(0,1,2)).reshape(-1,3)
            d = (spec*self.unit).sum(axis=1)*(1j*self.freq/c)
            return ifftn(d.reshape(self.shape)).real.ravel()
        rho = epsilon_0*divergence(E)
        end = self.energy()
        residual = self.start+self.work-end-self.heat-self.removed
        error = abs(residual)/max(self.start+abs(self.work),end+self.heat+self.removed,1e-200)
        if not np.isfinite(error) or error>1e-7:
            raise ArithmeticError('Нарушен баланс энергии поля Максвелла.')
        return dict(history=self.history,shape=list(self.shape),phase_step=self.phase,
                    initial_J=self.start,final_J=end,work_J=self.work,heat_J=self.heat,
                    removed_J=self.removed,error=error,divB_T_m=float(np.abs(divergence(B)).max()),
                    fields=np.column_stack((E,B,self.j,flux,rho)).tolist())
