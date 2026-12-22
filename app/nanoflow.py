"""Finite-volume aerosol moments on the gas octree. SI throughout."""
import numpy as np
from scipy.constants import k, e, epsilon_0, m_e
from laser import _num

BOUNDS = dict(viscosity=(1e-8, 1), slip=(1, 1e4), collision=(0, 1),
              Ex=(-1e9, 1e9), Ey=(-1e9, 1e9), Ez=(-1e9, 1e9), Bz=(-100, 100))


def validate(cfg):
    if 'nano' not in cfg:
        return
    if ('aerosol' not in cfg or not isinstance(cfg['nano'], dict)
            or 'angular' not in cfg.get('volume', {}).get('spatial', {})):
        raise ValueError('Для переноса частиц нужны конденсация и локальная сетка AMR.')
    for key, bounds in BOUNDS.items():
        _num(cfg['nano'].get(key), key, *bounds)
    if type(cfg['nano'].get('charge')) is not bool:
        raise ValueError('Выберите режим зарядки частиц.')


def divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def rates(data, params):
    """Per leaf growth, Smoluchowski mergers, floating charge, velocity and diffusion."""
    dt, atom, rho, tb, latent, sigma, alpha, mu, stick, charge, ex, ey, ez, bz = params
    volume, neutral, temp, ne, te, mass, count, total_q, ux, uy, uz = data[:,:11].T
    if data.shape[1] == 14:
        ex, ey, ez = data[:,11:].T
    kt = k*temp
    v = atom/rho
    sat = 101325*np.exp(np.clip(latent*atom/k*(1/tb-1/temp), -600, 100))
    p = neutral*kt/(volume*atom)
    log_s = np.log(np.maximum(p/sat, 1.))
    rc = 2*sigma*v/(kt*np.maximum(1e-15, log_s))
    j = alpha*v*(p/kt)**2*np.sqrt(2*sigma/(np.pi*atom))*np.exp(-4*np.pi*sigma*rc**2/(3*kt))
    births = np.where(log_s > 0, j*volume*dt, 0.)
    r3 = divide(mass, count)*3/(4*np.pi*rho)
    dr = dt*alpha*np.maximum(0., p-sat)*np.sqrt(atom/(2*np.pi*kt))/rho
    r = np.cbrt(r3)
    demand = 4*np.pi*rho/3*(births*np.maximum(rc**3, 3*v/(4*np.pi))+
                            count*dr*(3*r*r+3*r*dr+dr*dr))
    gain = np.minimum(demand, np.maximum(0., (p-sat)*volume*atom/kt))
    gain = np.where(gain > 1e-80, np.minimum(.99*neutral, gain), 0.)
    number = count+births*divide(gain, demand)
    # Equal spheres, K = 8 kT/(3 mu). Two particles lost, one returned.
    final = number/(1+stick*4*kt*dt*number/(3*mu*volume))
    radius = np.cbrt(3*divide(mass+gain, final)/(4*np.pi*rho))
    q = divide(total_q, final)
    if charge:
        # OML, quasi-neutral singly charged bath. Solve for -e phi / kTe.
        a, b = np.zeros_like(te), np.full_like(te, 20.)
        ratio = np.sqrt(te*atom/(temp*m_e))
        for _ in range(24):
            x = (a+b)*.5
            neg = ratio*np.exp(-x) > 1+x*te/temp
            a, b = np.where(neg, x, a), np.where(neg, b, x)
        cap = 4*np.pi*epsilon_0*radius
        equilibrium = -cap*k*te/e*(a+b)*.5
        current = e*ne*np.pi*radius**2*np.sqrt(8*k*te/(np.pi*m_e))
        q += (equilibrium-q)*(-np.expm1(-dt*divide(current, cap*k*te/e)))
    else:
        q.fill(0.)
    mobility = divide(np.ones_like(radius), 6*np.pi*mu*radius)
    h = mobility*q*bz
    vx, vy = ux+mobility*q*ex, uy+mobility*q*ey
    scale = 1/(1+h*h)
    return np.column_stack((gain, final, q*final, (vx+h*vy)*scale, (vy-h*vx)*scale,
                            uz+mobility*q*ez, kt*mobility*scale, kt*mobility, number-final))


def face_rates(data, edges, deposit):
    """Directed volumetric rates through subfaces, including the bottom collector."""
    a, b, axis, sign, area = edges.T
    i, j, axis = a.astype(int), np.maximum(b, 0).astype(int), axis.astype(int)
    vel = .5*(data[i, axis]+data[j, axis])
    diffusion = (data[i, 3+(axis==2)]+data[j, 3+(axis==2)])/(data[i, 5+axis]+data[j, 5+axis])
    boundary = np.maximum(0., sign*data[i, axis])
    boundary = np.where((axis == 2) & (sign < 0), boundary+deposit, boundary)
    return area[:, None]*np.column_stack((np.where(b<0, boundary, np.maximum(0., vel)+diffusion),
                                         np.where(b<0, 0., np.maximum(0., -vel)+diffusion)))


def exchange(momentum, dm, mass, count, charge, velocity, field, gas_mass, dt, rho, mu, bz):
    """Absolute SI per leaf. Electric kick, centred magnetic rotation, exact drag."""
    r = np.cbrt(3*divide(mass,count)/(4*np.pi*rho))
    p = momentum+dm[:,None]*velocity+.5*dt*charge[:,None]*field
    t = .5*dt*bz*divide(charge,mass)
    a,b = (1-t*t)/(1+t*t), 2*t/(1+t*t)
    p[:,0],p[:,1] = a*p[:,0]+b*p[:,1], a*p[:,1]-b*p[:,0]
    p += .5*dt*charge[:,None]*field
    slip = divide(p,mass[:,None])-velocity
    reduced = divide(mass,mass+gas_mass)*gas_mass
    strength = -np.expm1(-divide(dt*6*np.pi*mu*r*count,reduced))
    impulse = (reduced*strength)[:,None]*slip
    heat = .5*reduced*strength*(2-strength)*np.sum(slip**2,axis=1)
    return np.column_stack((p-impulse,impulse,heat))


class Cloud:
    def __init__(self, gas, cfg, rho, tb, latent, ambient):
        self.opt = cfg['nano']
        self.aero = cfg['aerosol']
        self.rho, self.tb, self.latent, self.ambient = rho, tb, latent, ambient
        self.mom = np.zeros((gas.grid.n, 3))  # kg, number, C per leaf
        self.incoming = self.drag_heat = self.drag_impulse = 0.
        self.dust = np.zeros_like(self.mom) if cfg.get('series',{}).get('feedback') else None
        self.surface = np.zeros((gas.nr, 3))
        self.total = self.out = self.energy = self.collisions = self.elapsed = 0.
        self.limited = 0
        self.history = []
        self.pop = self.maxwell = None
        self.gpu = gas.gpu
        if 'series' in cfg:
            from populations import Sections
            self.pop = Sections(cfg,gas,rho)
            if self.pop.s.get('leaf_wave'):
                from leaf_wave import LeafWave
                self.maxwell = LeafWave(gas.grid,self.pop.s)
            elif self.pop.s.get('maxwell'):
                from maxwell import Maxwell
                self.maxwell = Maxwell(gas.shape,gas.spacing,self.pop.s.get('probe_Vm',0.))

    def remap(self, matrix, old_volume, grid, topology=None):
        from grid_ops import gather
        values = self.mom if self.dust is None else np.column_stack((self.mom,self.dust))
        moved = gather(matrix,values/old_volume[:,None],self.gpu)*(grid.area*grid.weight[:,None])
        self.mom = moved[:,:3]
        if self.dust is not None:
            self.dust = moved[:,3:]
        if self.pop is not None:
            self.pop.remap(matrix,old_volume,grid,self.gpu)
            if self.pop.s.get('leaf_wave'):
                self.maxwell.remap(matrix,topology)

    def step(self, gas, dt):
        g, a, o = gas.grid, self.aero, self.opt
        self.elapsed += dt
        velocity = divide(gas.momentum, gas.mass[:, None])
        if self.maxwell is not None:
            field,magnetic = self.maxwell.advance(gas,self,velocity,dt)
            self.pop.peak_B = max(self.pop.peak_B,float(np.linalg.norm(magnetic,axis=1).max()))
        data = np.column_stack((g.volume, gas.pop[:, 0]*gas.atom*gas.area,
                                np.where(gas.mass > 0, np.maximum(gas.heavy, 1.), self.ambient),
                                gas.ne, np.maximum(gas.temp, 1.), self.mom, velocity))
        params = [dt, gas.atom, self.rho, self.tb, self.latent, a['sigma'], a['sticking'],
                  o['viscosity']/o['slip'], o['collision'], int(o['charge']),
                  o['Ex'], o['Ey'], o['Ez'], o['Bz']]
        if self.pop is not None:
            from populations import fields
            if self.maxwell is None:
                field,magnetic = fields(gas,self,velocity)
            self.pop.peak_field = max(self.pop.peak_field,float(np.linalg.norm(field,axis=1).max()))
            field += [o['Ex'],o['Ey'],o['Ez']]
            data = np.column_stack((data,field))
        separate = self.pop is not None and self.pop.momentum is not None
        if gas.gpu:
            if self.dust is None or separate:
                y, flux = gas.gpu.nano(g, data, params, a['deposit'])
            else:
                y, flux, response = gas.gpu.nano(g, data, params, a['deposit'], self.dust, gas.mass*gas.area)
        else:
            y = rates(data, params)
        dm = np.minimum(y[:, 0], data[:, 1])
        if self.pop is not None:
            self.pop.growth(gas,dm,y,self.mom,data,params)
            self.pop.track(g,dt,velocity,field,self.elapsed)
        self.total += dm.sum()
        self.collisions += y[:, -1].sum()
        self.mom[:, 0] += dm
        self.mom[:, 1:] = y[:, 1:3]
        if dm.any():
            removed = dm/gas.area
            frac = np.minimum(1., divide(removed, gas.mass))
            carried = frac*gas.eh+.5*removed*gas.speed**2
            self.energy += gas.area@carried-self.latent*dm.sum()
            gas.pop[:, 0] = np.maximum(0., gas.pop[:, 0]-removed/gas.atom)
            gas.mass = gas.pop.sum(axis=1)*gas.atom
            gas.momentum[:] = velocity*gas.mass[:, None]
            gas.speed[gas.mass == 0] = 0.
            gas.eh = gas.eh*(1-frac)+self.latent*removed
            if gas.cr is not None:
                gas.eh += gas.cr.reconcile(gas.pop)
            gas.state()
        if not self.mom[:, 0].any():
            return
        if self.dust is not None:
            if separate:
                import sectionflow
                impulse,heat,diffusion,drag = sectionflow.exchange(
                    self,gas,velocity,field,magnetic,dt,params[7],data[:,2])
            else:
                if not gas.gpu:
                    response = exchange(self.dust,dm,*self.mom.T,velocity,field,gas.mass*gas.area,
                                        dt,self.rho,params[7],o['Bz'])
                    y[:,3:6] = divide(response[:,:3],self.mom[:,0,None])
                self.dust = response[:,:3]
                impulse,heat = response[:,3:6],response[:,6]
                drag = np.linalg.norm(impulse,axis=1).sum()
            gas.momentum += impulse/gas.area[:,None]
            gas.speed = divide(np.linalg.norm(gas.momentum,axis=1),gas.mass)
            gas.eh += heat/gas.area
            gas.state()
            self.drag_heat += heat.sum()
            self.drag_impulse += drag
            # Remove work and heat returned to the gas from its net transfer to dust.
            self.energy -= heat.sum()+np.sum(impulse*.5*(velocity+divide(gas.momentum,gas.mass[:,None])))
        if separate:
            return sectionflow.transport(self,g,dt,diffusion)
        if not gas.gpu:
            faces = np.column_stack((y[:, 3:8], *g.width))
            flux = face_rates(faces, g.links, a['deposit'])
        self.transport(g, dt, flux)

    def transport(self, g, dt, flux):
        inside = ~g.open
        src = np.r_[g.a, g.b[inside]]
        dst = np.r_[g.b, g.a[inside]]
        f = dt*np.r_[flux[:, 0], flux[inside, 1]]/g.volume[src]
        total = np.bincount(src, f, minlength=g.n)
        self.limited += int(np.any((total > .5) & (self.mom[:, 0] > 0)))
        # Integrate frozen outflow rates exactly, incoming material moves next step.
        from scipy.sparse import csr_matrix
        from grid_ops import gather
        dst[dst<0] = g.n+g.nr
        dst[np.flatnonzero(g.wall)] = g.n+g.parent[g.a[g.wall]]
        rows = np.arange(g.n)
        matrix = csr_matrix((np.r_[np.exp(-total),f*divide(-np.expm1(-total),total)[src]],
                             (np.r_[rows,dst],np.r_[rows,src])),shape=(g.n+g.nr+1,g.n))
        values = self.mom
        if self.pop is not None:
            values = np.column_stack((values,self.pop.data.reshape(g.n,-1)))
        if self.dust is not None:
            values = np.column_stack((values,self.dust))
        shifted = gather(matrix,values,self.gpu)
        if self.dust is not None:
            self.dust = shifted[:g.n,-3:].copy()
            shifted = shifted[:,:-3]
        self.mom = shifted[:g.n,:3].copy()
        self.out += shifted[-1,0]
        self.surface += shifted[g.n:-1,:3]
        if self.pop is not None:
            self.pop.data = shifted[:g.n,3:].reshape(g.n,-1,3).copy()
            self.pop.deposit += shifted[g.n:-1,3:].reshape(g.nr,-1,3)

    def sample(self):
        self.history.append([self.elapsed*1e9, self.total*1e15, self.mom[:, 0].sum()*1e15,
                             self.surface[:, 0].sum()*1e15, self.out*1e15, self.collisions,
                             self.mom[:, 2].sum()/e])

    def result(self, g):
        mass, count, charge = self.surface.T
        err = abs(self.total+self.incoming-self.out-self.mom[:, 0].sum()-mass.sum())/max(self.total+self.incoming, 1e-300)
        if not np.isfinite(err) or err > 1e-8:
            raise ArithmeticError('Нарушен баланс конденсата на сетке AMR.')
        radius = np.cbrt(3*divide(mass, count)/(4*np.pi*self.rho))
        thickness = mass/(g.area*self.rho*self.aero['fill'])
        y, x = np.indices(g.shape[1:]).reshape(2, -1)
        rows = np.column_stack((x, y, mass*1e15, count, charge/e, 2e9*radius, thickness*1e9))
        extra = {}
        if self.pop is not None:
            extra['population'] = self.pop.result()
            if self.dust is not None:
                extra['momentum_kgms'] = self.dust.tolist()
            extra.update(incoming_pg=self.incoming*1e15,drag_heat_J=self.drag_heat,
                         drag_impulse_Ns=self.drag_impulse)
            if not np.allclose(self.pop.deposit.sum(axis=1)[:,:2],self.surface[:,:2],atol=1e-40,rtol=1e-7):
                raise ArithmeticError('Нарушен баланс размерных фракций.')
        return dict(**extra,history=self.history, surface=rows.tolist(), step_um=g.spacing[0]*1e6,
                    condensed_pg=self.total*1e15, deposited_pg=mass.sum()*1e15,
                    latent_J=self.total*self.latent, transfer_J=self.energy,
                    escaped_pg=self.out*1e15, mass_error=err, limited=self.limited,
                    collisions=self.collisions, leaves=self.mom.tolist())
