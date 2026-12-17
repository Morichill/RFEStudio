"""Three-dimensional, two-temperature Euler plume. Inventories per m² of cell."""
import numpy as np
from scipy.constants import epsilon_0, e, m_e, c

from kinetics import KineticPlume, Z
from plume import drude, ratio


def fluxes(u, velocity, pressure, sound, spacing, dt):
    """Unsplit local Lax-Friedrichs flux. Open faces except at the target z=0.

    u[..., :4] carries mass by charge, then momentum, total energy excluding
    binding, and two advected heat tracers for partition of pressure work.
    """
    delta = np.zeros_like(u)
    escaped = np.zeros(u.shape[-1])
    for i, dx in enumerate(spacing):
        axis = 2-i
        v = velocity[..., i]
        speed = np.abs(v)+sound
        f = v[..., None]*u
        f[..., 4+i] += pressure
        f[..., 7] += pressure*v
        lo, hi = [slice(None)]*3, [slice(None)]*3
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(lo), tuple(hi)
        link = (.5*dt/dx)*((f[a]+f[b])-np.maximum(speed[a], speed[b])[..., None]*(u[b]-u[a]))
        delta[a] -= link
        delta[b] += link
        for end, sign in ((0, -1), (-1, 1)):
            face = [slice(None)]*3
            face[axis] = end
            j = tuple(face)
            if i == 2 and end == 0:
                # Reflect the normal momentum, zero mass and energy flux.
                delta[j][..., 6] += dt/dx*(f[j][..., 6]-speed[j]*u[j][..., 6])
            else:
                out = (.5*dt/dx)*(sign*f[j]+speed[j][..., None]*u[j])
                delta[j] -= out
                escaped += out.sum(axis=(0, 1))
    return u+delta, escaped


class VolumePlume(KineticPlume):
    def __init__(self, cfg, side, nz, wavelength, d, gpu=None):
        self.nr, self.nz = side**2, nz
        self.shape = (nz, side, side)
        self.dz = cfg['length_nm']*1e-9
        self.spacing = (d, d, self.dz)
        self.gpu = gpu
        n = self.nr*nz
        super().__init__(cfg, n, wavelength, np.full(n, d*d))
        self.momentum = np.zeros((n, 3))
        self.radiation = np.zeros(n)
        self.lost = self.supplied = 0.
        self.substeps = 0

    def optics(self, incident, dt):
        """Peak-density Fresnel estimate once, then attenuate from top to bottom."""
        neutral = self.mass*(1-self.x)*self.cfg['opacity']
        collision = self.cfg['collision_Hz']
        nr, nz = self.nr, self.nz
        if self.gpu:
            w = self.omega
            factor = e**2/(epsilon_0*m_e)/(w*w+collision**2)
            data = self.gpu.run('shield', nr, [nr, nz, factor, collision/w, 2*w*self.dz/c],
                                [incident, self.ne, neutral], 2*nr*(nz+1))
            reflected, out = data[:2*nr].reshape(2, nr)
            absorbed, electrons = data[2*nr:].reshape(2, -1)
        else:
            r, alpha = drude(self.ne, self.omega, collision)
            reflected = incident*r.reshape(nz, nr).max(axis=0)
            tau = (alpha*self.dz+neutral).reshape(nz, nr)
            out = incident-reflected
            loss = np.empty_like(tau)
            for i in reversed(range(nz)):
                loss[i] = out*(-np.expm1(-tau[i]))
                out = out-loss[i]
            absorbed = loss.ravel()
            electrons = absorbed*ratio(alpha*self.dz, tau.ravel())
        self.reflected[:nr] += reflected*dt
        self.pending = absorbed*dt
        self.light_e = electrons*dt
        self.absorbed += self.pending
        return out, None

    def react(self, dt):
        if not self.gpu:
            return super().react(dt)
        cfg = self.cfg
        result = self.gpu.run('react', len(self.mass),
                              [dt, self.dz, cfg['exchange_ps']*1e-12, cfg['impact'],
                               cfg['recombine'], e, *self.threshold],
                              [np.column_stack((self.pop, self.ee, self.eh))], 8*len(self.mass))
        y = result.reshape(-1, 8)
        self.pop, self.ee, self.eh = y[:, :4].copy(), y[:, 4].copy(), y[:, 5].copy()
        self.limited += int(y[:, 6].sum())
        self.stiff |= bool(y[:, 7].any())
        self.state()

    def transport(self, dt):
        u = np.column_stack((self.pop*self.atom, self.momentum,
                            self.ee+self.eh+.5*self.mass*self.speed**2, self.ee, self.eh))
        left = dt
        for _ in range(64):
            mass = u[:, :4].sum(axis=1)
            v = np.divide(u[:, 4:7], mass[:, None], out=np.zeros_like(self.momentum), where=mass[:, None] > 0)
            pressure = (2/3)*np.maximum(0., u[:, 7]-.5*np.sum(u[:, 4:7]*v, axis=1))
            sound = np.sqrt((5/3)*ratio(pressure, mass))
            inv = np.sum(np.max(np.abs(v)+sound[:, None], axis=0)/self.spacing)
            step = min(left, .42/max(inv, 1.))
            self.substeps += 1
            u, lost = fluxes(u.reshape(*self.shape, 10), v.reshape(*self.shape, 3),
                             pressure.reshape(self.shape), sound.reshape(self.shape), self.spacing, step)
            u = u.reshape(-1, 10)
            self.lost += lost[:4].sum()
            self.escaped[0] += lost[7]+lost[:4]@self.potential/self.atom
            left -= step
            if left <= 1e-12*dt:
                break
        else:
            raise ValueError('Превышен предел 64 подшагов факела. Увеличьте высоту ячейки или уменьшите шаг времени.')
        self.pop = u[:, :4]/self.atom
        self.mass = u[:, :4].sum(axis=1)
        self.momentum = u[:, 4:7].copy()
        self.speed = ratio(np.linalg.norm(self.momentum, axis=1), self.mass)
        thermal = u[:, 7]-.5*self.mass*self.speed**2
        if (not np.isfinite(u).all() or np.any(self.pop < 0) or np.any(thermal < -1e-10*np.abs(u[:, 7]))):
            raise ArithmeticError('Неустойчивый шаг переноса плазмы. Проверьте параметры факела.')
        # Advect two positive heat tracers. Apportion the new internal energy
        # (including pressure work) in their ratio for equal adiabatic indices.
        self.ee = np.maximum(0., thermal)*ratio(u[:, 8], u[:, 8]+u[:, 9])
        self.eh = np.maximum(0., thermal)-self.ee

    def step(self, vapor, carried, dt):
        if not (vapor.any() or self.mass.any()):
            return
        face = slice(0, self.nr)
        self.supplied += vapor.sum()
        old = self.mass[face].copy()
        self.mass[face] += vapor
        mix = ratio(old, self.mass[face])
        self.eh[face] += .5*old*self.speed[face]**2*(1-mix)
        self.speed[face] *= mix
        injection = self.cfg['heat_fraction']*carried
        self.injected[face] += injection
        amount = vapor/self.atom
        seed = np.minimum(amount*self.cfg['seed_pct']*.01, .9*injection/self.chi)
        self.pop[face, 0] += amount-seed
        self.pop[face, 1] += seed
        free = injection-seed*self.chi
        hot = free*ratio(seed, amount+seed)
        self.ee[face] += hot
        self.eh[face] += free-hot
        self.ee += self.light_e
        self.eh += self.pending-self.light_e
        self.light_e.fill(0.)
        self.pending.fill(0.)
        self.react(.5*dt)
        self.transport(dt)
        self.react(.5*dt)
        keep = np.exp(-dt/(self.cfg['lifetime_ns']*1e-9))
        self.lost += self.mass.sum()*(1-keep)
        self.escaped += (self.u+.5*self.mass*self.speed**2)*(1-keep)
        for field in (self.pop, self.momentum, self.mass, self.ee, self.eh):
            field *= keep
        self.state()
        self.max_z = np.maximum(self.max_z, self.mean)
        self.peaks = np.maximum(self.peaks, self.values())

    def sample(self, time):
        super().sample(time)
        profile = self.mass.reshape(self.nz, self.nr).sum(axis=1)
        z = np.searchsorted(profile.cumsum(), .99*profile.sum())+1 if profile.any() else 0
        self.log[-1][-1] = float(z*self.dz*1e6)

    def results(self, area):
        r = super().results(self.area)
        mass_error = abs(self.supplied-self.lost-self.mass.sum())/max(self.supplied, 1e-300)
        if not np.isfinite(mass_error) or mass_error > 1e-7:
            raise ArithmeticError('Нарушен баланс массы объёмной плазмы.')
        velocity = np.divide(self.momentum, self.mass[:, None], out=np.zeros_like(self.momentum),
                             where=self.mass[:, None] > 0)
        fields = np.column_stack((self.mass/self.dz, self.ne, self.temp, self.heavy, self.mean,
                                  self.pressure*1e-6, velocity))
        r['volume'] = dict(shape=list(self.shape), spacing_um=(np.array(self.spacing)*1e6).tolist(),
                           fields=fields.tolist(), mass_error=float(mass_error), steps=self.substeps,
                           remaining_pg=float(self.mass@self.area*1e15),
                           escaped_pg=float(self.lost*area[0]*1e15))
        return r
