"""Three-dimensional, two-temperature Euler plume. Inventories per m² of cell."""
import numpy as np
from scipy.constants import epsilon_0, e, m_e, c, k
import dense
import quantum

from kinetics import KineticPlume, Z
from plume import drude, ratio


def fluxes(u, velocity, pressure, sound, spacing, dt, grid=None):
    """Unsplit local Lax-Friedrichs flux. Open faces except at the target z=0.

    u[..., :4] carries mass by charge, then momentum, total energy excluding
    binding, and two advected heat tracers for partition of pressure work.
    """
    if grid:
        height = grid.length.reshape(grid.shape)
        u = u/height[..., None]
        pressure = pressure/height
        weights = height*grid.weight.reshape(grid.shape)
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
        if grid:
            dx = 1.
        link = (.5*dt/dx)*((f[a]+f[b])-np.maximum(speed[a], speed[b])[..., None]*(u[b]-u[a]))
        if grid:
            width = grid.width[i].reshape(tuple(-1 if j == axis else 1 for j in range(3)))
            delta[a] -= link/width[a][..., None]
            delta[b] += link/width[b][..., None]
        else:
            delta[a] -= link
            delta[b] += link
        for end, sign in ((0, -1), (-1, 1)):
            if grid:
                dx = grid.width[i][end]
            face = [slice(None)]*3
            face[axis] = end
            j = tuple(face)
            if i == 2 and end == 0:
                # Reflect the normal momentum, zero mass and energy flux.
                delta[j][..., 6] += dt/dx*(f[j][..., 6]-speed[j]*u[j][..., 6])
            else:
                out = (.5*dt/dx)*(sign*f[j]+speed[j][..., None]*u[j])
                delta[j] -= out
                if grid:
                    out *= weights[j][..., None]
                escaped += out.sum(axis=(0, 1))
    if grid:
        return (u+delta)*height[..., None], escaped
    return u+delta, escaped


class VolumePlume(KineticPlume):
    def __init__(self, cfg, side, nz, wavelength, d, gpu=None):
        self.nr, self.nz = side**2, nz
        self.shape = (nz, side, side)
        self.dz = cfg['length_nm']*1e-9
        self.spacing = (d, d, self.dz)
        self.gpu = gpu
        self.grid = None
        self.local = False
        self.cloud = None
        self.cr = None
        n = self.nr*nz
        super().__init__(cfg, n, wavelength, np.full(n, d*d))
        self.momentum = np.zeros((n, 3))
        self.radiation = np.zeros(n)
        self.lost = self.supplied = 0.
        self.substeps = 0

    def optics(self, incident, dt):
        """Peak-density Fresnel estimate once, then attenuate from top to bottom."""
        if self.local:
            return self.grid.optics(self, incident, dt)
        if self.grid:
            original = incident
            incident = self.grid.surface(incident)
        neutral = self.mass*(1-self.x)*self.cfg['opacity']
        collision = self.cfg['collision_Hz']
        nr, nz = self.nr, self.nz
        if self.gpu:
            w = self.omega
            factor = e**2/(epsilon_0*m_e)/(w*w+collision**2)
            data = self.gpu.run('shield', nr, [nr, nz, factor, collision/w, 2*w/c],
                                [incident, self.ne, neutral, self.length], 2*nr*(nz+1))
            reflected, out = data[:2*nr].reshape(2, nr)
            absorbed, electrons = data[2*nr:].reshape(2, -1)
        else:
            r, alpha = drude(self.ne, self.omega, collision)
            reflected = incident*r.reshape(nz, nr).max(axis=0)
            tau = (alpha*self.length+neutral).reshape(nz, nr)
            out = incident-reflected
            loss = np.empty_like(tau)
            for i in reversed(range(nz)):
                loss[i] = out*(-np.expm1(-tau[i]))
                out = out-loss[i]
            absorbed = loss.ravel()
            electrons = absorbed*ratio(alpha*self.length, tau.ravel())
        self.reflected[:nr] += reflected*dt
        self.pending = absorbed*dt
        self.light_e = electrons*dt
        self.absorbed += self.pending
        if self.grid:
            out = original*self.grid.surface(ratio(out, incident), reverse=True)
        return out, None

    @property
    def cold_enabled(self):
        return self.cr is not None and self.cr.continuum.quantum.cold

    def sea(self):
        column = self.pop[:, 1:]@np.arange(1., 4.)
        if not self.gpu:
            return quantum.cold(column, self.length)
        # Several energy and pressure checks share one charge state.
        # Compare values since both populations and AMR depths can change in place.
        last = getattr(self, '_sea_cache', None)
        if last is not None and np.array_equal(column, last[0]) and np.array_equal(self.length, last[1]):
            return last[2]
        energy = quantum.cold(column, self.length, self.gpu)
        energy.flags.writeable = False
        self._sea_cache = column, self.length.copy(), energy
        return energy

    def state(self):
        super().state()
        if self.cr is not None:
            self.u += self.cr.stored()
            if self.cold_enabled:
                energy = self.sea()
                self.u += energy
                self.pressure += (2/3)*energy/self.length
            if self.cr.continuum.fermi:
                self.temp = dense.temperature(self.temp, self.ne)

    def react(self, dt):
        self.charge_step(dt)
        if self.cr is not None:
            self.eh += self.cr.reconcile(self.pop)
            self.state()

    def charge_step(self, dt):
        thresholds = None
        if self.cr is not None:
            model = self.cr.continuum
            if model.fermi or model.ipd:
                self.state()
            if model.ipd:
                thresholds = self.threshold-model.shift(self)
        if not self.gpu:
            return super().react(dt, thresholds)
        if thresholds is None:
            thresholds = np.broadcast_to(self.threshold, (len(self.mass), 3))
        cfg = self.cfg
        from dense_gpu import table
        logs, _ = table(self.cr is not None and self.cr.continuum.fermi)
        tf = dense.FERMI*self.ne**(2/3) if len(logs) else np.zeros_like(self.ee)
        result = self.gpu.run('react', len(self.mass),
                              [dt, self.dz, cfg['exchange_ps']*1e-12, cfg['impact'],
                               cfg['recombine'], e, *self.threshold, len(logs), k,
                               quantum.COLD if self.cold_enabled else 0.,
                               self.cr is not None and self.cr.continuum.quantum.pauli],
                              [np.column_stack((self.pop, self.ee, self.eh, self.length,
                                                    thresholds, tf))], 8*len(self.mass),
                              self.gpu.fermi_table(len(logs)))
        y = result.reshape(-1, 8)
        self.pop, self.ee, self.eh = y[:, :4].copy(), y[:, 4].copy(), y[:, 5].copy()
        self.limited += int(y[:, 6].sum())
        self.stiff |= bool(y[:, 7].any())
        self.state()

    def transport(self, dt):
        # Cold and thermal energies both have gamma=5/3. Carry the sum
        # through pressure work and open faces, then recover the thermal part.
        electronic = self.ee+self.sea() if self.cold_enabled else self.ee
        u = np.column_stack((self.pop*self.atom, self.momentum,
                            electronic+self.eh+.5*self.mass*self.speed**2, electronic, self.eh))
        if self.cr is not None:
            u = np.column_stack((u, self.cr.values))
        widths = self.grid.width if self.grid else [np.full(n, dx) for n, dx in zip(self.shape[::-1], self.spacing)]
        smallest = np.array([w.min() for w in widths])
        left = dt
        for _ in range(64):
            mass = u[:, :4].sum(axis=1)
            v = np.divide(u[:, 4:7], mass[:, None], out=np.zeros_like(self.momentum), where=mass[:, None] > 0)
            pressure = (2/3)*np.maximum(0., u[:, 7]-.5*np.sum(u[:, 4:7]*v, axis=1))
            sound = np.sqrt((5/3)*ratio(pressure, mass))
            inv = np.sum(np.max(np.abs(v)+sound[:, None], axis=0)/smallest)
            step = min(left, .42/max(inv, 1.))
            self.substeps += 1
            if self.local:
                u, lost = self.grid.transport(u, v, pressure, sound, step, self.gpu)
                escaped_energy = lost[7]
            elif self.gpu:
                result = self.gpu.run('euler', len(u), [self.shape[2], self.nz, step],
                                      [*widths, u], 15*len(u)).reshape(-1, 15)
                u = result[:, :10]
                loss = result[:, 10:]
                lost = self.grid.weight@loss if self.grid else loss.sum(axis=0)
                escaped_energy = lost[4]
            else:
                u, lost = fluxes(u.reshape(*self.shape, 10), v.reshape(*self.shape, 3),
                                 pressure.reshape(self.shape), sound.reshape(self.shape), self.spacing, step,
                                 self.grid)
                u = u.reshape(-1, 10)
                escaped_energy = lost[7]
            if self.cr is not None:
                escaped_energy += np.sum(lost[10:]*self.cr.energy)
            self.lost += lost[:4].sum()
            weight = self.grid.weight[0] if self.grid else 1.
            self.escaped[0] += (escaped_energy+lost[:4]@self.potential/self.atom)/weight
            left -= step
            if left <= 1e-12*dt:
                break
        else:
            raise ValueError('Превышен предел 64 подшагов факела. Увеличьте высоту ячейки или уменьшите шаг времени.')
        if self.cr is not None:
            self.cr.values = np.maximum(0., u[:, 10:])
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
        if self.cold_enabled:
            floor = self.sea()
            if np.any(floor > thermal+1.e-10*np.abs(u[:, 7])):
                raise ArithmeticError('Перенос опустил энергию ниже основного состояния. Уменьшите шаг.')
            self.ee = np.maximum(self.ee, floor)
            thermal -= floor
            self.ee -= floor
        self.eh = np.maximum(0., thermal-self.ee)

    def step(self, vapor, carried, dt):
        if not (vapor.any() or self.mass.any()):
            if self.cloud is not None:
                self.cloud.step(self, dt)
                if getattr(getattr(self.cloud,'maxwell',None),'opt',{}).get('field_amr'):
                    self.grid.adapt(self)
            return
        face = self.grid.bottom if self.local else slice(0, self.nr)
        self.supplied += vapor.sum()
        if self.grid:
            vapor = self.grid.surface(vapor)
            carried = self.grid.surface(carried)
        old = self.mass[face].copy()
        self.mass[face] += vapor
        mix = ratio(old, self.mass[face])
        self.eh[face] += .5*old*self.speed[face]**2*(1-mix)
        self.speed[face] *= mix
        injection = self.cfg['heat_fraction']*carried
        self.injected[face] += injection
        amount = vapor/self.atom
        seed = np.minimum(amount*self.cfg['seed_pct']*.01, .9*injection/self.chi)
        cold_cost = 0.
        if self.cold_enabled and seed.any():
            electrons = self.pop[face, 1:]@np.arange(1., 4.)
            dz = self.length[face]
            initial = quantum.cold(electrons, dz, self.gpu)
            full = quantum.cold(electrons+seed, dz, self.gpu)-initial
            # Convexity bounds the exact energy cost by the secant.
            scale = np.minimum(1., ratio(.9*injection, seed*self.chi+full))
            cold_cost = full
            if np.any((scale < 1.) & (seed > 0.)):
                seed *= scale
                cold_cost = quantum.cold(electrons+seed, dz, self.gpu)-initial
        self.pop[face, 0] += amount-seed
        self.pop[face, 1] += seed
        free = injection-seed*self.chi-cold_cost
        hot = free*ratio(seed, amount+seed)
        self.ee[face] += hot
        self.eh[face] += free-hot
        self.ee += self.light_e
        self.eh += self.pending-self.light_e
        self.light_e.fill(0.)
        self.pending.fill(0.)
        if self.cr is not None:
            self.eh += self.cr.reconcile(self.pop)
        self.react(.5*dt)
        self.transport(dt)
        self.react(.5*dt)
        keep = np.exp(-dt/(self.cfg['lifetime_ns']*1e-9))
        self.lost += (self.grid.weight@self.mass if self.grid else self.mass.sum())*(1-keep)
        self.escaped += (self.u+.5*self.mass*self.speed**2)*(1-keep)
        if self.cr is not None:
            self.cr.values *= keep
        if self.cold_enabled:
            old_sea = self.sea()
        for field in (self.pop, self.momentum, self.mass, self.ee, self.eh):
            field *= keep
        if self.cold_enabled:
            self.ee += np.maximum(0., keep*old_sea-self.sea())
        self.state()
        if self.cloud is not None:
            self.cloud.step(self, dt)
        if self.grid:
            self.grid.adapt(self)
        self.max_z = np.maximum(self.max_z, self.mean)
        self.peaks = np.maximum(self.peaks, self.values())

    def sample(self, time):
        super().sample(time)
        if self.cloud is not None:
            self.cloud.sample()
            if self.cloud.maxwell is not None:
                self.cloud.maxwell.sample(time)
        if self.cr is not None:
            self.cr.sample(time, self.area)
            if self.cr.continuum.quantum.active:
                self.cr.continuum.quantum.sample(self, time)
        profile = self.mass*self.area
        if self.local:
            profile = np.bincount(self.grid.parent, weights=profile, minlength=self.grid.parents)
        profile = profile.reshape(self.nz, self.nr).sum(axis=1)
        z = np.searchsorted(profile.cumsum(), .99*profile.sum())+1 if profile.any() else 0
        self.log[-1][-1] = float((self.grid.edges[2][z] if self.grid and not self.local else z*self.dz)*1e6)

    def results(self, area):
        r = super().results(self.area)
        condensed = self.cloud.total/area[0] if self.cloud is not None else 0.
        mass_error = abs(self.supplied-condensed-self.lost-self.mass@self.area/area[0])/max(self.supplied, 1e-300)
        if not np.isfinite(mass_error) or mass_error > 1e-7:
            raise ArithmeticError('Нарушен баланс массы объёмной плазмы.')
        velocity = np.divide(self.momentum, self.mass[:, None], out=np.zeros_like(self.momentum),
                             where=self.mass[:, None] > 0)
        fields = np.column_stack((self.mass/self.length, self.ne, self.temp, self.heavy, self.mean,
                                  self.pressure*1e-6, velocity))
        r['volume'] = dict(shape=list(self.shape), spacing_um=(np.array(self.spacing)*1e6).tolist(),
                           fields=fields.tolist(), mass_error=float(mass_error), steps=self.substeps,
                           remaining_pg=float(self.mass@self.area*1e15),
                           escaped_pg=float(self.lost*area[0]*1e15))
        if self.grid:
            r['volume']['grid'] = self.grid.result()
        if self.cr is not None:
            r['kinetic']['excitation'] = dict(backend='OpenCL FP64' if self.gpu else 'CPU',
                                               remaining_pJ=float(self.cr.stored()@self.area*1e12),
                                               limited=self.cr.limited, inverted=self.cr.inverted,
                                               levels=list(self.cr.index), history=self.cr.history)
            if self.cr.continuum.enabled:
                r['kinetic']['excitation']['continuum'] = self.cr.continuum.result()
            if self.cr.light_history:
                r['kinetic']['excitation']['photons'] = dict(
                    history=self.cr.light_history, limited=self.cr.saturated,
                    ionized=self.cr.events[:3].tolist(), pumped=self.cr.events[3:].tolist(),
                    stark_nm=self.cr.width_peak.tolist(), electron_pJ=float(self.cr.electron_J*1e12),
                    outside_table=self.cr.extrapolated)
        return r
