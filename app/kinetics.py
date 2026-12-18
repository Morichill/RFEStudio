"""Non-equilibrium expanding column. Populations per m², energy per m²."""
import numpy as np
from scipy.constants import k, e

from plume import Plume, ratio, drude

Z = np.arange(4.)


def transitions(fractions, up, down, dt):
    """Backward Euler on a nearest-neighbour birth/death chain at fixed rates."""
    a = np.broadcast_to(np.eye(4), (len(fractions), 4, 4)).copy()
    i = np.arange(3)
    a[:, i, i] += dt*up
    a[:, i+1, i] -= dt*up
    a[:, i+1, i+1] += dt*down
    a[:, i, i+1] -= dt*down
    out = np.linalg.solve(a, fractions[..., None])[..., 0]
    out = np.maximum(out, 0.)
    return out/np.maximum(out.sum(axis=1, keepdims=True), 1e-300)


class KineticPlume(Plume):
    """Separate electron and heavy temperatures. No assumption of Saha balance."""
    def __init__(self, cfg, nr, wavelength, area):
        self.area = area
        super().__init__(cfg, nr, wavelength)
        self.threshold = np.array([cfg['ion_eV'], cfg['second_eV'], cfg['third_eV']])
        self.potential = np.r_[0., self.threshold.cumsum()]*e
        self.pop = np.zeros((nr, 4))
        self.ee, self.eh, self.heavy, self.mean, self.light_e = np.zeros((5, nr))
        self.charge_log = []
        self.max_z = np.zeros(nr)
        self.limited = 0
        self.stiff = False

    def state(self):
        nuclei = self.pop.sum(axis=1)
        electrons = self.pop@Z
        self.mean = ratio(electrons, nuclei)
        self.x = ratio(self.pop[:, 1:].sum(axis=1), nuclei)
        self.temp = ratio(self.ee, 1.5*k*electrons)
        self.heavy = ratio(self.eh, 1.5*k*nuclei)
        self.ne = electrons/self.length
        self.pressure = (self.ee+self.eh)*(2/3)/self.length
        self.u = self.ee+self.eh+self.pop@self.potential

    def optics(self, incident, dt):
        out, tau = super().optics(incident, dt)
        _, alpha = drude(self.ne, self.omega, self.cfg['collision_Hz'])
        self.light_e = self.pending*ratio(alpha*self.length, tau)
        return out, tau

    def react(self, dt, thresholds=None):
        self.state()
        cfg = self.cfg
        nuclei = self.pop.sum(axis=1)
        electrons = self.pop@Z
        # Exact two-reservoir exchange for frozen particle numbers.
        equil = (self.ee+self.eh)*ratio(electrons, electrons+nuclei)
        fd = getattr(self, 'cr', None) is not None and self.cr.continuum.fermi
        if fd:
            from dense import temperature
            lo, hi = np.zeros_like(equil), self.ee+self.eh
            for _ in range(44):
                trial = .5*(lo+hi)
                hot = temperature(ratio(trial, 1.5*k*electrons), self.ne) > ratio(self.ee+self.eh-trial, 1.5*k*nuclei)
                hi, lo = np.where(hot, trial, hi), np.where(hot, lo, trial)
            equil = np.where(electrons > 0, trial, 0.)
        delta = (equil-self.ee)*(-np.expm1(-dt/(cfg['exchange_ps']*1e-12)))
        self.ee += delta
        self.eh -= delta
        t = np.maximum(ratio(self.ee, 1.5*e*electrons), 1e-6)[:, None]
        if fd:
            t = np.maximum(temperature(ratio(self.ee, 1.5*k*electrons), self.ne)*k/e, 1e-6)[:, None]
        chi = self.threshold if thresholds is None else thresholds
        up = cfg['impact']*self.ne[:, None]*np.sqrt(t)*np.exp(-chi/t)
        quantum = self.cr.continuum.quantum if getattr(self, 'cr', None) is not None else None
        if quantum and quantum.pauli:
            from quantum import eta, impact, FERMI
            up *= impact(eta(FERMI*self.ne**(2/3), t[:, 0]*e/k))[:, None]
        down = cfg['recombine']*self.ne[:, None]*np.arange(1., 4.)**2/np.sqrt(t)
        self.stiff |= bool(np.any(dt*(up+down) > 1.))
        f = self.pop/np.where(nuclei > 0, nuclei, 1.)[:, None]
        change = transitions(f, up, down, dt)-f
        cost = nuclei*(change@self.potential)
        if quantum and quantum.cold:
            from quantum import cold
            initial = self.sea()
            binding = cost
            cost = binding+cold(nuclei*((change+f)@Z), self.length)-initial
        # Limit the whole flux, preserving sum and positivity. Recombination
        # deposits its binding energy locally (optically trapped limit).
        scale = np.minimum(1., .95*self.ee/np.where(cost > 0, cost, 1.))
        scale = np.where(cost > 0, scale, 1.)
        self.limited += int(np.count_nonzero(scale < 1.))
        self.pop = nuclei[:, None]*(f+change*scale[:, None])
        if quantum and quantum.cold:
            cost = binding*scale+self.sea()-initial
        else:
            cost *= scale
        self.ee -= np.maximum(cost, 0.)
        released = np.maximum(-cost, 0.)
        electrons = self.pop@Z
        share = ratio(electrons, nuclei+electrons)
        self.ee += released*share
        self.eh += released*(1-share)
        # No electron energy reservoir remains when all electrons are gone.
        empty = (self.pop@Z) < 1e-20*nuclei
        self.eh[empty] += self.ee[empty]
        self.ee[empty] = 0.
        self.state()

    def step(self, vapor, carried, dt):
        if not (vapor.any() or self.mass.any()):
            return
        old = self.mass
        self.mass = old+vapor
        mix = ratio(old, self.mass)
        self.eh += .5*old*self.speed**2*(1-mix)
        self.speed *= mix
        injection = self.cfg['heat_fraction']*carried
        self.injected += injection
        amount = vapor/self.atom
        seeded = np.minimum(amount*self.cfg['seed_pct']*.01, .9*injection/self.chi)
        self.pop[:, 0] += amount-seeded
        self.pop[:, 1] += seeded
        free = injection-seeded*self.chi
        hot = free*ratio(seeded, amount+seeded)
        self.ee += hot+self.light_e
        self.eh += free-hot+(self.pending-self.light_e)
        self.pending.fill(0.)
        self.light_e.fill(0.)
        self.react(.5*dt)
        predicted = self.speed+.5*dt*ratio(self.pressure, self.mass)
        self.underresolved |= bool(np.any((self.mass > 0) & (dt*predicted > .25*self.length)))
        fraction = -np.expm1((-2/3)*np.log1p(dt*predicted/self.length))
        work = (self.ee+self.eh)*fraction
        v = np.sqrt(self.speed**2+2*ratio(work, self.mass))
        self.length += .5*dt*(v+self.speed)
        self.speed = v
        self.ee *= 1-fraction
        self.eh *= 1-fraction
        self.react(.5*dt)
        keep = np.exp(-dt/(self.cfg['lifetime_ns']*1e-9))
        self.escaped += (self.u+.5*self.mass*v*v)*(1-keep)
        self.mass *= keep
        self.pop *= keep
        self.ee *= keep
        self.eh *= keep
        self.state()
        self.max_z = np.maximum(self.max_z, self.mean)
        self.peaks = np.maximum(self.peaks, self.values())

    def sample(self, time):
        super().sample(time)
        total = self.area@self.pop
        fractions = total/total.sum() if total.sum() > 0 else np.zeros(4)
        self.charge_log.append([time*1e9, float(self.heavy.max()), float(self.mean.max()),
                                *(100*fractions).tolist()])

    def results(self, area):
        base = super().results(area)
        base['kinetic'] = dict(history=self.charge_log, mean_peak=self.max_z.tolist(),
                               limited=self.limited, stiff=self.stiff)
        return base
