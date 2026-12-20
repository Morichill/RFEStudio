"""Expanding, singly ionized LTE slab above each annulus. SI, areal energies."""
import numpy as np
from scipy.constants import k, h, m_e, e, epsilon_0, c, atomic_mass


def saha(density, joules, chi):
    """Solve for ion fraction and temperature given U/atom, including ionization."""
    valid = (density > 0) & (joules > 0)
    n = np.where(valid, density, 1.)
    u = np.where(valid, joules, chi)
    # Solve in logit space so a cold plume does not acquire an ionization floor.
    lo, hi = np.full_like(u, -320.), np.full_like(u, 36.)
    log_k = np.log(2*(2*np.pi*m_e*k/h**2)**1.5)-np.log(n)
    for _ in range(44):
        mid = (lo+hi)/2
        x = 1/(1+np.exp(-mid))
        t = np.maximum((u-chi*x)/(1.5*k*(1+x)), 1e-20)
        lower = mid-np.logaddexp(0., -mid) < log_k+1.5*np.log(t)-chi/(k*t)
        lo, hi = np.where(lower, mid, lo), np.where(lower, hi, mid)
    x = np.where(valid & (lo > -320.), 1/(1+np.exp(-lo)), 0.)
    return x, np.where(valid, (u-chi*x)/(1.5*k*(1+x)), 0.)


def drude(ne, omega, collisions):
    eps = 1-ne*(e**2/(epsilon_0*m_e))/(omega*(omega+1j*collisions))
    index = np.sqrt(eps)
    return np.abs((index-1)/(index+1))**2, 2*omega*index.imag/c


def ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(b), where=b > 0)


class Plume:
    def __init__(self, cfg, nr, wavelength):
        self.atom = cfg['mass_u']*atomic_mass
        self.chi = cfg['ion_eV']*e
        self.omega = 2*np.pi*c/(wavelength*1e-9)
        self.cfg = cfg
        self.length = np.full(nr, cfg['length_nm']*1e-9)
        (self.mass, self.u, self.speed, self.temp, self.x, self.ne, self.pressure,
         self.absorbed, self.reflected, self.injected, self.escaped, self.pending) = np.zeros((12, nr))
        self.peaks = np.zeros((5, nr))
        self.underresolved = False
        self.log = []

    def optics(self, incident, dt):
        reflection, absorption = drude(self.ne, self.omega, self.cfg['collision_Hz'])
        tau = absorption*self.length+self.cfg['opacity']*self.mass*(1-self.x)
        entering = incident*(1-reflection)
        self.reflected += dt*incident*reflection
        self.pending = dt*entering*(-np.expm1(-tau))
        self.absorbed += self.pending
        return entering*np.exp(-tau), tau

    def state(self):
        column = self.mass/self.atom
        n = column/self.length
        self.x, self.temp = saha(n, ratio(self.u, column), self.chi)
        self.ne = self.x*n
        self.pressure = (n+self.ne)*k*self.temp

    def step(self, vapor, carried, dt):
        if not (vapor.any() or self.mass.any()):
            return
        # Mix newly evaporated, initially stationary material inelastically.
        old = self.mass
        self.mass = old+vapor
        mix = ratio(old, self.mass)
        self.u += .5*old*self.speed**2*(1-mix)
        self.speed *= mix
        injection = carried*self.cfg['heat_fraction']
        self.injected += injection
        self.u += injection+self.pending
        self.pending.fill(0.)
        self.state()
        # Piston expansion at frozen charge. Bound work by adiabatic cooling.
        predicted = self.speed+.5*dt*ratio(self.pressure, self.mass)
        self.underresolved |= bool(np.any((self.mass > 0) & (dt*predicted > .25*self.length)))
        thermal = 1.5*self.pressure*self.length
        work = thermal*(-np.expm1((-2/3)*np.log1p(dt*predicted/self.length)))
        v = np.sqrt(self.speed**2+2*ratio(work, self.mass))
        self.length += dt*.5*(self.speed+v)
        self.speed = v
        self.u = np.maximum(0., self.u-work)
        survival = np.exp(-dt/(self.cfg['lifetime_ns']*1e-9))
        self.escaped += (self.u+.5*self.mass*v*v)*(1-survival)
        self.u *= survival
        self.mass *= survival
        self.state()
        self.peaks = np.maximum(self.peaks, self.values())

    def values(self):
        return np.array([self.temp, self.ne, 100*self.x, self.speed, self.pressure*1e-6])

    def sample(self, time):
        self.log.append([time*1e9, *self.values().max(axis=1).tolist(),
                         float(self.length[self.mass > 0].max(initial=0.)*1e6)])

    def results(self, area):
        energy = self.u+.5*self.mass*self.speed**2
        total = area@(self.injected+self.absorbed)+getattr(self,'incoming_J',0.)
        radiation = area@self.radiation if hasattr(self, "radiation") else 0.
        field = getattr(getattr(self,'cloud',None),'maxwell',None)
        if field is not None:
            total += field.heat
        transfer = self.cloud.energy if getattr(self, "cloud", None) is not None else 0.
        error = abs(total+radiation-transfer-area@(energy+self.escaped))/max(total+abs(radiation), 1e-300)
        if not np.isfinite(error) or error > 1e-7 or not np.isfinite(self.peaks).all():
            raise ArithmeticError('Нарушен баланс факела. Проверьте шаг и параметры плазмы.')
        return dict(history=self.log, peaks=self.peaks.T.tolist(), energy_error=float(error),
                    absorbed_uJ=float(area@self.absorbed*1e6), reflected_uJ=float(area@self.reflected*1e6),
                    injected_uJ=float(area@self.injected*1e6), escaped_uJ=float(area@self.escaped*1e6),
                    remaining_uJ=float(area@energy*1e6))
