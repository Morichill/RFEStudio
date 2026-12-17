"""Planck groups and discrete ordinates on a stack of finite-volume cells."""
import numpy as np
from scipy.constants import h, c, k
from scipy.integrate import cumulative_trapezoid

from radiation import SIGMA, MU, WEIGHTS

# Fraction of black-body power at wavelengths shorter than hc/(x kT).
_X = np.linspace(0., 60., 30001)
_kernel = _X**3/np.expm1(np.where(_X > 0, _X, 1.))
_tail = -cumulative_trapezoid(_kernel[::-1], _X[::-1], initial=0.)[::-1]
_tail /= _tail[0]


def validate(settings, nr):
    if not isinstance(settings, dict):
        raise ValueError('Проверьте параметры объёмной плазмы.')
    nz = settings.get('nz')
    if type(nz) is not int or not 3 <= nz <= 32 or nz*nr > 16384:
        raise ValueError('Нужно 3–32 ячейки по z и не более 16 384 ячеек факела.')
    bands = settings.get('bands')
    if not isinstance(bands, list) or not 2 <= len(bands) <= 8:
        raise ValueError('Задайте 2–8 спектральных полос.')
    if any(not isinstance(r, list) or len(r) != 3 or
           any(type(x) not in (int, float) or not 0 <= x <= 1e10 for x in r) for r in bands):
        raise ValueError('Нужны три неотрицательных числа на полосу.')
    edge, _, eps = np.array(bands, dtype=float).T
    if edge[-1] or edge[0] < 1 or np.any(np.diff(edge[:-1]) <= 0) or eps.max() > 1:
        raise ValueError('Границы от 1 нм должны возрастать, последняя 0 означает ∞. Требуется 0 ≤ ε ≤ 1.')


    if 'spatial' in settings:
        from spatial import bins
        bins(settings, nr)


def fractions(t, edge):
    t = np.atleast_1d(t)
    cut = h*c*1e9/(k*edge[:-1, None]*np.maximum(t, 1e-15))
    f = np.interp(cut, _X, _tail)
    return np.diff(f, axis=0, prepend=0., append=1.)


def sweep(tau, source, emission, eps, present):
    """Bottom cell first. Integrated energies per horizontal area in J/m²."""
    absorb = -np.expm1(-tau[..., None]/MU)
    gas = np.zeros_like(source)
    intensity = np.zeros((*emission.shape, len(MU)))
    def cross(z):
        delta = absorb[:, z]*(intensity-source[:, z, :, None])
        gas[:, z] += np.sum(delta*WEIGHTS, axis=-1)
        intensity[:] -= delta
    for z in reversed(range(tau.shape[1])):
        cross(z)
    down = np.sum(intensity*WEIGHTS, axis=-1)
    returned = eps*down*present
    intensity[:] = (emission+(1-eps)*down*present)[..., None]
    for z in range(tau.shape[1]):
        cross(z)
    return gas, returned, np.sum(intensity*WEIGHTS, axis=-1)+down*(~present)


class Spectrum:
    def __init__(self, bands, nz, nr, ambient, area, gpu):
        self.edge, self.opacity, self.eps = np.array(bands, dtype=float).T
        self.ambient = fractions(ambient, self.edge)*ambient**4
        self.shape = (len(bands), nz, nr)
        self.gpu, self.area = gpu, area
        self.totals = np.zeros((4, len(bands)))
        self.limited = 0

    def source(self, t, dt):
        return SIGMA*dt*np.maximum(0., fractions(t, self.edge)*t**4-self.ambient)

    def exchange(self, plume, t, available, dt, present):
        eps = self.eps[:, None]
        emission = self.source(t, dt)*eps*present
        required = emission.sum(axis=0)
        self.limited += int(np.count_nonzero(required > available))
        emission *= np.minimum(1., available/np.maximum(required, 1e-300))
        tau = self.opacity[:, None]*plume.mass
        source = self.source(plume.heavy, dt)
        # Upper bound on two-sided emission, since 1-exp(-tau/mu) <= tau/mu.
        required = 2*np.sum(source*np.minimum(1., 2*tau), axis=0)
        self.limited += int(np.count_nonzero(required > .25*plume.eh))
        source *= np.minimum(1., .25*plume.eh/np.maximum(required, 1e-300))
        if self.gpu:
            nb, nz, nr = self.shape
            count = nr*nb
            data = self.gpu.run('spectrum', count, [nz, nr, nb],
                                [MU, WEIGHTS, self.eps, present, emission, tau, source], count*(nz+2))
            gas = data[:nz*count].reshape(self.shape)
            returned, escape = data[nz*count:].reshape(2, nb, nr)
        else:
            gas, returned, escape = sweep(tau.reshape(self.shape), source.reshape(self.shape),
                                          emission, eps, present)
        self.totals += self.area*np.array([emission.sum(axis=1), returned.sum(axis=1),
                                            gas.sum(axis=(1, 2)), escape.sum(axis=1)])
        return ((returned-emission).sum(axis=0), gas.sum(axis=0).ravel(), escape.sum(axis=0),
                returned.sum(axis=0), emission.sum(axis=0))

    def result(self):
        return dict(bands=np.column_stack((self.edge, self.opacity, self.eps, self.totals.T*1e6)).tolist(),
                    limited=self.limited)
