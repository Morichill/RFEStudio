"""Finite-volume ordinates with coherent isotropic scattering on AMR leaves."""
import itertools

import numpy as np
from scipy.constants import h, c, k
from scipy.sparse import csr_matrix

from spatial import SpatialSpectrum, line_profile


def directions(count):
    # Equal weights within an octahedrally symmetric rule.
    signs = np.array(list(itertools.product((-1., 1.), repeat=3)))
    if count == 8:
        return signs/np.sqrt(3.)
    return np.vstack([signs*(1+axis) for axis in np.eye(3)])/np.sqrt(6.)


def populations(rows, numbers, temperature):
    """Truncated Boltzmann partition per ion. Energies are wavenumbers in cm^-1."""
    levels = {}
    for low, high, gl, gu, _, charge, _ in rows:
        levels.setdefault(int(charge), {}).update({low: gl, high: gu})
    result = {}
    for charge, weights in levels.items():
        factors = {energy: g*np.exp(-energy*(100*h*c/k)/np.maximum(temperature, 1e-8))
                   for energy, g in weights.items()}
        norm = numbers[:, charge]/sum(factors.values())
        result.update({(charge, energy): norm*f for energy, f in factors.items()})
    return result


def einstein(row, states):
    """Spontaneous W/m³ and integrated extinction nm/m, including stimulated emission."""
    low, high, gl, gu, rate, z, _ = row
    wavelength = .01/(high-low)
    upper, lower = states[z, high], states[z, low]
    power = upper*rate*(h*c/wavelength)
    absorption = np.maximum(0., lower*(gu/gl)-upper)*rate*wavelength**4*1e9/(8*np.pi*c)
    return power, absorption


class Ordinates:
    def __init__(self, grid, count):
        self.count = count
        self.mu = directions(count)
        self.up = np.maximum(0., self.mu[:, 2])
        self.up /= self.up.sum()
        self.version = grid.ids
        self.bottom = grid.bottom
        self.ray = grid.ray
        self.area = grid.weight[grid.bottom]*grid.area
        self.volume = grid.volume
        self.rate = np.sum(abs(self.mu)[:, :, None]/np.array(grid.width), axis=1)
        # Pack all directions into one block-diagonal transport matrix.
        internal = ~grid.open
        a, b, axis, area = (x[internal] for x in (grid.a, grid.b, grid.axis, grid.face_area))
        mu = self.mu[:, axis]
        src, dst = np.where(mu > 0, a, b), np.where(mu > 0, b, a)
        offset = np.arange(count)[:, None]*grid.n
        rate = abs(mu)*area/grid.volume[src]
        self.stream = csr_matrix((rate.ravel(), ((dst+offset).ravel(), (src+offset).ravel())),
                                 shape=(count*grid.n, count*grid.n))
        self.down = np.maximum(0., -self.mu[:, 2, None])/grid.length[self.bottom]
        self.exits = []
        for axis in range(3):
            face = grid.open & ~grid.wall & (grid.axis == axis)
            cells = grid.a[face]
            rate = np.maximum(0., self.mu[:, axis, None]*grid.sign[face])/grid.width[axis][cells]
            self.exits.append((cells, rate))

    def solve(self, alpha, scatter, emitted, surface, eps, cover, progress=None):
        """Band-integrated joules. March positive packets one face per iteration."""
        n, bands = emitted.shape
        bottom = self.bottom
        power = np.broadcast_to(emitted/self.count, (self.count, n, bands)).copy()
        power[:, bottom] += self.up[:, None, None]*surface
        total = power.sum(axis=(0, 1))
        sigma = scatter[:, None]
        # Sum all repeat scatterings within the cell analytically.
        free = self.rate[:, :, None]+alpha
        inv = 1/(free+sigma)
        escape = (free*inv).mean(axis=0)
        path = np.zeros_like(power)
        reflect = (1-eps)*cover[:, None]
        for step in range(256):
            if step % 8 == 0:
                if progress and step:
                    progress()
                if np.all(power.sum(axis=(0, 1)) <= 1e-11*total):
                    break
            power *= inv
            if scatter.any():
                isotropic = power.mean(axis=0)*sigma/escape
                power += inv*isotropic
            path += power
            down = np.einsum('ij,ijk->jk', self.down, power[:, bottom])
            power = (self.stream @ power.reshape(-1, bands)).reshape(path.shape)
            power[:, bottom] += self.up[:, None, None]*(down*reflect)
        else:
            raise ArithmeticError('Рассеяние не сошлось за 256 проходов. Проверьте оптическую толщину и разрешение.')
        down = np.einsum('ij,ijk->jk', self.down, path[:, bottom])
        leaks = np.array([np.einsum('ij,ijk->k', rate, path[:, cells])
                          for cells, rate in self.exits])
        leaks[2] += (down*(1-cover[:, None])).sum(axis=0)
        heat = alpha*path.sum(axis=0)-emitted
        return heat, down*eps*cover[:, None], leaks, step


class AngularSpectrum(SpatialSpectrum):
    def __init__(self, cfg, grid, ambient, gpu):
        super().__init__(cfg, grid, ambient, gpu)
        self.settings = cfg['spatial']['angular']
        self.rows = self.settings['transitions']
        self.fixed = len(cfg['spatial']['lines'])
        self.stats = np.zeros((len(self.rows), 4))
        self.operator = None
        self.progress = None
        self.max_hops = 0

    def exchange(self, plume, t, available, dt, present):
        grid = self.grid
        if self.operator is None or self.operator.version is not grid.ids:
            self.operator = Ordinates(grid, self.settings['directions'])
        op = self.operator
        actual = self.source(t, dt)*self.eps[:, None]*present
        required = actual.sum(axis=0)
        self.limited += int(np.count_nonzero(required > available))
        actual *= np.minimum(1., available/np.maximum(required, 1e-300))
        surface = actual.T[op.ray]*op.area[:, None]
        density = plume.mass/grid.length
        alpha = self.opacity[:, None]*density
        thermal = self.source(plume.heavy, dt)
        # Isotropic source 4*pi*B, where source() already includes pi*dt.
        emitted = 4*thermal*alpha
        states = populations(self.rows, plume.pop/grid.length[:, None], plume.heavy)
        powers = []
        for i, (ids, lam, width, strength, charge, offsets, widths) in enumerate(self.lines):
            phi = line_profile(offsets, widths, lam, width, plume.atom, plume.heavy)
            if i < self.fixed:
                extra = strength*phi*(plume.pop[:, charge]*plume.atom/grid.length)
                alpha[ids] += extra
                emitted[ids] += 4*extra*thermal[ids]
            else:
                j = i-self.fixed
                row = self.rows[j]
                power, extinction = einstein(row, states)
                alpha[ids] += phi*extinction
                emitted[ids] += phi*widths[:, None]*(power*dt)
                powers.append(power)
                self.stats[j, :2] = [np.sum(states[charge, level]*grid.volume) for level in row[:2]]
                self.stats[j, 2] = max(self.stats[j, 2], np.sum(power*grid.volume))
        required = emitted.sum(axis=0)*grid.length
        self.limited += int(np.count_nonzero(required > .25*plume.eh))
        scale = np.minimum(1., .25*plume.eh/np.maximum(required, 1e-300))
        for j, power in enumerate(powers):
            self.stats[j, 3] += np.sum(power*scale*grid.volume)*dt
        emitted *= scale*grid.volume
        heat, down, leaks, hops = op.solve(alpha.T, self.settings['scatter']*density, emitted.T,
                                           surface, self.eps, present[op.ray], self.progress)
        self.max_hops = max(self.max_hops, hops)
        returned = np.zeros_like(actual.T)
        np.add.at(returned, op.ray, down)
        self.leaks += leaks
        self.totals += np.array([actual.sum(axis=1)*grid.area, returned.sum(axis=0),
                                 heat.sum(axis=0), leaks.sum(axis=0)])
        refund = returned.sum(axis=1)/grid.area
        up = actual.sum(axis=0)
        return refund-up, heat.sum(axis=1)/plume.area, leaks.sum(axis=0)/grid.area, refund, up

    def result(self):
        result = super().result()
        result['angular'] = dict(directions=self.settings['directions'], scatter=self.settings['scatter'],
                                 max_hops=self.max_hops)
        for line, row, stats in zip(result['lines'][self.fixed:], self.rows, self.stats):
            line.pop('strength')
            line.update(transition=row, lower_count=float(stats[0]), upper_count=float(stats[1]),
                        peak_W=float(stats[2]), spontaneous_pJ=float(stats[3]*1e12))
        return result
