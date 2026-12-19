"""Finite-volume ordinates with coherent anisotropic scattering on AMR leaves."""
import itertools
import platform

import numpy as np
from scipy.constants import h, c, k
from scipy.sparse import csr_matrix

from spatial import SpatialSpectrum, line_profile

# The bundled Linux AArch64 BLAS can produce incorrect small GEMMs
# under emulation. Use NumPy's direct contraction on that platform.
_DIRECT_MIX = platform.system() == 'Linux' and platform.machine().lower() in ('aarch64', 'arm64')

FAILURE = 'Рассеяние не сошлось за 256 проходов. Проверьте оптическую толщину и разрешение.'


def directions(count):
    # Equal weights within an octahedrally symmetric rule.
    signs = np.array(list(itertools.product((-1., 1.), repeat=3)))
    if count == 8:
        return signs/np.sqrt(3.)
    return np.vstack([signs*(1+axis) for axis in np.eye(3)])/np.sqrt(6.)


def phase_matrix(mu, g):
    """Discrete Henyey-Greenstein phase function with matched first moment."""
    cosine = np.clip(np.einsum('ij,kj->ik', mu, mu), -1., 1.)
    if not g:
        return np.full_like(cosine, 1./len(mu))
    low, high = -.999, .999
    for _ in range(52):
        a = .5*(low+high)
        weights = (1+a*a-2*a*cosine)**-1.5
        weights /= weights.sum(axis=0)
        if np.sum(weights[:, 0]*cosine[:, 0]) < g:
            low = a
        else:
            high = a
    if len(mu) == 24:
        # Matching only <cos> leaves a transverse drift on the (2,1,1)
        # orbit. Correct it while retaining positivity and reciprocity.
        from scipy.optimize import root
        major = np.where(abs(mu) > .7, np.sign(mu), 0.)
        bias = np.einsum('ij,kj->ik', major, mu)
        bias = bias+bias.T
        def adjusted(x):
            exponent = x[0]*cosine+x[1]*bias
            p = weights*np.exp(exponent-exponent.max(axis=0))
            return p/p.sum(axis=0)
        def residual(x):
            moment = np.sum(adjusted(x)[:, :1]*mu, axis=0)
            return (moment-g*mu[0])[:2]
        fit = root(residual, [0., 0.], tol=1e-11)
        if not np.all(abs(fit.fun) < 1e-12):
            raise ArithmeticError('Не удалось нормировать индикатрису рассеяния.')
        weights = adjusted(fit.x)
    return weights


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
    def __init__(self, grid, count, g=0., gpu=None):
        self.count = count
        self.mu = directions(count)
        self.g, self.gpu = g, gpu
        self.phase = phase_matrix(self.mu, g)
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
        if gpu:
            # Per target cell: upstream neighbour, signed axis, area / source volume.
            src = np.r_[a, b]
            dst = np.r_[b, a]
            order = np.argsort(dst, kind='stable')
            self.ptr = np.r_[0, np.bincount(dst, minlength=grid.n).cumsum()]
            self.links = np.column_stack((src, np.r_[axis+1, -1-axis],
                                          np.tile(area, 2)/grid.volume[src]))[order]
        else:
            mu = self.mu[:, axis]
            src, dst = np.where(mu > 0, a, b), np.where(mu > 0, b, a)
            offset = np.arange(count)[:, None]*grid.n
            rate = abs(mu)*area/grid.volume[src]
            self.stream = csr_matrix((rate.ravel(), ((dst+offset).ravel(), (src+offset).ravel())),
                                     shape=(count*grid.n, count*grid.n))
        self.down = np.maximum(0., -self.mu[:, 2, None])/grid.length[self.bottom]
        self.exits = []
        self.boundaries = []
        for axis in range(3):
            face = grid.open & ~grid.wall & (grid.axis == axis)
            cells = grid.a[face]
            rate = np.maximum(0., self.mu[:, axis, None]*grid.sign[face])/grid.width[axis][cells]
            self.exits.append((cells, rate))
            if gpu:
                self.boundaries.append(np.column_stack((cells, grid.sign[face]/grid.width[axis][cells])))

    def solve(self, alpha, scatter, emitted, surface, eps, cover, progress=None):
        """Band-integrated joules. March positive packets one face per iteration."""
        bottom = self.bottom
        if self.gpu:
            from angular_gpu import march
            self.path_sum, down, leaks, step = march(self, alpha, scatter, emitted, surface, eps, cover, progress)
        else:
            path, step = self.cpu_path(alpha, scatter, emitted, surface, eps, cover, progress)
            down = np.einsum('ij,ijk->jk', self.down, path[:, bottom])
            leaks = np.array([np.einsum('ij,ijk->k', rate, path[:, cells])
                              for cells, rate in self.exits])
            self.path_sum = path.sum(axis=0)
        leaks[2] += (down*(1-cover[:, None])).sum(axis=0)
        heat = alpha*self.path_sum-emitted
        return heat, down*eps*cover[:, None], leaks, step

    def cpu_path(self, alpha, scatter, emitted, surface, eps, cover, progress):
        n, bands = emitted.shape
        bottom = self.bottom
        power = np.broadcast_to(emitted/self.count, (self.count, n, bands)).copy()
        power[:, bottom] += self.up[:, None, None]*surface
        total = power.sum(axis=(0, 1))
        sigma = scatter[:, None]
        # In the isotropic limit sum repeat scatterings in a cell analytically.
        free = self.rate[:, :, None]+alpha
        inv = 1/(free+sigma)
        scattering = scatter.any()
        if scattering and not self.g:
            escape = (free*inv).mean(axis=0)
        elif scattering:
            mixed = np.empty_like(power)
        path = np.zeros_like(power)
        reflect = (1-eps)*cover[:, None]
        for step in range(257):
            if step % 8 == 0:
                if progress and step:
                    progress()
                if np.all(power.sum(axis=(0, 1)) <= 1e-11*total):
                    break
            if step == 256:
                raise ArithmeticError(FAILURE)
            power *= inv
            if scattering and not self.g:
                isotropic = power.mean(axis=0)*sigma/escape
                power += inv*isotropic
            path += power
            down = np.einsum('ij,ijk->jk', self.down, power[:, bottom])
            local = power
            power = (self.stream @ local.reshape(-1, bands)).reshape(path.shape)
            if self.g and scattering:
                # Mix all cell-band pairs in one dense product, reusing storage.
                if _DIRECT_MIX:
                    np.einsum('ij,jkb->ikb', self.phase, local, out=mixed)
                else:
                    np.matmul(self.phase, local.reshape(self.count, -1), out=mixed.reshape(self.count, -1))
                mixed *= sigma
                power += mixed
            power[:, bottom] += self.up[:, None, None]*(down*reflect)
        return path, step


class AngularSpectrum(SpatialSpectrum):
    def __init__(self, cfg, grid, ambient, gpu, thresholds=None):
        super().__init__(cfg, grid, ambient, gpu, thresholds)
        self.centers = .5*(self.edge+np.r_[0., self.edge[:-1]])
        self.centers[-1] = np.inf
        self.settings = cfg['spatial']['angular']
        self.rows = self.settings['transitions']
        self.manual = len(cfg['spatial']['lines'])
        self.fixed = len(self.lines)-len(self.rows)
        self.stats = np.zeros((len(self.rows), 4))
        self.operator = None
        self.progress = None
        self.max_hops = 0

    def exchange(self, plume, t, available, dt, present):
        grid = self.grid
        if self.operator is None or self.operator.version is not grid.ids:
            self.operator = Ordinates(grid, self.settings['directions'], self.settings.get('g', 0.), self.gpu)
        op = self.operator
        actual = self.source(t, dt)*self.eps[:, None]*present
        required = actual.sum(axis=0)
        self.limited += int(np.count_nonzero(required > available))
        actual *= np.minimum(1., available/np.maximum(required, 1e-300))
        surface = actual.T[op.ray]*op.area[:, None]
        cr = plume.cr
        capture = None
        if cr is not None and (cr.continuum.recombines or cr.continuum.cfg):
            capture = cr.continuum.capture(plume, dt, self.edge, self.lines[self.manual:self.fixed])
        density = plume.mass/grid.length
        alpha = self.opacity[:, None]*density
        thermal = self.source(plume.heavy, dt)
        # Isotropic source 4*pi*B, where source() already includes pi*dt.
        emitted = 4*thermal*alpha
        states = (cr.step(plume, dt) if cr is not None else
                  populations(self.rows, plume.pop/grid.length[:, None], plume.heavy))
        spontaneous = np.zeros_like(emitted) if cr is not None else emitted
        channels = None
        if cr is not None and cr.optical:
            from photo import Channels, FAILURE as PHOTO_FAILURE
            channels = Channels(plume, self.centers)
        powers = []
        for i, (ids, lam, width, strength, charge, offsets, widths) in enumerate(self.lines):
            if self.manual <= i < self.fixed:
                if channels and cr.pump and cr.continuum.quantum.rows:
                    j = len(cr.rows)+i-self.manual
                    _, extinction = einstein(cr.photo_rows[j], states)
                    phi = line_profile(offsets, widths, lam, width, plume.atom, plume.heavy, self.gpu)
                    channels.line(j, ids, phi*extinction)
                continue
            if i >= self.fixed and cr is not None and cr.table.size:
                from plume import ratio
                temperature = ratio(plume.ee, 1.5*k*plume.ne*grid.length)
                if cr.continuum.fermi:
                    import dense
                    temperature = dense.temperature(temperature, plume.ne)
                width = cr.width(i-self.fixed, temperature, plume.ne)
            phi = line_profile(offsets, widths, lam, width, plume.atom, plume.heavy, self.gpu)
            if i < self.fixed:
                extra = strength*phi*(plume.pop[:, charge]*plume.atom/grid.length)
                alpha[ids] += extra
                emitted[ids] += 4*extra*thermal[ids]
            else:
                j = i-self.fixed
                row = self.rows[j]
                power, extinction = einstein(row, states)
                if channels and cr.pump:
                    channels.line(j, ids, phi*extinction)
                else:
                    alpha[ids] += phi*extinction
                spontaneous[ids] += phi*widths[:, None]*(power*dt)
                powers.append(power)
                self.stats[j, :2] = [np.sum(states[charge, level]*grid.volume) for level in row[:2]]
                self.stats[j, 2] = max(self.stats[j, 2], np.sum(power*grid.volume))
        required = emitted.sum(axis=0)*grid.length
        self.limited += int(np.count_nonzero(required > .25*plume.eh))
        scale = np.minimum(1., .25*plume.eh/np.maximum(required, 1e-300))
        for j, power in enumerate(powers):
            self.stats[j, 3] += np.sum(power*(1. if cr is not None else scale)*grid.volume)*dt
        emitted *= scale*grid.volume
        if cr is not None:
            if capture is not None:
                spontaneous += capture/grid.length
            self.decay = spontaneous.sum(axis=0)*grid.length
            emitted += spontaneous*grid.volume
        for _ in range(32):
            opacity = channels.opacity(alpha) if channels else alpha
            heat, down, leaks, hops = op.solve(opacity.T, self.settings['scatter']*density, emitted.T,
                                               surface, self.eps, present[op.ray], self.progress)
            self.max_hops = max(self.max_hops, hops)
            if channels:
                taken = channels.accept(op.path_sum.T/grid.volume)
                if taken is None:
                    continue
                # Already credited to binding, excitation and photoelectrons.
                self.decay -= taken
            break
        else:
            raise ArithmeticError(PHOTO_FAILURE)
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
                                 max_hops=self.max_hops, g=self.settings.get('g', 0.),
                                 backend='OpenCL FP64' if self.gpu else 'CPU',
                                 populations='CR' if 'upsilon' in self.settings else 'Boltzmann')
        for line in result['lines'][self.manual:self.fixed]:
            line['satellite'] = True
        for line, row, stats in zip(result['lines'][self.fixed:], self.rows, self.stats):
            line.pop('strength')
            if 'upsilon' in self.settings:
                line['upsilon'] = self.settings['upsilon'][self.rows.index(row)]
            line.update(transition=row, lower_count=float(stats[0]), upper_count=float(stats[1]),
                        peak_W=float(stats[2]), spontaneous_pJ=float(stats[3]*1e12))
        return result
