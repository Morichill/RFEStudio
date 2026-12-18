"""Six conservative streams on a nonuniform mesh, with resolved Voigt lines."""
import numpy as np
from scipy.constants import k, c
from scipy.special import voigt_profile

from spectral import Spectrum

# Half-widths of the central bin and its neighbours in Lorentz FWHM.
OFFSETS = np.r_[np.arange(.1, 1.51, .2), 2., 3., 4., 6., 9., 14., 22., 32.]
MAX_SAMPLES = 450000


def spectral_rows(cfg):
    for row in cfg['lines']:
        yield row
    for z, _, _, dr, lam, width in cfg.get('angular', {}).get('dense', {}).get('branches', []):
        if dr:
            yield [lam, width, 0., z]
    for z, w, _, _, _, _, final, ar, width, *_ in cfg.get('angular', {}).get('dense', {}).get('auto', []):
        if ar:
            yield [1e7/(w-final), width, 0., z]
    for lower, upper, gl, gu, rate, charge, width in cfg.get('angular', {}).get('transitions', []):
        yield [1e7/(upper-lower), width, 0., charge]


def angular_limit(cfg, cells):
    opt = cfg['angular']
    if (not isinstance(opt, dict) or cfg['strength'] != 0 or type(opt.get('directions')) is not int
            or opt['directions'] not in (8, 24) or type(opt.get('parents')) is not int
            or not 0 <= opt['parents'] <= 1024 or type(opt.get('threshold')) not in (int, float)
            or not 0 < opt['threshold'] <= 1 or type(opt.get('scatter')) not in (int, float)
            or not 0 <= opt['scatter'] <= 1e8):
        raise ValueError('AMR требует сгущение 0, лимит 0–1024, порог (0, 1], 8 или 24 направления и рассеяние 0–10⁸ м²/кг.')
    transitions = opt.get('transitions')
    if not isinstance(transitions, list) or len(transitions)+len(cfg['lines']) > 4:
        raise ValueError('Допускается до четырёх линий вместе с переходами.')
    weights, pairs = {}, set()
    for row in transitions:
        if (not isinstance(row, list) or len(row) != 7 or
                any(type(x) not in (int, float) or not 0 <= x <= 1e15 for x in row)):
            raise ValueError('Переход требует два уровня в см⁻¹, два веса, A в с⁻¹, заряд и ширину в нм.')
        lo, hi, gl, gu, rate, z, width = row
        if (not 100 <= hi-lo <= 1e7 or hi > 1e8 or z not in (0, 1, 2, 3)
                or not rate > 0 or (z, lo, hi) in pairs):
            raise ValueError('Проверьте уровни, заряд, вероятность и повторы переходов.')
        pairs.add((z, lo, hi))
        for energy, g in ((lo, gl), (hi, gu)):
            if not 1 <= g <= 1000 or int(g) != g or weights.setdefault((z, energy), g) != g:
                raise ValueError('Вес одного уровня должен быть одинаковым целым числом от 1 до 1000.')
    if any((z, 0.) not in weights for z, _ in weights):
        raise ValueError('Для каждого заряда включите переход с основного уровня 0 см⁻¹.')
    depth = opt.get('depth', 1)
    g = opt.get('g', 0.)
    if type(depth) is not int or not 1 <= depth <= 3 or cells*8**depth > 1048576:
        raise ValueError('AMR допускает 1–3 уровня и до 1 048 576 элементов карты связности. Уменьшите глубину или базовую сетку.')
    if type(g) not in (int, float) or not -.95 <= g <= .95:
        raise ValueError('Средний косинус рассеяния g от −0,95 до 0,95.')
    if 'upsilon' in opt:
        connected = {(z, 0.) for z, _ in weights}
        for _ in transitions:
            for z, lo, hi in pairs:
                if (z, lo) in connected:
                    connected.add((z, hi))
        if set(weights) != connected:
            raise ValueError('Для каждого возбуждённого уровня нужна цепочка переходов к основному уровню.')
        values = opt['upsilon']
        if (not transitions or not isinstance(values, list) or len(values) != len(transitions)
                or any(type(x) not in (int, float) or not 0 <= x <= 1e4 for x in values)):
            raise ValueError('Для каждого перехода укажите одну эффективную силу столкновений от 0 до 10 000.')
        from continuum import validate
        validate(opt, weights)
        if len(list(spectral_rows(cfg))) > 4:
            raise ValueError('До четырёх линий вместе с сателлитами и переходами.')
        photo = opt.get('photo', [0., 0., 0.])
        if (type(opt.get('pump', False)) is not bool or not isinstance(photo, list) or len(photo) != 3 or
                any(type(x) not in (int, float) or not 0 <= x <= 1e-14 for x in photo)):
            raise ValueError('Проверьте накачку и три пороговых сечения фотоионизации от 0 до 10⁻¹⁴ м².')
        if 'rates' in opt:
            table = opt['rates']
            if not isinstance(table, list) or not 2 <= len(table) <= 64:
                raise ValueError('Для зависимости от температуры нужно от 2 до 64 строк.')
            previous = 0.
            for row in table:
                if (not isinstance(row, list) or len(row) != 1+2*len(values) or
                        any(type(x) not in (int, float) for x in row) or
                        not 1 <= row[0] <= 1e9 or not row[0] > previous or
                        any(not 0 <= x <= 1e4 for x in row[1:1+len(values)]) or
                        any(not 0 <= x <= 1e3 for x in row[1+len(values):])):
                    raise ValueError('Таблица CR требует возрастания T (1–10⁹ К), всех Υ (0–10⁴), затем ширин Штарка (0–1000 нм).')
                previous = row[0]
    elif any(key in opt for key in ('rates', 'photo', 'pump', 'ipd', 'capture', 'excited', 'dense')):
        raise ValueError('Для фотопроцессов и таблицы коэффициентов включите неравновесные уровни.')
    return cells+7*min(opt['parents'], cells*((8**depth-1)//7))


def bins(config, nr, thresholds=None):
    cfg = config['spatial']
    if (not isinstance(cfg, dict) or type(cfg.get('strength')) not in (float, int)
            or not 0 <= cfg['strength'] <= 4 or type(cfg.get('interval')) is not int
            or not 4 <= cfg['interval'] <= 200):
        raise ValueError('Сгущение от 0 до 4, интервал от 4 до 200 активных шагов.')
    lines = cfg.get('lines')
    if not isinstance(lines, list) or len(lines) > 4:
        raise ValueError('Допускается до четырёх спектральных линий.')
    edges = list(np.array(config['bands'])[:-1, 0])
    cells = config['nz']*nr
    if 'angular' in cfg:
        leaves = angular_limit(cfg, cells)
        if thresholds is not None:
            from continuum import edges as photo_edges
            edges.extend(photo_edges(cfg['angular'], thresholds))
    for row in spectral_rows(cfg):
        if (not isinstance(row, list) or len(row) != 4 or any(type(v) not in (float, int) for v in row)
                or not 1 <= row[0] <= 1e5 or not 1e-5 <= row[1] <= row[0]/64
                or not 0 <= row[2] <= 1e10 or row[3] not in (0, 1, 2, 3)):
            raise ValueError('Строка линии требует λ в нм, ширину Лоренца в нм, интеграл поглощения и заряд 0–3.')
        edges.extend(row[0]+row[1]*np.r_[-OFFSETS, OFFSETS])
    edges = np.unique(edges)
    if np.any(np.diff(edges) < 1.e-9):
        raise ValueError('Границы спектральных интервалов слишком близки.')
    if (len(edges)+1)*config['nz']*nr > MAX_SAMPLES:
        raise ValueError('Свыше 450 000 пар ячейка–спектральный интервал. Уменьшите сетку или число линий.')
    if 'angular' in cfg and (leaves > 8192 or
            leaves*(len(edges)+1)*cfg['angular']['directions'] > 1200000):
        raise ValueError('Для AMR до 8192 листьев и 1 200 000 комбинаций листа, направления и интервала. Уменьшите сетку, число линий или лимит деления.')
    return np.r_[edges, 0.]


def line_profile(offsets, widths, wavelength, fwhm, atom, temperature, gpu=None):
    """Normalized bin densities per nm. Thermal Doppler sigma and Lorentz HWHM."""
    sigma = wavelength*np.sqrt(k*np.maximum(temperature, 0.)/atom)/c
    if gpu:
        from profile_gpu import profile
        return profile(gpu, offsets, widths, sigma, fwhm)
    phi = voigt_profile(offsets[:, None], sigma, fwhm/2)
    return phi/np.sum(phi*widths[:, None], axis=0)


def axial(alpha, source, emission, eps, present, width, axis):
    """Opposed streams in one coordinate direction, z bottom first."""
    dim = 3-axis
    s = np.moveaxis(source, dim, 0)
    absorb = -np.expm1(-np.moveaxis(alpha, dim, 0)*width[:, None, None, None])
    power = np.empty_like(s)
    flux = np.zeros_like(s[0])
    for j in reversed(range(len(width))):
        power[j] = (flux-s[j])*absorb[j]
        flux -= power[j]
    returned = None
    if axis == 2:
        returned = eps[:, None, None]*flux
        leak = flux*(1.-present)
        flux = emission+(1.-eps[:, None, None])*flux*present
    else:
        leak = flux
        flux = np.zeros_like(flux)
    for j in range(len(width)):
        q = (flux-s[j])*absorb[j]
        power[j] += q
        flux -= q
    return np.moveaxis(power, 0, dim), leak+flux, returned


def transfer(grid, alpha, source, emission, eps, present, gpu):
    """All incoming fluxes relative to ambient. Returns axis leaks in joules."""
    nz, ny, nx = grid.shape
    dx, dy, dz = grid.width
    nb, nv = alpha.shape
    faces = [np.outer(dz, dy), np.outer(dz, dx), np.outer(dy, dx)]
    leaks = np.zeros((3, nb))
    gas = np.zeros((nb, nz, ny, nx))
    if gpu:
        sizes = [a.size for a in faces]
        total = sum(sizes)*nb
        result = gpu.run('rays3', total, [nx, nz, nb],
                         [dx, dy, dz, eps, present, emission, alpha, source], 3*nb*nv+total*2)
        power = result[:3*nb*nv].reshape(3, *gas.shape)
        exits, refund = result[3*nb*nv:].reshape(2, nb, -1)
        out = np.split(exits, np.cumsum(sizes[:-1]), axis=1)
        returned = refund[:, -nx*ny:]
    for axis, width in enumerate(grid.width):
        if gpu:
            q, loss = power[axis], out[axis]
        else:
            q, loss, back = axial(alpha.reshape(gas.shape), source.reshape(gas.shape),
                                  emission.reshape(nb, ny, nx), eps, present.reshape(ny, nx), width, axis)
            if back is not None:
                returned = back.reshape(nb, -1)
        leaks[axis] = np.sum(loss.reshape(nb, -1)*faces[axis].ravel(), axis=1)
        # Convert each face flux to energy per horizontal area of a cell.
        if axis == 0:
            gas += q*(dz[:, None, None]/dx[None, None, :])
        elif axis == 1:
            gas += q*(dz[:, None, None]/dy[None, :, None])
        else:
            gas += q
    return gas.reshape(nb, nv), returned, leaks


class SpatialSpectrum(Spectrum):
    def __init__(self, cfg, grid, ambient, gpu, thresholds=None):
        self.grid = grid
        nr = grid.shape[1]*grid.shape[2]
        edge = bins(cfg, nr, thresholds)
        self.bands = np.array(cfg['bands'], dtype=float)
        self.group = np.searchsorted(self.bands[:-1, 0], edge)
        self.group[-1] = len(self.bands)-1
        super().__init__(np.column_stack((edge, self.bands[self.group, 1:])),
                         cfg['nz'], nr, ambient, grid.area, gpu)
        self.leaks = np.zeros((3, len(edge)))
        self.lines = []
        lower = np.r_[0., edge[:-1]]
        for lam, width, strength, charge in spectral_rows(cfg['spatial']):
            center = .5*(lower+edge)
            ids = np.flatnonzero((abs(center-lam) < 32*width) & (edge > 0))
            self.lines.append((ids, lam, width, strength, int(charge), center[ids]-lam, (edge-lower)[ids]))

    def exchange(self, plume, t, available, dt, present):
        grid = self.grid
        actual = self.source(t, dt)*self.eps[:, None]*present
        required = actual.sum(axis=0)
        self.limited += int(np.count_nonzero(required > available))
        actual *= np.minimum(1., available/np.maximum(required, 1e-300))
        emission = grid.surface(actual)
        cover = np.clip(grid.surface(present.astype(float)), 0., 1.)
        source = self.source(plume.heavy, dt)
        alpha = self.opacity[:, None]*(plume.mass/grid.length)
        for ids, lam, width, strength, charge, offsets, widths in self.lines:
            if strength and plume.pop[:, charge].any():
                phi = line_profile(offsets, widths, lam, width, plume.atom, plume.heavy, self.gpu)
                alpha[ids] += strength*phi*(plume.pop[:, charge]*plume.atom/grid.length)
        # Normalize the six fluxes to the optically thin 4*pi emissivity.
        alpha *= 2/3
        required = 6*grid.length*np.sum(source*alpha, axis=0)
        self.limited += int(np.count_nonzero(required > .25*plume.eh))
        source *= np.minimum(1., .25*plume.eh/np.maximum(required, 1e-300))
        gas, refund, leaks = transfer(grid, alpha, source, emission, self.eps, cover, self.gpu)
        returned = grid.surface(refund, reverse=True)*present
        self.leaks += leaks
        self.totals += np.array([actual.sum(axis=1)*self.area, returned.sum(axis=1)*self.area,
                                 np.sum(gas*plume.area, axis=1), leaks.sum(axis=0)])
        return ((returned-actual).sum(axis=0), gas.sum(axis=0), leaks.sum(axis=0)/self.area,
                returned.sum(axis=0), actual.sum(axis=0))

    def result(self):
        out = np.zeros((len(self.bands), 4))
        np.add.at(out, self.group, self.totals.T)
        error = self.totals[0]-self.totals[1]-self.totals[2]-self.totals[3]
        residual = abs(error).sum()/max(np.abs(self.totals).sum(), 1e-300)
        if not np.isfinite(residual) or residual > 1e-7:
            raise ArithmeticError('Нарушен баланс пространственного излучения.')
        profiles = []
        for ids, lam, width, strength, charge, offsets, widths in self.lines:
            samples = np.column_stack((lam+offsets, widths, self.totals[:, ids].T*1e12/widths[:, None]))
            profiles.append(dict(center_nm=lam, fwhm_nm=width, charge=charge, strength=strength,
                                 samples=samples.tolist()))
        return dict(bands=np.column_stack((self.bands, out*1e6)).tolist(), limited=self.limited,
                    lines=profiles, bins=len(self.edge), leakage_uJ=(self.leaks.sum(axis=1)*1e6).tolist(),
                    error=float(residual))
