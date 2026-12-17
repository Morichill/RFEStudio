"""Axisymmetric finite-volume energy tally shared by photon transport and TMM."""
import math
import numpy as np
from scipy.special import gammaincinv
import laser
from laser import _num


class Grid:
    """Trace in nm. Pass integrated energy (J) to both SI heat solvers."""

    def __init__(self, spec, options, beam):
        self.options, self.beam = options, beam
        self.cfg = cfg = options['laser']
        self.thermal = options.get('thermal', 'none')
        if self.thermal not in ('none', 'single', 'two'):
            raise ValueError('Выберите тепловую модель.')
        self.mesh = int(_num(cfg.get('mesh', 1), 'Сетка', 1, 2))
        if self.mesh != cfg.get('mesh', 1):
            raise ValueError('Сетка должна быть базовой или сгущённой.')
        self.layers = spec['layers']
        self.w = beam['beam']['radius_um']*1000
        self.profile = cfg.get('profile', 'gaussian')
        self.nr, self.nz = 24*self.mesh, 16*self.mesh
        radius = _num(options.get('mapRadius', 3), 'Радиус карты в долях w', .25, 20)
        self.r = np.linspace(0., self.w*radius, self.nr+1)
        self.grids = []
        for layer in self.layers:
            d = _num(layer['thickness'], 'Толщина, нм', .001, 1e10)
            # Symmetric grading near the two optical interfaces.
            depth = 4*math.pi*layer['nk'][0][1]*d/cfg['wavelength']
            power = min(12., math.log1p(depth))
            u = np.linspace(0., 1., self.nz//2+1)
            left = .5*d*(np.expm1(power*u)/math.expm1(power) if power else u)
            self.grids.append(np.r_[left, d-left[-2::-1]])
        self.z = np.r_[0., np.cumsum(np.concatenate([np.diff(g) for g in self.grids]))]
        if np.any(np.diff(self.z) <= 0):
            raise ValueError('Слишком большой контраст масштабов на карте.')
        self.counts = np.zeros((self.nr, len(self.z)-1), dtype=np.int64)
        self.outside = np.zeros(len(self.layers), dtype=np.int64)

    def launch(self, rng, n):
        u = rng.draw(n)
        if self.profile == 'gaussian':
            radius = np.sqrt(-.5*np.log1p(-u))
        elif self.profile == 'flat':
            radius = np.sqrt(u)
        elif self.profile == 'ring':
            radius = np.sqrt(gammaincinv(2., u)/2)
        elif self.profile == 'super':
            radius = (gammaincinv(.25, u)/2)**.125
        else:  # truncated inverse Gaussian
            lo, hi = np.zeros(n), np.ones(n)
            target = u*laser._encircled(1., self.profile)
            for _ in range(42):
                mid = (lo+hi)*.5
                smaller = laser._encircled(mid, self.profile) < target
                lo, hi = np.where(smaller, mid, lo), np.where(smaller, hi, mid)
            radius = (lo+hi)*.5
        phi = 2*np.pi*rng.draw(n)
        return self.w*radius*np.cos(phi), self.w*radius*np.sin(phi), np.zeros(n)

    def deposit(self, layer, r, z):
        i = np.searchsorted(self.r, r, side='right')-1
        # Do not let roundoff place a collision in a neighbouring material.
        j = np.clip(np.searchsorted(self.z, z, side='right')-1,
                    layer*self.nz, (layer+1)*self.nz-1)
        inside = i < self.nr
        np.add.at(self.counts, (i[inside], j[inside]), 1)
        np.add.at(self.outside, layer[~inside], 1)

    def finish(self, result, energy, outside, report, monte=False):
        dz = np.diff(self.z*1e-9)
        if np.any(dz <= 0):
            raise ValueError('Контраст толщин превышает точность сетки.')
        volume = np.pi*np.diff((self.r*1e-9)**2)[:, None]*dz
        contained, lost = float(energy.sum()), float(outside.sum())
        expected = result['A']*self.beam['beam']['energy_uJ']*1e-6
        if not math.isclose(contained+lost, expected, rel_tol=1e-10, abs_tol=1e-32):
            raise ArithmeticError('Интеграл карты расходится с полным поглощением.')
        grid = dict(r_um=(self.r/1000).tolist(), z_nm=self.z.tolist(),
                    density_J_m3=(energy/volume).tolist(), inside_uJ=contained*1e6,
                    outside_uJ=lost*1e6, outside_layers_uJ=(outside*1e6).tolist(),
                    cells_per_layer=self.nz, beam_radius_um=self.w/1000)
        result['map'] = grid
        warnings = result['warnings']
        if lost > 1e-8*expected:
            warnings.append('Вне карты есть поглощение. В нагрев входит только энергия внутри карты. Увеличьте радиус.')
        if monte:
            grid['counts'] = self.counts.tolist()
            if np.any((self.counts > 0) & (self.counts < 20)):
                warnings.append('Есть ячейки с менее чем 20 поглощениями. Сравните карты и пики на независимых сериях.')
        if self.thermal == 'none':
            return
        if monte and not contained:
            warnings.append('На карте нет поглощённых пакетов. Нагрев не вычислен.')
            return
        cfg = self.cfg
        ambient = _num(cfg.get('ambient', 300), 'Начальная температура, К', .01, 1e5)
        rear = cfg.get('rear', 'insulated')
        if rear not in ('insulated', 'fixed'):
            raise ValueError('Проверьте тыльную границу.')
        cool = _num(cfg.get('cool', 0), 'Остывание, нс', 0, 1e13)*1e-9
        tau = cfg['duration']*1e-9
        gaussian = cfg.get('mode') != 'cw' and cfg.get('temporal', 'gaussian') == 'gaussian'
        times, weights = laser._time_steps(tau, gaussian, cool, self.mesh)
        if np.any(np.diff(times) <= 0):
            raise ValueError('Разрыв масштабов времени слишком велик.')
        if 2*sum(l['nk'][0][0]*l['thickness'] for l in self.layers)*1e-9/299792458 > tau/10:
            warnings.append('Задержка света в образце может быть существенной. Источник считается мгновенным по глубине.')
        def progress(p, label):
            report(55+.45*p, label)
        ids = np.repeat(np.arange(len(self.layers)), self.nz)
        if self.thermal == 'two':
            warnings[:] = [w for w in warnings if 'Однотемпературная модель' not in w]
            import two_temperature as tt
            props = tt.parameters(self.options, ids)
            curves = tt.ElectronEnergy(self.options['ttm'], ids, ambient)
            minimum = props[0].copy()
            for _, mask, _, values, _, _ in curves.curves:
                minimum[mask] = values.min()
            diffusivity = max(float((props[3]/minimum).max()), float((props[4]/props[1]).max()))
        else:
            materials = self.options.get('physics', [])
            if len(materials) != len(self.layers) or not all(isinstance(m, dict) for m in materials):
                raise ValueError('Назначьте теплофизические свойства всем слоям на вкладке «Лазер».')
            cap = np.array([_num(m.get('rho'), 'ρ', 1e-10, 1e7)*_num(m.get('cp'), 'cp', 1e-6, 1e10)
                            for m in materials])[ids]
            k = np.array([_num(m.get('kappa'), 'κ', 1e-10, 1e8) for m in materials])[ids]
            diffusivity = float((k/cap).max())
        # Extend the heat domain, but never redistribute out-of-map absorption.
        edges = list(self.r*1e-9)
        stop = edges[-1]+6*math.sqrt(diffusivity*times[-1])
        step = edges[1]
        while edges[-1] < stop:
            edges.append(edges[-1]+step)
            step *= 1+.35/self.mesh
            if len(edges) > 192:
                raise ValueError('Слишком большая область диффузии. Проверьте время и теплопроводность.')
        edges = np.array(edges)
        area = np.pi*np.diff(edges**2)
        radial = (.5*(edges[1:]+edges[:-1]), area, edges, None)
        source = np.pad(energy, ((0, len(area)-self.nr), (0, 0)))
        if self.thermal == 'two':
            result['heat'] = tt.solve(radial, dz, props, source, times, weights, ambient, rear,
                                      self.options, progress, warnings)
        else:
            heat, _, _ = laser._diffuse(dz, cap, k, None, times, weights, rear, radial, ids,
                                         len(self.layers), ambient, progress, source)
            result['heat'] = dict(heat, model='single')


def coherent(spec, options, report):
    cfg = options['laser']
    layers = spec['layers']
    if any(l['shape'] != 'film' or l.get('incoherent') for l in layers):
        raise ValueError('Для TMM выберите плоские слои без усреднения фазы.')
    beam = laser._beam(cfg)
    grid = Grid(spec, dict(options, thermal='two'), beam)
    nks = [l['nk'][0] for l in layers]
    lengths = [l['thickness']*1e-9 for l in layers]
    r, t, absorption, axial = laser._optical(nks, lengths, cfg['wavelength']*1e-9,
                                              [g*1e-9 for g in grid.grids])
    fraction = laser._encircled(grid.r/grid.w, grid.profile)/laser._encircled(10., grid.profile)
    energy = beam['beam']['energy_uJ']*1e-6
    source = (energy*np.maximum(0., np.diff(fraction)))[:, None]*axial
    outside = energy*max(0., 1-fraction[-1])*np.asarray(absorption)
    result = dict(R=r, T=t, A=sum(absorption), energy_uJ=energy*1e6,
                  layer_A=absorption, warnings=beam['warnings'])
    report(55, 'Когерентное поглощение')
    grid.finish(result, source, outside, report)
    return result
