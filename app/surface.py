"""Optional surface processes for processing.solve. SI internally, areal inventories."""
import math

import numpy as np

from laser import _num


def parameters(options, layers):
    cfg = options.get('effects', {})
    limits = {
        'flow': [('eta', 1e-7, 1e6), ('gamma', 0, 100), ('slope', -.1, .1)],
        'spall': [('sound', 1, 1e5), ('gruneisen', 0, 20), ('strength_MPa', 1e-6, 1e6)],
        'plasma': [('opacity', 0, 1e10), ('lifetime_ns', 1e-6, 1e12)]}
    if not isinstance(cfg, dict) or cfg.keys()-limits.keys():
        raise ValueError('Проверьте выбор механизмов абляции.')
    extended = {
        'flow': ('ns', [('recoil', 0, 1e5)]),
        'plasma': ('lte', [('mass_u', 1, 500), ('ion_eV', .1, 100),
                           ('collision_Hz', 1e6, 1e18), ('length_nm', .1, 1e7),
                           ('heat_fraction', 0, 1)])}

    modes = {
        'sph': ('flow', [('spacing_nm', 1e-2, 1e6), ('sph_sound', 10, 1e5),
                         ('span_ns', 1e-6, 1e6), ('cs', 0, .4), ('lift', 0, 1e4),
                         ('spot_um', 1e-5, 1e5), ('offset_um', -1e5, 1e5)]),
        'kinetic': ('plasma', [('second_eV', .1, 1e3), ('third_eV', .1, 1e3),
                               ('impact', 0, 1e-10), ('recombine', 0, 1e-10),
                               ('exchange_ps', 1e-4, 1e9), ('seed_pct', 0, 100)])}

    def checked(fields, schema):
        return {name: _num(fields.get(name), name, lo, hi) for name, lo, hi in schema}

    result = {}
    for key, fields in cfg.items():
        if not isinstance(fields, dict):
            raise ValueError('Заполните коэффициенты абляции.')
        if key == 'spall' and ('layers' in fields or 'repeat' in fields):
            rows = fields.get('layers', [fields])
            if not isinstance(rows, list) or len(rows) != layers or not all(isinstance(r, dict) for r in rows):
                raise ValueError('Нужны акустические параметры каждого слоя.')
            bond = [('bond_MPa', 1e-6, 1e6)]
            result[key] = dict(layers=[checked(row, limits[key]+(bond if i else []))
                                       for i, row in enumerate(rows)])
            if 'repeat' in fields:
                repeat = fields['repeat']
                if not isinstance(repeat, dict) or type(repeat.get('limit')) is not int:
                    raise ValueError('Задайте целый предел числа отколов.')
                result[key]['repeat'] = checked(repeat, [('limit', 2, 32), ('delay_ps', 0, 1e9)])
            continue
        if key == 'spall' and layers != 1:
            raise ValueError('Укажите параметры откола по слоям и прочность каждой границы.')
        result[key] = checked(fields, limits[key])
        if 'model' in fields:
            model = fields['model']
            if not isinstance(model, str) or key not in extended:
                raise ValueError('Неизвестная модель поверхности.')
            if model in modes and modes[model][0] == key:
                schema = modes[model][1]
                if model == 'sph' and 'coupled' in options:
                    schema = [r for r in schema if r[0] not in ('span_ns', 'spot_um', 'lift')]
                result[key].update(checked(fields, schema))
            elif model != extended[key][0]:
                raise ValueError('Неизвестная модель поверхности.')
            result[key].update(checked(fields, extended[key][1]), model=model)
            if model == 'kinetic' and not fields['ion_eV'] < fields['second_eV'] < fields['third_eV']:
                raise ValueError('Энергии ионизации должны возрастать от первой к третьей.')
    return result


def flux(height, film, temperature, dr, eta, gamma, slope):
    """Outward volume rate per unit circumference, m²/s. Pinned dry edges."""
    r = np.arange(len(film)+1)*dr
    curvature = np.diff(r*np.r_[0., np.diff(height)/dr, 0.])/(dr*(r[1:]-dr/2))
    h = np.minimum(film[1:], film[:-1])
    return (h**2*slope*np.diff(temperature)/2 +
            h**3*gamma*np.diff(curvature)/3)/(eta*dr)


def move(fields, wet, front, film, area, volume):
    """Transfer an upwind mixture between annuli without splitting a column."""
    edge = np.arange(len(volume))
    src = edge+(volume < 0)
    dst = edge+(volume > 0)
    frac = np.abs(volume)/(area[src]*np.where(film[src] > 0, film[src], 1.))
    out = np.bincount(src, frac, minlength=len(area))
    for field in fields:
        inventory = wet*field
        incoming = inventory.sum(axis=1)[src]*frac*area[src]/area[dst]
        field -= inventory*out[:, None]
        np.add.at(field, (dst, front[dst]), incoming)


def advect(cfg, fields, rho, nz, temp, liquid, radii, area, dt, budget):
    """Explicit capillary subcycling with frozen surface temperature."""
    mass = fields[0]
    row = np.arange(len(area))
    front = np.argmax(mass > 0, axis=1)
    exposed = front//nz
    # Stop at the first solid/mushy cell or change of material.
    wet = (mass > 0) & (liquid >= 1-1e-12) & (np.arange(len(rho))//nz == exposed[:, None])
    wet &= np.logical_and.accumulate(wet | (mass == 0), axis=1)
    mobile = wet.any(axis=1)
    if not np.any(mobile[1:] & mobile[:-1]):
        return 0, False
    surface = temp[row, front]
    dr = radii[1]
    steps = 0
    steep = False
    while dt > 0:
        width = mass/rho
        film = (wet*width).sum(axis=1)
        height = width.sum(axis=1)
        q = flux(height, film, surface, dr, **cfg)
        q[np.diff(exposed) != 0] = 0.
        rate = 2*np.pi*radii[1:-1]*q
        if not np.any(rate):
            break
        steep |= bool(np.max(np.abs(np.diff(height))) > .2*dr or film.max() > .2*radii[-1]/4)
        outgoing = np.r_[np.maximum(rate, 0.), 0.] + np.r_[0., np.maximum(-rate, 0.)]
        active = outgoing > 0
        step = min(dt, .2*np.min(area[active]*film[active]/outgoing[active]))
        if cfg['gamma']:
            step = min(step, .1*cfg['eta']*dr**4/(cfg['gamma']*film.max()**3))
        steps += 1
        if steps > budget or not step > 0:
            raise ValueError('Слишком мелкий шаг течения. Проверьте вязкость, радиус и время остывания.')
        move(fields, wet, front, film, area, rate*step)
        dt -= step
    return steps, steep


class Release:
    """Pressure characteristics on the reference mesh. Compression positive."""
    def __init__(self, cfg, shape, dz):
        self.forward, self.backward, self.peak = [np.zeros(shape) for _ in range(3)]
        self.frequency = cfg['sound']/dz
        self.source = cfg['gruneisen']/(2*dz)
        self.threshold = cfg['strength_MPa']*1e6
        self.cut = np.zeros(shape[0], dtype=bool)

    def advance(self, heat, dt, mass, liquid):
        # Symmetric half-source, upwind transport and stress-free reflection.
        c = dt*self.frequency
        if c > 1+1e-10:
            raise ArithmeticError('Превышен акустический шаг.')
        c = min(c, 1.)
        active = (mass > 0) & ~self.cut[:, None]
        half = .5*self.source*heat
        a = (self.forward+half)*active
        b = (self.backward+half)*active
        front = np.argmax(active, axis=1)
        ix = np.arange(len(mass)), front
        right = np.zeros_like(a)
        right[:, 1:] = a[:, :-1]
        right[ix] = -b[ix]
        left = np.zeros_like(b)
        left[:, :-1] = b[:, 1:]
        self.forward = ((1-c)*a+c*right+half)*active
        self.backward = ((1-c)*b+c*left+half)*active
        tension = -self.forward-self.backward
        self.peak = np.maximum(self.peak, tension)
        # Both faces of a potential cut must be in intact solid.
        solid = active & (liquid == 0)
        eligible = solid[:, 1:] & solid[:, :-1] & (tension[:, 1:] >= self.threshold)
        hit = eligible.any(axis=1)
        self.cut |= hit
        plane = eligible.argmax(axis=1)+1
        return hit[:, None] & (np.arange(mass.shape[1]) < plane[:, None])


class Surface:
    def __init__(self, cfg, mass, rho, dz, nz, radii, area, wavelength=532.):
        self.cfg, self.rho, self.nz = cfg, rho, nz
        self.radii, self.area = radii, area
        self.wave = self.stack = self.melt = self.plume = self.spray = None
        if 'layers' in cfg.get('spall', {}):
            from stackwave import StackRelease
            self.wave = self.stack = StackRelease(cfg['spall']['layers'], mass.shape, dz, rho, nz, cfg['spall'].get('repeat'))
        elif 'spall' in cfg:
            self.wave = Release(cfg['spall'], mass.shape, dz[0])
        if cfg.get('flow', {}).get('model') in ('ns', 'sph'):
            from melt import Melt
            self.melt = Melt(cfg['flow'], mass.shape, rho, dz, nz, radii, area)
            if cfg['flow']['model'] == 'sph':
                from spray import Spray
                self.spray = Spray(cfg['flow'], rho, dz, nz, radii, area)
        if cfg.get('plasma', {}).get('model') == 'kinetic':
            from kinetics import KineticPlume
            self.plume = KineticPlume(cfg['plasma'], len(mass), wavelength, area)
        elif cfg.get('plasma', {}).get('model') == 'lte':
            from plume import Plume
            self.plume = Plume(cfg['plasma'], len(mass), wavelength)
        self.plasma = cfg.get('plasma')
        (self.column, self.screened, self.vapor, self.fragments, self.fragment_heat,
         self.recession, self.cut_depth, self.tau_max) = np.zeros((8, len(mass)))
        self.flow_steps, self.steep = 0, False

    def illuminate(self, incident, dt):
        if not self.plasma:
            return incident
        if self.plume:
            light, tau = self.plume.optics(incident, dt)
            self.tau_max = np.maximum(self.tau_max, tau)
            self.screened = self.plume.absorbed+self.plume.reflected
            return light
        tau = self.column*self.plasma['opacity']
        self.tau_max = np.maximum(self.tau_max, tau)
        self.screened += dt*incident*(-np.expm1(-tau))
        return incident*np.exp(-tau)

    def step(self, before, fields, temp, liquid, heat, dt, acoustic, carried=None):
        mass, energy, carriers, pairs = fields
        dm = before-mass
        vapor = dm.sum(axis=1)
        self.vapor += vapor
        self.recession += (dm/self.rho).sum(axis=1)
        if self.plume:
            self.plume.step(vapor, carried, dt)
        elif self.plasma:
            # Constant evaporation rate over the interval, exact linear decay.
            x = dt/(self.plasma['lifetime_ns']*1e-9)
            self.column *= math.exp(-x)
            self.column += vapor*(-math.expm1(-x)/x)
        if acoustic:
            cap = self.wave.advance(heat, dt, mass, liquid)
            if cap.any():
                self.fragments += (mass*cap).sum(axis=1)
                self.cut_depth += (mass*cap/self.rho).sum(axis=1)
                self.fragment_heat += ((energy+carriers)*cap).sum(axis=1)
                for field in fields:
                    field[cap] = 0.
        if self.melt:
            load = vapor*self.cfg['flow']['recoil']/dt
            if self.plume:
                load += self.plume.pressure
            self.melt.advance(fields, liquid, temp, load, dt)
            self.flow_steps = self.melt.steps
            if self.spray:
                self.spray.observe(dt, mass, liquid, self.melt.velocity)
        elif 'flow' in self.cfg and liquid.any():
            steps, steep = advect(self.cfg['flow'], fields, self.rho, self.nz, temp, liquid,
                                  self.radii, self.area, dt, 48000-self.flow_steps)
            self.flow_steps += steps
            self.steep |= steep

    def sample(self, time):
        if self.melt:
            self.melt.sample(time)
        if self.plume:
            self.plume.sample(time)

    def summary(self, grid, depth, fluence, initial, mass, warnings):
        tension = np.zeros_like(depth)
        if self.wave:
            grid['tension_MPa'] = (self.wave.peak*1e-6).tolist()
            tension = self.wave.peak.max(axis=1)*1e-6
        if self.steep:
            warnings.append('Крутой склон или толстый расплав. Приближение тонкой плёнки может быть неточным.')
        moved = self.recession+self.cut_depth-depth if 'flow' in self.cfg else np.zeros_like(depth)
        blocked = np.divide(self.screened, fluence, out=np.zeros_like(depth), where=fluence > 0)
        residual = (initial-mass).sum(axis=1)-self.vapor-self.fragments
        error = abs(self.area@residual)/(self.area.sum()*initial.sum())
        if not np.isfinite(error) or error > 1e-9:
            raise ArithmeticError('Нарушен баланс массы. Проверьте шаг течения.')
        details = {}
        if self.stack:
            details['stack'] = self.stack.results(self.area)
            if self.stack.repeat and self.stack.cut.any():
                warnings.append('Достигнут предел повторных отколов. Сравните с увеличенным пределом.')
        if self.melt:
            details['melt'] = self.melt.results(grid, warnings)
        if self.plume:
            details['plume'] = self.plume.results(self.area)
            if self.plume.underresolved:
                warnings.append('Факел расширяется более чем на 25 % за шаг. Проверьте результат на мелкой сетке.')
            if 'kinetic' in details['plume']:
                if self.plume.limited:
                    warnings.append('Запас электронной энергии ограничил скорость ионизации. Проверьте шаг.')
                if self.plume.stiff:
                    warnings.append('Время реакции короче шага. Сравните зарядовые состояния на мелкой сетке.')
                if self.plume.max_z.max() > 2.7:
                    warnings.append('Средний заряд близок к верхней границе +3.')
            elif self.plume.peaks[2].max() > 90:
                warnings.append('Ионизация выше 90 %. Проверьте вклад многократной ионизации.')
        return dict(enabled=list(self.cfg), **details, mass_error=float(error),
                    vapor_pg=float(self.area@self.vapor*1e15),
                    spall_pg=float(self.area@self.fragments*1e15),
                    fragment_uJ=float(self.area@self.fragment_heat*1e6),
                    screened_uJ=float(self.area@self.screened*1e6),
                    rim_nm=float(max(0., -depth.min())*1e9),
                    displaced_um3=float(self.area@np.maximum(moved, 0.)*1e18),
                    excavated_um3=float(self.area@np.maximum(depth, 0.)*1e18),
                    flow_steps=self.flow_steps, tension_MPa=float(tension.max()),
                    tau_max=float(self.tau_max.max())), np.column_stack((
                        self.recession*1e9, self.cut_depth*1e9, moved*1e9, tension, blocked*100))
