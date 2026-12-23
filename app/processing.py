"""Single-pass nonlinear optics and axial enthalpy columns in SI units."""
import math
import numpy as np

import surface
from laser import _beam, _encircled, _num, _time_steps, _HC

MAX_STEPS = 24000
MAX_LAYERS = 12


def transport(incident, thickness, alpha, beta):
    """Exact piecewise solution of dI/dz = -alpha I - beta I² at frozen rates."""
    optical = alpha*thickness
    path = np.divide(-np.expm1(-optical), alpha, out=thickness.copy(), where=alpha > 0)
    trans = np.exp(-np.cumsum(optical, axis=1))
    before = np.column_stack((np.ones(len(incident)), trans[:, :-1]))
    linear = incident[:, None]*before
    denom = 1+np.cumsum(beta*path*linear, axis=1)
    start = linear/np.column_stack((np.ones(len(incident)), denom[:, :-1]))
    # Loss = Iin - Iout. Use expm1 for optically thin cells.
    x = beta*path*start
    loss = start*(-np.expm1(-optical)+x)/(1+x)
    ratio = np.divide(np.log1p(x), x, out=np.ones_like(x), where=x > 0)
    one = np.minimum(loss, alpha*path*start*ratio)
    return incident*trans[:, -1]/denom[:, -1], one, loss-one


def phase(h, ambient, cp, tm, fusion):
    """Invert specific enthalpy (J/kg), with an isothermal latent plateau."""
    liquid = np.clip((h-cp*(tm-ambient))/fusion, 0., 1.)
    return ambient+(h-fusion*liquid)/cp, liquid


def freeze(previous, liquid, grown, dt, tau):
    """Recrystallized fraction of material that has passed through the melt."""
    available = np.maximum(0., previous-liquid)
    grown = np.minimum(grown, available)
    return grown+(available-grown)*(-np.expm1(-dt/tau))


def optical_table(text, wavelength):
    if not text:
        return None
    try:
        data = np.asarray([[float(x) for x in line.split()] for line in text.splitlines() if line.strip()])
        w, t, n, k = data.T
        if (not 2 <= len(t) <= 500 or not np.isfinite(data).all() or np.any(w != wavelength)
                or np.any(np.diff(t) <= 0) or t[0] <= 0 or np.min(n) <= 0 or np.min(k) < 0
                or np.max(n) > 100 or np.max(k) > 100):
            raise ValueError
        return t, n, k
    except (AttributeError, ValueError, TypeError):
        raise ValueError('Таблица требует 2–500 строк «λ T n k» при текущей λ и возрастающей T.') from None


def coefficients(layers, options, nz, ambient, wavelength):
    rows = options.get('process', [])
    if len(rows) != len(layers) or not all(isinstance(x, dict) for x in rows):
        raise ValueError('Заполните параметры каждого слоя.')
    def field(name, lo, hi):
        return np.repeat([_num(row.get(name), name, lo, hi) for row in rows], nz)
    props = {key: field(key, lo, hi) for key, lo, hi in (
        ('rho', 1, 1e6), ('cp', 1, 1e7), ('ks', 0, 1e6), ('kl', 0, 1e6),
        ('tm', ambient+1e-5, 1e5), ('tb', ambient+1e-5, 1e6),
        ('fusion', 1, 1e10), ('vapor', 1, 1e11), ('crystal_ns', 1e-6, 1e12),
        ('beta', 0, 1.), ('sigma', 0, 1e-8), ('isat', 0, 1e35),
        ('carrier_ns', 1e-6, 1e12), ('stored', 0, 1), ('dn', -1, 1), ('dk', -1, 1))}
    if np.any(props['tb'] <= props['tm']):
        raise ValueError('Температура кипения должна превышать температуру плавления.')
    props['n'], props['k'] = np.repeat(np.array([l['nk'][0] for l in layers]).T, nz, axis=1)
    props['tables'] = [optical_table(row.get('table'), wavelength) for row in rows]
    return props


def indices(temp, ambient, props, nz, clipped):
    n = props['n']+props['dn']*(temp-ambient)
    k = props['k']+props['dk']*(temp-ambient)
    for j, table in enumerate(props['tables']):
        if table is None:
            continue
        col = slice(j*nz, (j+1)*nz)
        t, nr, ki = table
        vals = temp[:, col]
        if vals.min() < t[0] or vals.max() > t[-1]:
            clipped.add(j+1)
        n[:, col] = np.interp(vals, t, nr)
        k[:, col] = np.interp(vals, t, ki)
    if not (np.all((n > 0) & (n <= 100)) and np.all((k >= 0) & (k <= 100))):
        raise ValueError('Проверьте n(T) и k(T). Нужны 0 < n ≤ 100 и 0 ≤ k ≤ 100.')
    return n, k


def exchange(temp, liquid, width, mass, props, dt, ambient, fixed):
    """Conservative axial fluxes. Cap pairwise transfer at a subcell surface."""
    conductivity = props['ks']+(props['kl']-props['ks'])*liquid
    capacity = mass*props['cp']
    with np.errstate(divide='ignore', invalid='ignore'):
        resistance = np.where((conductivity > 0) & (width > 0), .5*width/conductivity, np.inf)
        link = dt/(resistance[:, 1:]+resistance[:, :-1])
    limit = .45*np.minimum(capacity[:, 1:], capacity[:, :-1])
    flux = np.minimum(limit, link)*(temp[:, :-1]-temp[:, 1:])
    q = np.zeros_like(temp)
    q[:, 1:] += flux
    q[:, :-1] -= flux
    if fixed:
        back = np.minimum(dt/resistance[:, -1], .45*capacity[:, -1])*(temp[:, -1]-ambient)
        q[:, -1] -= back
    else:
        back = np.zeros(len(temp))
    return q, back


def evaporate(mass, energy, carriers, boil, vapor):
    """Surface-only energy-limited recession. All quantities per unit area."""
    carried = np.zeros(len(mass))
    through = np.zeros_like(carried)
    idx = np.arange(len(mass))
    for _ in range(mass.shape[1]):
        j = np.argmax(mass > 0, axis=1)
        i = idx[(mass[idx, j] > 0) & (energy[idx, j] > mass[idx, j]*boil[j])]
        if not len(i):
            break
        z = j[i]
        old = mass[i, z]
        dm = np.minimum(old, (energy[i, z]-old*boil[z])/vapor[z])
        gone = old-dm <= 1e-13*old
        dm = np.where(gone, old, dm)
        fraction = dm/old
        carried[i] += dm*(boil[z]+vapor[z])+carriers[i, z]*fraction
        carriers[i, z] *= 1-fraction
        mass[i, z] = old-dm
        extra = np.maximum(0., energy[i, z]-old*(boil[z]+vapor[z]))
        energy[i, z] = mass[i, z]*boil[z]
        if not np.any(gone):
            break
        valid = gone & (z+1 < mass.shape[1])
        energy[i[valid], z[valid]+1] += extra[valid]
        through[i[z+1 == mass.shape[1]]] += extra[z+1 == mass.shape[1]]
    return carried, through


def solve(spec, options, report):
    if 'coupled' in options:
        from coupled import solve as coupled
        if options['coupled'].get('series',{}).get('gas_cov_samples'):
            from spectral_ensemble import run
            return run(coupled,spec,options,report)
        return coupled(spec, options, report)
    cfg, layers = options['laser'], spec['layers']
    if not 1 <= len(layers) <= MAX_LAYERS or any(l['shape'] != 'film' for l in layers):
        raise ValueError('Выберите 1–12 плоских слоёв.')
    beam = _beam(cfg)
    warnings = list(beam['warnings'])
    ambient = _num(cfg.get('ambient', 300), 'Начальная температура', .01, 1e5)
    wavelength = cfg['wavelength']
    mesh = cfg.get('mesh', 1)
    if mesh not in (1, 2) or spec['wavelengths'] != [wavelength]:
        raise ValueError('Проверьте сетку и длину волны.')
    mesh = int(mesh)
    nr, nz = 32*mesh, 24*mesh
    props = coefficients(layers, options, nz, ambient, wavelength)
    tau = cfg['duration']*1e-9
    cool = _num(cfg.get('cool', 0), 'Остывание, нс', 0, 1e13)*1e-9
    gaussian = cfg.get('mode') != 'cw' and cfg.get('temporal', 'gaussian') == 'gaussian'
    times, weights = _time_steps(tau, gaussian, cool, mesh)
    if np.any(np.diff(times) <= 0):
        raise ValueError('Проверьте масштаб времени.')
    if cfg.get('rear', 'insulated') not in ('fixed', 'insulated'):
        raise ValueError('Проверьте тыльную границу.')
    fixed = cfg.get('rear') == 'fixed'
    dz = np.repeat([_num(l['thickness'], 'Толщина слоя', .01, 1e10)*1e-9/nz for l in layers], nz)
    profile = cfg.get('profile', 'gaussian')
    radius = beam['beam']['radius_um']*1e-6
    r = np.linspace(0., 4., nr+1)
    area = np.pi*np.diff((r*radius)**2)
    radial = np.maximum(0., np.diff(_encircled(r, profile)))
    radial /= radial.sum()
    pulse = beam['beam']['energy_uJ']*1e-6
    fluence = pulse*radial/area
    photon_pair = 2*_HC/(wavelength*1e-9)
    rho, cp = props['rho'], props['cp']
    fusion, tm = props['fusion'], props['tm']
    boil = cp*(props['tb']-ambient)+fusion
    mass0 = rho*dz
    kmax = np.maximum(props['ks'], props['kl'])
    alpha_max = float(np.max(kmax/(rho*cp)))
    cfg_effects = surface.parameters(options, len(layers))
    hydro = cfg_effects.get('flow', {}).get('model') in ('ns', 'sph')
    if hydro:
        from melt import radial_heat
    if not hydro and math.sqrt(alpha_max*times[-1]) > .2*radius:
        warnings.append('Длина диффузии превышает 20 % радиуса пучка. Проверьте влияние поперечного теплоотвода.')
    # Half-cell resistance provides a bound even with a dissimilar neighbour.
    inverse_dt = float(np.max(5*kmax/(rho*cp*dz**2)))
    if hydro:
        inverse_dt = max(inverse_dt, 5*alpha_max/(r[1]*radius)**2)
    if times[-1]*inverse_dt > MAX_STEPS:
        raise ValueError('Для теплопроводности нужно более 24 000 шагов. Укоротите интервал или укрупните сетку.')
    mass = np.tile(mass0, (nr, 1))
    def empty():
        return np.zeros_like(mass)
    energy, carriers, pairs, grown, peak_liquid, dwell = [empty() for _ in range(6)]
    absorbed, nonlinear, free_abs, liquid = [empty() for _ in range(4)]
    temp = np.full_like(mass, ambient)
    peak = temp.copy()
    lifetime = props['carrier_ns']*1e-9
    steps, log, clipped = 0, [], set()
    reflected, transmitted, removed, rear_loss, surplus = [np.zeros(nr) for _ in range(5)]
    maximum_melt = np.zeros(nr)
    plume = _num(options.get('shield', 0), 'Порог экранирования, Вт/м²', 0, 1e35)
    peak_intensity = beam['beam']['intensity_W_cm2']*1e4
    effects = surface.Surface(cfg_effects, mass, rho, dz, nz, r*radius, area, wavelength) if cfg_effects else None
    wave = effects.wave if effects else None
    if wave:
        window = 6*wave.transit if effects.stack else 2*dz.sum()/cfg_effects['spall']['sound']
        release_end = (6 if gaussian else 1)*tau+window
        if times[-1] < release_end:
            warnings.append('Волна разгрузки может не успеть пройти образец. Увеличьте время остывания.')
    if plume and peak_intensity >= plume and 'plasma' in cfg_effects:
        warnings.append('Превышена заданная граница интенсивности. Проверьте калибровку факела.')
    elif plume and peak_intensity >= plume:
        warnings.append('Превышена заданная граница экранирования. Модель не учитывает поглощение в паре и плазме.')
    buried_hot = False
    for j, fraction in enumerate(weights):
        start, end = times[j:j+2]
        if j % 5 == 0:
            report((90 if effects and effects.spray else 100)*j/len(weights), 'Поглощение, фазовые переходы и унос массы')
        duration = end-start
        acoustic = wave is not None and start < release_end
        rate = max(inverse_dt, wave.frequency) if acoustic else inverse_dt
        divisions = max(1, math.ceil(duration*rate))
        if steps+divisions > MAX_STEPS:
            raise ValueError('Превышен предел 24 000 шагов. Укоротите экспозицию или охлаждение, проверьте скорость звука и толщину слоёв.')
        steps += divisions
        dt = duration/divisions
        incident = fluence*(fraction/duration)
        reflectance = 0.
        for _ in range(divisions):
            width = mass/rho
            q, back = exchange(temp, liquid, width, mass, props, dt, ambient, fixed)
            rear_loss += back
            energy += q
            if hydro:
                local_t, f = phase(np.divide(energy, mass, out=empty(), where=mass > 0),
                                   ambient, cp, tm, fusion)
                conductivity = props['ks']+(props['kl']-props['ks'])*f
                energy += radial_heat(width, r*radius, local_t, conductivity, dt, area)
            heat = 0.
            if fraction:
                n, k = indices(temp, ambient, props, nz, clipped)
                front = np.argmax(mass > 0, axis=1)
                ix = np.arange(nr), front
                ns, ks = n[ix], k[ix]
                reflection = np.where(mass[ix] > 0, ((ns-1)**2+ks**2)/((ns+1)**2+ks**2), 0.)
                light = effects.illuminate(incident, dt) if effects else incident
                weight = radial if 'plasma' not in cfg_effects else np.divide(
                    light, incident, out=np.zeros(nr), where=incident > 0)*radial
                reflectance += float(weight@reflection)/divisions
                reflected += dt*light*reflection
                incoming = light*(1-reflection)
                alpha0 = 4*np.pi*k/(wavelength*1e-9)
                density = np.divide(pairs, width, out=empty(), where=width > 0)
                fca = props['sigma']*density
                saturation = props['isat']
                alpha = alpha0+fca
                out, linear, two = transport(incoming, width, alpha, props['beta'])
                if np.any(saturation):
                    # Each cell depends only on upstream losses. Iterate the
                    # entrance fluxes to include bleaching, FCA and TPA together.
                    for _pass in range(mass.shape[1]+1):
                        attenuation = np.cumsum(linear+two, axis=1)
                        local = np.maximum(0., incoming[:, None]-np.column_stack(
                            (np.zeros(nr), attenuation[:, :-1])))
                        update = alpha0/(1+np.divide(local, saturation, out=empty(), where=saturation > 0))+fca
                        if np.allclose(update, alpha, rtol=1e-9, atol=1e-12):
                            break
                        alpha = update
                        out, linear, two = transport(incoming, width, alpha, props['beta'])
                transmitted += dt*out
                free_abs += dt*linear*np.divide(fca, alpha, out=empty(), where=alpha > 0)
                optical = dt*(linear+two)
                absorbed += optical
                nonlinear += dt*two
                reserve = props['stored']*dt*two
                carriers += reserve
                pairs += dt*two/photon_pair
                heat = optical-reserve
                energy += heat
            decay = -np.expm1(-dt/lifetime)
            energy += carriers*decay
            carriers *= 1-decay
            pairs *= 1-decay
            before = mass.copy()
            carried, excess = evaporate(mass, energy, carriers, boil, props['vapor'])
            removed += carried
            surplus += excess
            pairs *= np.divide(mass, before, out=empty(), where=before > 0)
            h = np.divide(energy, mass, out=empty(), where=mass > 0)
            temp, liquid = phase(h, ambient, cp, tm, fusion)
            if np.any(h > boil*(1+1e-10)):
                buried_hot = True
            receded = mass < before
            peak = np.maximum(peak, np.where(receded, props['tb'], temp))
            peak_liquid = np.maximum(peak_liquid, np.where(receded, 1., liquid))
            if effects:
                effects.step(before, (mass, energy, carriers, pairs), temp, liquid, heat, dt, acoustic, carried)
                h = np.divide(energy, mass, out=empty(), where=mass > 0)
                temp, liquid = phase(h, ambient, cp, tm, fusion)
            grown = freeze(peak_liquid, liquid, grown, dt, props['crystal_ns']*1e-9)
            grown[mass == 0] = 0
            dwell += (liquid > 0)*dt
            melt = np.sum(liquid*mass/rho, axis=1)
            maximum_melt = np.maximum(maximum_melt, melt)
        depth = np.sum((mass0-mass)/rho, axis=1)
        if effects:
            effects.sample(end)
        log.append([end*1e9, float(temp.max()), reflectance if fraction else None,
                    float(melt.max()*1e9), float(depth.max()*1e9)])
    if clipped:
        warnings.append('Выход за диапазон n,k. Взяты крайние значения для слоёв '+', '.join(map(str, sorted(clipped))))
    if np.any(liquid > 0):
        warnings.append('К концу расчёта остаётся расплав. Увеличьте время остывания для оценки повторной кристаллизации.')
    if buried_hot:
        warnings.append('Под поверхностью есть перегретые ячейки. Объёмное вскипание не моделируется.')
    if np.any(mass[:, -1] == 0):
        warnings.append('Сквозное удаление. Глубина ограничена толщиной образца.')
    if np.any(depth) and not effects:
        warnings.append('Глубина рассчитана по испарению. Проверьте сетку. Выброс расплава и плазменное экранирование не учтены.')
    def integral(a):
        return float(area@(a.sum(axis=1) if a.ndim == 2 else a))
    absorbed_j = integral(absorbed)
    retained = integral(energy)
    carrier_j = integral(carriers)
    lost = integral(removed)
    sink = integral(rear_loss)
    overflow = integral(surplus)
    fragment_j = integral(effects.fragment_heat) if effects else 0.
    plasma_j = integral(effects.screened) if effects else 0.
    balance = abs(absorbed_j-retained-carrier_j-lost-sink-overflow-fragment_j)/max(absorbed_j, 1e-300)
    optical_error = abs(pulse-integral(reflected)-integral(transmitted)-absorbed_j-plasma_j)/pulse
    if not np.isfinite(balance+optical_error) or max(balance, optical_error) > 1e-6:
        raise ArithmeticError('Нарушен баланс энергии. Проверьте коэффициенты и сетку.')
    profile_rows = np.column_stack((.5*(r[1:]+r[:-1])*radius*1e6, depth*1e9,
                                    maximum_melt*1e9, np.sum(grown*mass/rho, axis=1)*1e9,
                                    dwell.max(axis=1)*1e9))
    grid = dict(r_um=(r*radius*1e6).tolist(), z_nm=(np.r_[0., np.cumsum(dz)]*1e9).tolist(),
                cells_per_layer=nz, density_J_m3=(absorbed/dz).tolist(),
                nonlinear_pct=(100*np.divide(nonlinear, absorbed, out=empty(), where=absorbed>0)).tolist(),
                peak_K=peak.tolist(), liquid_pct=(100*peak_liquid).tolist(),
                regrown_pct=(100*grown).tolist(), remaining_pct=(100*mass/mass0).tolist(),
                final_liquid_pct=(100*liquid).tolist())
    extra = {}
    mass_pg = integral(mass0-mass)*1e15
    volume = integral(depth)*1e18
    if effects:
        summary, columns = effects.summary(grid, depth, fluence, mass0, mass, warnings)
        if effects.spray:
            summary['spray'] = effects.spray.run(warnings, report)
        extra['effects'] = summary
        profile_rows = np.column_stack((profile_rows, columns))
        mass_pg = summary['vapor_pg']+summary['spall_pg']
        volume = integral(effects.recession+effects.cut_depth)*1e18
    return dict(model='processing', **extra, map=grid, warnings=warnings, history=log, profile=profile_rows.tolist(),
                peak_K=float(peak.max()), crater_nm=float(depth.max()*1e9), volume_um3=volume,
                mass_pg=mass_pg, melt_nm=float(maximum_melt.max()*1e9),
                regrown_nm=float(profile_rows[:, 3].max()), liquid_ns=float(dwell.max()*1e9),
                reflected_uJ=integral(reflected)*1e6, transmitted_uJ=integral(transmitted)*1e6,
                incident_uJ=pulse*1e6, absorbed_uJ=absorbed_j*1e6, retained_uJ=retained*1e6,
                carried_uJ=lost*1e6, rear_uJ=sink*1e6, surplus_uJ=overflow*1e6,
                carrier_uJ=carrier_j*1e6, nonlinear_uJ=integral(nonlinear)*1e6,
                generated_pairs=integral(nonlinear)/photon_pair, free_uJ=integral(free_abs)*1e6,
                peak_intensity=peak_intensity, steps=steps, energy_error=balance, optical_error=optical_error)
