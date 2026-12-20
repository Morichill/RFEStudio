"""Lagrangian thermal WCSPH with moving laser rays and kinetic plume columns."""
import numpy as np

import particle_cpu
import radiation
import spray
import surface
from kinetics import KineticPlume
from laser import _beam, _beam_shape, _encircled, _num, _time_steps, _HC
from processing import coefficients, freeze, phase, MAX_LAYERS

MAX_STEPS = 4096


def settings(options, layers):
    c = options['coupled']
    if not isinstance(c, dict) or c.get('device') not in ('CPU', 'GPU'):
        raise ValueError('Выберите CPU или GPU для связанного расчёта.')
    if type(c.get('side')) is not int or not 3 <= c['side'] <= 41:
        raise ValueError('Нужно от 3 до 41 узла по каждой стороне.')
    if type(c.get('adapter')) is not int or not 0 <= c['adapter'] <= 31:
        raise ValueError('Номер OpenCL GPU должен быть целым от 0 до 31.')
    _num(c.get('epsilon'), 'Излучательная способность', 0, 1)
    _num(c.get('grey'), 'Серое поглощение, м²/кг', 0, 1e10)
    import afterpulse
    afterpulse.validate(c)
    import nanoflow
    nanoflow.validate(c)
    import thermosound
    thermosound.validate(c, layers)
    import solidwave
    solidwave.validate(c, layers)
    import pulsefilm
    pulsefilm.validate(c)
    import grains
    grains.validate(c)
    if 'volume' in c:
        import spectral
        spectral.validate(c['volume'], c['side']**2)
    effects = surface.parameters(options, layers)
    if (set(effects) != {'flow', 'plasma'} or effects['flow'].get('model') != 'sph'
            or effects['plasma'].get('model') != 'kinetic'):
        raise ValueError('Для связанного 3D выберите SPH и неравновесную плазму без акустического откола.')
    angular = c.get('volume', {}).get('spatial', {}).get('angular', {})
    if 'upsilon' in angular:
        from scipy.constants import h, e, c as light
        plasma = effects['plasma']
        from spatial import bins
        bins(c['volume'], c['side']**2, [plasma[key] for key in ('ion_eV', 'second_eV', 'third_eV')])
        for row in angular['transitions']:
            charge = int(row[5])
            if charge < 3 and row[1]*100*h*light/e >= plasma[('ion_eV', 'second_eV', 'third_eV')[charge]]:
                raise ValueError('Энергия связанного уровня должна быть ниже порога ионизации этого заряда.')
    return c, effects['flow'], effects['plasma']


def slab(layers, side, d):
    lengths = np.array([_num(l['thickness'], 'Толщина', .01, 1e10)*1e-9 for l in layers])
    count = np.maximum(1, np.floor(lengths/d+.5)).astype(int)
    if lengths.min() < .5*d:
        raise ValueError('Уменьшите шаг SPH до двух толщин самого тонкого слоя или меньше.')
    if count.sum()*side**2 > spray.MAX_PARTICLES:
        raise ValueError('Более 4096 частиц. Уменьшите сторону сетки или увеличьте шаг SPH.')
    widths = np.repeat(lengths/count, count)
    z = widths/2-np.cumsum(widths)
    grid = (np.arange(side)-(side-1)/2)*d
    y, x = np.meshgrid(grid, grid, indexing='ij')
    xy = np.column_stack((x.ravel(), y.ravel()))
    points = np.column_stack((np.repeat(xy, len(z), axis=0), np.tile(z, len(xy))))
    return xy, points, np.tile(widths, len(xy)), np.tile(np.repeat(np.arange(len(layers)), count), len(xy))


def footprint(xy, d, radius, offset, profile):
    if d > 2*radius:
        raise ValueError('Для разрешения пучка нужен меньший шаг частиц.')
    sub = ((np.arange(12)+.5)/12-.5)*d
    r = np.hypot((xy[:, 0]-offset)[:, None, None]+sub, xy[:, 1, None, None]+sub[:, None])
    weights = _beam_shape(r/radius, profile).mean(axis=(1, 2))*d*d/(_encircled(10., profile)*radius**2)
    if not weights.any():
        raise ValueError('Пучок вне образца. Проверьте смещение.')
    return weights/max(1., weights.sum())


def columns(x, live, d, side):
    # The ray order follows moving particles, not their initial layer indices.
    ix, iy = np.clip(np.floor(x[live, :2]/d+side/2).astype(int), 0, side-1).T
    cell = ix+side*iy
    order = np.lexsort((-x[live, 2], cell))
    sizes = np.bincount(cell, minlength=side**2)
    start = sizes.cumsum()-sizes
    rays = np.flatnonzero(sizes)
    return live[order], start, sizes, rays


def laser_step(light, ordered, start, sizes, rays, props, tables, layer, temp, ambient,
               volume, pairs, wavelength, area, clipped, gpu=None):
    """Single pass, local saturation at each particle entrance. Returns W."""
    n = props['n']+props['dn']*(temp-ambient)
    k = props['k']+props['dk']*(temp-ambient)
    for j, table in enumerate(tables):
        if table is None:
            continue
        mask = layer == j
        t, nr, ki = table
        if np.any(mask & (volume > 0) & ((temp < t[0]) | (temp > t[-1]))):
            clipped.add(j+1)
        n[mask] = np.interp(temp[mask], t, nr)
        k[mask] = np.interp(temp[mask], t, ki)
    if np.any((n <= 0) | (n > 100) | (k < 0) | (k > 100)):
        raise ValueError('Проверьте диапазон n(T), k(T).')
    if sizes.max() > 128:
        raise ValueError('Более 128 частиц на луч. Проверьте шаг и сжатие.')
    if gpu:
        i = ordered
        nr = len(light)
        cells = np.column_stack((n[i], k[i], volume[i]/area, props['sigma'][i]*pairs[i]/volume[i],
                                 props['isat'][i], props['beta'][i]))
        res = gpu.run('laser', nr, [nr, wavelength], [light, start, sizes, cells], 2*(nr+len(i)))
        loss, two = np.zeros((2, len(temp)))
        loss[i], two[i] = res[2*nr:].reshape(-1, 2).T*area
        return loss, two, res[:nr].sum()*area, res[nr:2*nr].sum()*area
    top = ordered[start[rays]]
    reflected = light[rays]*(((n[top]-1)**2+k[top]**2)/((n[top]+1)**2+k[top]**2))
    flux = light.copy()
    flux[rays] -= reflected
    loss, two = np.zeros((2, len(temp)))
    for row in range(sizes.max()):
        active = rays[sizes[rays] > row]
        i = ordered[start[active]+row]
        intensity = flux[active]
        sat = props['isat'][i]
        base = (4*np.pi/wavelength)*k[i]
        alpha = base/(1+np.divide(intensity, sat, out=np.zeros_like(sat), where=sat > 0))
        alpha += props['sigma'][i]*pairs[i]/volume[i]
        length = volume[i]/area
        delta = -np.expm1(-alpha*length)
        path = np.divide(delta, alpha, out=length.copy(), where=alpha > 0)
        u = props['beta'][i]*path*intensity
        absorbed = intensity*(delta+u)/(1+u)
        ratio = np.divide(np.log1p(u), u, out=np.ones_like(u), where=u > 0)
        loss[i] = absorbed*area
        two[i] = np.maximum(0., absorbed-alpha*path*intensity*ratio)*area
        flux[active] = np.maximum(0., intensity-absorbed)
    return loss, two, reflected.sum()*area, flux.sum()*area


def tangential(field, present, d):
    """One-sided derivative at holes and external faces. No fictitious 0 K neighbour."""
    out = []
    for axis in (1, 0):
        edge = np.diff(field, axis=axis)/d
        valid = np.diff(present.astype(int), axis=axis) == 0
        pads = [(0, 0), (0, 0)]
        pads[axis] = (1, 1)
        def both(y):
            a = np.pad(y, pads)
            lo, hi = [slice(None)]*2, [slice(None)]*2
            lo[axis], hi[axis] = slice(None, -1), slice(1, None)
            return a[tuple(lo)]+a[tuple(hi)]
        out.append(both(edge*valid)/np.maximum(1, both(valid.astype(int))))
    return out


def ablate(order, start, sizes, rays, mass, energy, carriers, pairs, boil, vapor):
    dm, carried = np.zeros((2, len(sizes)))
    extra = 0.
    depth = 0
    while len(rays):
        i = order[start[rays]+depth]
        excess = energy[i]-mass[i]*boil[i]
        active = excess > 0
        rays, i = rays[active], i[active]
        old = mass[i]
        lost = np.minimum(old, excess[active]/vapor[i])
        gone = lost >= old*(1-1e-12)
        lost[gone] = old[gone]
        dm[rays] += lost
        carried[rays] += lost*(boil[i]+vapor[i])+carriers[i]*(lost/old)
        mass[i] -= lost
        carriers[i] *= mass[i]/old
        pairs[i] *= mass[i]/old
        energy[i] = mass[i]*boil[i]
        depth += 1
        rays = rays[gone]
        overflow = np.maximum(0., excess[active][gone]-lost[gone]*vapor[i[gone]])
        deeper = sizes[rays] > depth
        extra += overflow[~deeper].sum()
        rays = rays[deeper]
        energy[order[start[rays]+depth]] += overflow[deeper]
    return dm, carried, extra


def capture(time, x, v, mass, rho, temp, liquid, d, base):
    tags = np.full(len(x), -2)
    live = mass > 0
    drops = []
    if live.any():
        tags[live], drops = spray.clusters(x[live], v[live], mass[live], rho[live], d, base)
    return dict(time_ns=float(time*1e9), xyz_um=(x*1e6).tolist(), tags=tags.tolist(),
                temperature_K=temp.tolist(), liquid=liquid.tolist(), mass_pg=(mass*1e15).tolist(),
                count=len(drops), detached_pg=float(mass[tags > 0].sum()*1e15)), drops


def solve(spec, options, report):
    layers, cfg = spec['layers'], options['laser']
    if not 1 <= len(layers) <= MAX_LAYERS or any(l['shape'] != 'film' for l in layers):
        raise ValueError('Нужны 1–12 плоских слоёв.')
    c, flow, plasma = settings(options, len(layers))
    side, d = c['side'], flow['spacing_nm']*1e-9
    geometry = slab(layers, side, d)
    gpu = None
    try:
        if c['device'] == 'GPU':
            from particle_gpu import GPU
            report(0, 'Подготовка OpenCL FP64')
            from particle_gpu import pic_buffers
            gpu = GPU(c['adapter'], len(geometry[1]), 'volume' in c, 'spatial' in c.get('volume', {}),
                      'angular' in c.get('volume', {}).get('spatial', {}),pic=pic_buffers(c))
        if 'series' not in c:
            return evolve(cfg, spec, options, c, flow, plasma, geometry, gpu, report)
        from pulsefilm import Film
        film = Film(c, d*d)
        burst = film.cfg.get('burst',False)
        shots = 1 if burst else film.cfg['shots']
        for shot in range(shots):
            def update(pct, msg):
                report((100*shot+pct)/shots, f'Импульс {shot+1}/{shots} · '+msg)
            update(0, 'Начальное состояние')
            scale = 1. if burst else film.cfg.get('powers', [1.]*shots)[shot]
            result = evolve(dict(cfg,power=cfg['power']*scale), spec, options, c, flow, plasma, geometry, gpu, update, film)
            pop = result['cloud']['population']
            film.records.append(dict(velocity_m_s=pop["velocity_m_s"],peak_B_T=pop["peak_B_T"],**result['carry'],pulse_uJ=result['pulse_uJ'], budget_uJ=result['budget_uJ'],
                                     mass_error=result['mass_error'],energy_error=result['energy_error'],
                                     sizes=pop['sizes'],hits=pop['hits'],peak_field=pop['peak_field'],
                                     grains=result.get('grains')))
            film.warnings.extend(f'{shot+1} · {msg}' for msg in result['warnings'])
            if not film.mass.any():
                film.warnings.append('Мишень полностью испарилась. Серия остановлена.')
                break
        result['series'] = film.result()
        from energy_audit import series
        result['series']['global_energy'] = series(film.records)
        result['warnings'] = film.warnings
        return result
    finally:
        if gpu is not None:
            gpu.close()


def dissipate(v, mass, rates, dt):
    """Viscous kick and exact kinetic loss including finite-step correction."""
    dv = dt*rates[:, 7:10]
    heat = dt*rates[:, 10]-.5*mass*np.sum(dv*dv, axis=1)
    if np.any(heat < -1e-12*dt*rates[:, 10]):
        raise ArithmeticError('Слишком большой шаг вязкой диссипации.')
    v += dv
    return np.maximum(0., heat)


def evolve(cfg, spec, options, c, flow, plasma, geometry, gpu, report, film=None):
    beam = _beam(cfg)
    warnings = list(beam['warnings'])
    ambient = _num(cfg.get('ambient', 300), 'Начальная температура', .01, 1e5)
    wavelength = cfg['wavelength']
    mesh = cfg.get('mesh', 1)
    if (mesh not in (1, 2) or spec['wavelengths'] != [wavelength]
            or cfg.get('rear', 'insulated') not in ('fixed', 'insulated')):
        raise ValueError('Проверьте сетку, длину волны и тыльную границу.')
    shield = _num(options.get('shield', 0), 'Порог экранирования', 0, 1e35)
    if shield and beam['beam']['intensity_W_cm2']*1e4 >= shield:
        warnings.append('Превышена заданная граница интенсивности. Проверьте калибровку факела.')
    tau = cfg['duration']*1e-9
    cool = _num(cfg.get('cool', 0), 'Остывание, нс', 0, 1e13)*1e-9
    gaussian = cfg.get('mode') != 'cw' and cfg.get('temporal', 'gaussian') == 'gaussian'
    burst = film is not None and film.cfg.get('burst',False)
    if burst:
        from pulsefilm import timeline,coherent_weights
        times,parts = timeline(film.cfg,tau,gaussian,cool,int(mesh))
        net = coherent_weights(film.cfg,times,parts,tau,gaussian)
        weights = net/net.sum() if net.any() else net
        if shield and beam['beam']['intensity_W_cm2']*1e4 < shield:
            width = tau*(np.sqrt(np.pi/(4*np.log(2))) if gaussian else 1.)
            if beam['beam']['intensity_W_cm2']*1e4*width*np.max(net/np.diff(times)) >= shield:
                warnings.append('Суммарная интенсивность серии превышает порог калибровки факела.')
    else:
        times, weights = _time_steps(tau, gaussian, cool, int(mesh))
    side, d, sound = c['side'], flow['spacing_nm']*1e-9, flow['sph_sound']
    if np.any(np.diff(times) <= 0) or times[-1]*sound > .16*d*MAX_STEPS:
        raise ValueError('Проверьте время. Предел 4096 шагов SPH. Сократите экспозицию или остывание.')
    area = d*d
    xy, x, dz, layer = geometry
    base = x[:, 2].min()-dz[-1]/2
    x = x.copy()
    n, nr = len(x), len(xy)
    props = coefficients(spec['layers'], options, 1, ambient, wavelength)
    tables = props.pop('tables')
    p = {k: v[layer] for k, v in props.items()}
    rho, cp = p['rho'], p['cp']
    boil = cp*(p['tb']-ambient)+p['fusion']
    photon_pair = 2*_HC/(wavelength*1e-9)
    mass = rho*area*dz
    original = mass.copy()
    density = rho.copy()
    v = np.zeros_like(x)
    temp = np.full(n, ambient)
    energy, carriers, pairs, grown, peak, liquid = np.zeros((6, n))
    initial = 0.
    if film is not None:
        film.start(wavelength, rho[0], gpu)
        if film.mass is not None:
            mass = film.mass.copy()
            x[:] = film.position
            energy[:] = film.heat
            initial = energy.sum()
            temp, liquid = phase(np.divide(energy,mass,out=np.zeros(n),where=mass>0),
                                 ambient, cp, p['tm'], p['fusion'])
            peak[:] = liquid
    start_mass = mass.sum()
    pulse = beam['beam']['energy_uJ']*1e-6
    single = pulse
    if burst:
        pulse *= net.sum()
        if film.cfg.get('coherent') and not pulse:
            warnings.append('Полное интерференционное гашение на входе в расчётную область.')
    radius = beam['beam']['radius_um']*1e-6
    coverage = footprint(xy, d, radius, flow['offset_um']*1e-6, cfg.get('profile', 'gaussian'))
    fluence = coverage*pulse/area
    outside = pulse*(1-coverage.sum())
    if outside > .01*pulse:
        warnings.append(f'За границей расчётного квадрата {100*outside/pulse:.2f} % энергии пучка.')
    if radius < 4*d:
        warnings.append('На радиус пучка приходится менее четырёх шагов. Проверьте сходимость.')
    areas = np.full(nr, area)
    extended = 'volume' in c
    viscous = 0.
    continuing = film is not None and not burst and film.cfg.get('continue_plume',False)
    if continuing and film.gas is not None:
        from angular import AngularSpectrum
        from interpulse import restart
        gas = film.gas
        restart(gas)
        spectrum = AngularSpectrum(c['volume'],gas.grid,ambient,gpu,gas.threshold)
    elif extended:
        from volume_plume import VolumePlume
        from spectral import Spectrum
        config = c['volume']
        gas = VolumePlume(plasma, side, config['nz'], wavelength, d, gpu)
        if 'spatial' in config:
            from gas_grid import Grid
            from spatial import SpatialSpectrum
            opts = config['spatial']
            if 'angular' in opts:
                from octree import Octree
                from angular import AngularSpectrum
                gas.local = True
                gas.grid = Octree(gas.shape, gas.spacing, opts['angular'], opts['interval'],gpu)
                if 'upsilon' in opts['angular']:
                    from excitation import Excitation
                    gas.cr = Excitation(opts['angular'], gas.grid.n)
                    if gas.cr.continuum.recombines or gas.cr.continuum.quantum.rows:
                        gas.cfg = dict(gas.cfg, recombine=0.)
                spectrum = AngularSpectrum(config, gas.grid, ambient, gpu, gas.threshold)
            else:
                gas.grid = Grid(gas.shape, gas.spacing, opts['strength'], opts['interval'])
                spectrum = SpatialSpectrum(config, gas.grid, ambient, gpu)
        else:
            spectrum = Spectrum(config['bands'], config['nz'], nr, ambient, area, gpu)
    else:
        gas = KineticPlume(plasma, nr, wavelength, areas)
        gas.radiation = np.zeros(nr)
    if 'nano' in c and gas.cloud is None:
        from nanoflow import Cloud
        gas.cloud = Cloud(gas, c, rho[0], p['tb'][0], p['vapor'][0], ambient)
    if film is not None:
        gas.grid.stable = True
        incoming_pg = gas.area@gas.mass*1e15
    evaluate = gpu.evaluate if gpu else particle_cpu.evaluate
    device = gpu.name if gpu else 'CPU · NumPy'
    if extended and gas.local:
        if gpu:
            device += ' · угловой перенос и лазер в газе на GPU'
    from energy_audit import kinetic,convert,combined
    strict = bool(film and film.cfg.get('closed_energy'))
    vapor_motion = work_sph = wall_heat = 0.
    reflected = transmitted = absorbed = removed = surplus = sink = 0.
    returned = emitted = escaped = vaporized = compression = eddy = speed = 0.
    max_temp = temp.max()
    steps, clipped, log = 0, set(), []
    buried = False
    frames = [capture(0., x, v, mass, rho, temp, liquid, d, base)[0]]
    snapshots = set(np.linspace(0, len(weights)-1, 17, dtype=int))
    heat_map = np.zeros((len(weights), n//nr)) if 'acoustic' in c else None
    heat3 = np.zeros((len(weights), side, side, n//nr)) if 'wave3d' in c else None
    vapor_return = 0.
    timeline_rows = []
    recycle = film is not None and film.cfg.get('recycle')
    for j, fraction in enumerate(weights):
        if film is not None:
            gas.cloud.progress = lambda: report(99*j/len(weights), 'Электромагнитное поле')
        duration = times[j+1]-times[j]
        incident = fluence*(fraction/duration)
        left = duration
        while left > 1e-13*duration:
            if steps >= MAX_STEPS:
                raise ValueError('Более 4096 шагов SPH. Сократите расчёт или измените разрешение.')
            if steps % 5 == 0:
                report(99*j/len(weights), device+' · тепло, движение и излучение')
            steps += 1
            live = np.flatnonzero(mass > 0)
            order, start, sizes, rays = columns(x, live, d, side)
            top = order[start[rays]]
            volume = mass/density
            k = p['ks']+(p['kl']-p['ks'])*liquid
            pressure = rho*sound**2/7*np.maximum(0., (density/rho)**7-1)
            rates = np.zeros((n, 12))
            if len(live):
                packed = np.column_stack((x, volume, v, pressure, temp, k, density, liquid,
                                          mass/rho, rho, np.zeros(n), mass))
                rates[live] = evaluate(packed[live], flow, d)
                if not np.isfinite(rates).all():
                    raise ArithmeticError('Проверьте шаг SPH и сжатие частиц.')
            accel, drho, heat, link, nut = rates[:, :3], *rates[:, 3:7].T
            eddy = max(eddy, nut.max())
            back = np.zeros(n)
            if cfg.get('rear') == 'fixed':
                wall = x[:, 2] <= base+.51*dz
                back[wall] = 2*k[wall]*volume[wall]/dz[wall]**2
            rate = np.divide(link+back, mass*cp, out=np.zeros(n), where=mass > 0)
            viscosity = (flow['eta']/rho+nut).max()
            dt = min(left, .16*d/(sound+speed), .06*d*d/viscosity, .4/max(1., rate.max()))
            if flow['gamma']:
                dt = min(dt, .1*np.sqrt(rho.min()*d**3/flow['gamma']))
            if extended:
                dt = min(dt, .7/max(1., rates[:, 11].max()))
                visc_heat = dissipate(v, mass, rates, dt)
                viscous += visc_heat.sum()
                energy += visc_heat
                # The viscous acceleration has already been integrated.
                accel -= rates[:, 7:10]
            left -= dt
            rear = back*(temp-ambient)
            sink += dt*rear.sum()
            energy += dt*(heat-rear)

            if fraction:
                light, _ = gas.optics(incident, dt)
                if film is not None:
                    light = film.expose(light, dt)
                loss, two, refl, trans = laser_step(light, order, start, sizes, rays, p, tables, layer,
                                                    temp, ambient, volume, pairs, wavelength*1e-9, area, clipped,
                                                    gpu if extended else None)
                reflected += refl*dt
                transmitted += trans*dt
                absorbed += loss.sum()*dt
                reserve = two*dt*p['stored']
                carriers += reserve
                pairs += two*dt/photon_pair
                energy += dt*loss-reserve
            decay = -np.expm1(-dt/(p['carrier_ns']*1e-9))
            energy += carriers*decay
            if heat_map is not None:
                source = carriers*decay
                if fraction:
                    source += dt*loss-reserve
                heat_map[j] += source.reshape(nr, -1).sum(axis=0)/(nr*area)
                if heat3 is not None:
                    heat3[j] += source.reshape(heat3.shape[1:])
            carriers *= 1-decay
            pairs *= 1-decay

            surface_t, available = np.zeros((2, nr))
            surface_t[rays] = temp[top]
            available[rays] = .25*np.maximum(0., energy[top])/area
            if extended:
                if gas.local:
                    spectrum.progress = lambda: report(99*j/len(weights), device+' · рассеяние')
                qs, qg, out, down, up = spectrum.exchange(gas, surface_t, available, dt, sizes > 0)
            else:
                qs, qg, out, down, up = radiation.exchange(
                    c['grey']*gas.mass, surface_t, gas.heavy, ambient, c['epsilon'], dt,
                    available, .25*gas.eh, sizes > 0)
            energy[top] += qs[rays]*area
            # Correct for photons already accounted for in excitation, binding and electron energy.
            gas.eh += qg
            if extended and gas.cr is not None:
                gas.eh += spectrum.decay
            gas.radiation += qg
            escaped += out.sum()*area
            returned += down.sum()*area
            emitted += up.sum()*area

            before = mass.copy()
            dm, carried, excess = ablate(order, start, sizes, rays, mass, energy, carriers, pairs, boil, p['vapor'])
            if strict:
                vapor_motion += kinetic(before-mass,v).sum()
            removed += carried.sum()
            vaporized += dm.sum()
            surplus += excess
            changed = False
            if (recycle or burst) and fraction:
                extra_mass,extra_heat = film.ablate(p,ambient)
                changed = extra_mass.any()
                if recycle:
                    vapor_return += extra_heat.sum()*gas.cfg['heat_fraction']
                    dm,carried = dm+extra_mass,carried+extra_heat
            gas.step(dm/area, carried/area, dt)
            if film is not None and film.cfg.get('pic_heat'):
                present = np.zeros(nr,bool)
                present[rays] = mass[top]>0
                energy[top] += gas.cloud.maxwell.absorb(present)[rays]
            if burst or changed:
                film.refresh(gas.cloud,wavelength,gpu,changed)
            h = np.divide(energy, mass, out=np.zeros(n), where=mass > 0)
            buried |= bool(np.any(h > boil*(1+1e-10)))
            temp, new_f = phase(h, ambient, cp, p['tm'], p['fusion'])
            peak = np.maximum(peak, np.where(mass < before, 1., new_f))
            max_temp = max(max_temp, np.where(mass < before, p['tb'], temp).max())
            grown = freeze(peak, new_f, grown, dt, p['crystal_ns']*1e-9)

            # Surface traction on the particle exposed at the start of the step.
            # Scale projected area with the remaining mass of a receding particle.
            if len(rays) == nr:
                gy, gx = np.gradient(surface_t.reshape(side, side), d)
            else:
                gx, gy = tangential(surface_t.reshape(side, side), (sizes > 0).reshape(side, side), d)
            traction = gas.pressure[gas.grid.bottom] if extended and gas.local else gas.pressure[:nr]
            if extended and gas.grid:
                traction = gas.grid.surface(traction, reverse=True)
            stress = np.column_stack((flow['slope']*gx.ravel(), flow['slope']*gy.ravel(),
                                      -traction-flow['recoil']*dm/(area*dt)))
            accel[top] += stress[rays]*(area/original[top, None])
            density = np.maximum(rho, density+dt*drho)
            density[new_f == 0] = rho[new_f == 0]
            compression = max(compression, (density/rho-1).max())
            # Drag through the mushy zone; no motion of fully solid material.
            drag = (1-new_f)**2*flow['eta']/(rho*d*d*(new_f**3+1e-6))
            previous = v
            v = (v+dt*new_f[:, None]*accel)/(1+dt*drag[:, None])
            v[new_f == 0] = 0.
            liquid = new_f
            speed = max(speed, np.linalg.norm(v, axis=1).max())
            if (compression > .35 or speed > .5*sound or not np.isfinite(v).all()
                    or not np.isfinite(h).all() or h.min() < -1e-6):
                raise ArithmeticError('Нарушен предел слабой сжимаемости или устойчивости SPH. Проверьте возбуждение и шаг.')
            if strict:
                work_sph += convert(energy,mass,previous,v)
                free = v.copy()
            x += dt*v
            extent = side*d/2
            for axis in (0, 1):
                wall = np.abs(x[:, axis]) > extent
                v[wall, axis] = 0.
                x[:, axis] = np.clip(x[:, axis], -extent, extent)
            bottom = x[:, 2] < base+.5*dz
            v[bottom, 2] = 0.
            x[bottom, 2] = base+.5*dz[bottom]
            if strict:
                wall_heat -= convert(energy,mass,free,v)
                h = np.divide(energy,mass,out=np.zeros(n),where=mass>0)
                temp,liquid = phase(h,ambient,cp,p['tm'],p['fusion'])

        end = times[j+1]
        gas.sample(end)
        if burst:
            timeline_rows.append([end*1e9, fraction*pulse/duration, absorbed*1e6,
                                  gas.area@gas.mass*1e15,film.layer[:,:,0].sum()*1e15,
                                  *(parts[j]*single/duration)])
        log.append([float(end*1e9), float(temp.max()), float(mass@liquid*1e15), float(mass@grown*1e15),
                    float(vaporized*1e15), float(gas.heavy.max()), float(gas.temp.max()),
                    float(returned*1e6), float(emitted*1e6), float(escaped*1e6),
                    float(np.linalg.norm(v, axis=1).max())])
        if extended:
            log[-1].append(float(viscous*1e6))
        if j in snapshots:
            frame, drops = capture(end, x, v, mass, rho, temp, liquid, d, base)
            frames.append(frame)

    idle = []
    back = np.zeros((2,nr))
    if continuing:
        from interpulse import advance
        film.gas = gas
        if len(film.rows)+1 < film.cfg['shots'] and mass.any():
            target = None
            if film.cfg.get('backheat'):
                order,start,sizes,rays = columns(x,np.flatnonzero(mass>0),d,side)
                top = order[start[rays]]
                target = (sizes>0,back[0],back[1])
            idle,leak = advance(gas,spectrum,film.cfg,ambient,report,target)
            escaped += leak
            if len(idle)>1:
                gas.sample(times[-1]+film.cfg['gap_ns']*1e-9)
    plume = gas.results(areas)
    plume['net_radiation_uJ'] = float(gas.area@gas.radiation*1e6)
    if extended:
        plume['spectrum'] = spectrum.result()
        if gas.cr is not None:
            continuum = gas.cr.continuum
            if continuum.quantum.limited:
                warnings.append('Недостаток тепловой энергии ограничил захват в резонанс. Уменьшите шаг.')
            if continuum.outside:
                warnings.append('Температура или плотность вне таблицы рекомбинации. Использованы крайние значения.')
            if continuum.cooling_limit:
                warnings.append('Тормозное излучение ограничено 25 % энергии электронов. Уменьшите шаг.')
            if continuum.branch_limit:
                warnings.append('Для сателлита недоступна энергия резонанса. Часть DR переведена в прямой захват.')
            if continuum.strong and not continuum.model:
                warnings.append('Экранирование сравнимо с kTₑ. Дебаевская оценка понижения порога за пределами слабой связи.')
            if continuum.limited:
                warnings.append('Понижение порога ограничено энергией газа или зазором до верхнего уровня.')
            if gas.cr.extrapolated:
                warnings.append('Температура электронов вышла за таблицу CR. Использованы крайние значения.')
            if gas.cr.saturated:
                warnings.append('Насыщение фотопереходов. Поглощение пересчитано с ограничением по населённостям. Проверьте шаг времени.')
            if any(extra > 3*row[-1] for extra, row in zip(gas.cr.width_peak, gas.cr.rows)):
                warnings.append('Ширина Штарка велика для окна ±32 исходных ширины. Проверьте обрезание крыльев.')
            if gas.cr.limited:
                warnings.append('На возбуждение ушло более 95 % местной энергии электронов за шаг. Проверьте разрешение по времени.')
            if gas.cr.inverted:
                warnings.append('Есть инверсия населённостей. Усиление света не моделируется, отрицательное поглощение обнулено.')
        if spectrum.limited:
            warnings.append('Излучение ограничено доступной тепловой энергией. Проверьте временное разрешение.')
    if buried:
        warnings.append('Под поверхностью достигнуто перегревание. Испарение разрешено только с открытой стороны.')
    if gas.underresolved or gas.stiff:
        warnings.append('Быстрое расширение или реакции в факеле. Проверьте сходимость по времени.')
    if clipped:
        warnings.append('Выход за температурную таблицу, использованы крайние значения. Слои '+str(sorted(clipped)))
    if speed > .1*sound or compression > .1:
        warnings.append('Заметная сжимаемость. Проверьте скорость звука и разрешение.')
    budget = dict(outside=outside, reflection=reflected+gas.area@gas.reflected,
                  transmission=transmitted, thermal=energy.sum(), carriers=carriers.sum(),
                  rear=sink, vapor=removed-gas.area@gas.injected, through=surplus,
                  gas=(plume['remaining_uJ']+plume['escaped_uJ'])*1e-6, radiation=escaped)
    if extended:
        if strict:
            budget.update(mechanical=kinetic(mass,v).sum(),vapor_motion=vapor_motion)
        else:
            budget['viscous_input'] = -viscous
        if gas.cloud is not None:
            budget['condensate'] = gas.cloud.energy
            if gas.cloud.maxwell is not None:
                budget['maxwell_heat_input'] = -gas.cloud.maxwell.heat
                if not getattr(getattr(gas.cloud.maxwell,'pic',None),'fluids',None):
                    budget['maxwell_heat_input'] -= getattr(gas.cloud.maxwell,'cr_J',0.)
                if getattr(gas.cloud.maxwell,'target_J',0.):
                    budget['pic_surface_input'] = -gas.cloud.maxwell.target_J
    if film is not None:
        if continuing:
            budget['incoming_plume'] = -getattr(gas,'incoming_J',0.)
        if recycle:
            budget['vapor'] += vapor_return
        budget.update(film_abs=film.dose.sum()-vapor_return, film_refl=film.refl, initial=-initial)
        film.mass, film.position = mass.copy(), x.copy()
        film.heat = (energy+carriers)*np.exp(-film.cfg['gap_ns']/film.cfg['relax_ns'])
        if back[1].any():
            budget['gap_to_target'] = back[1].sum()
            film.heat[top] += back[0,rays]
        film.finish(gas.cloud,gas,p,times[-1]-cool if burst else tau,ambient,wavelength,coverage,absorbed,report)
    error = abs(pulse-sum(budget.values()))/max(pulse,abs(budget.get('maxwell_heat_input',0.)),abs(budget.get('pic_surface_input',0.)),single*1e-14)
    mass_error = abs(start_mass-mass.sum()-vaporized)/start_mass
    if not np.isfinite(error+mass_error) or max(error, mass_error) > 1e-7:
        raise ArithmeticError('Нарушен баланс энергии или массы в связанном расчёте.')
    tags = np.asarray(frame['tags'])
    spray_data = dict(frames=frames, drops=drops, particles=n, spacing_um=d*1e6,
                      layer_ids=(layer+1).tolist(), velocity_m_s=v.tolist(),
                      particle_mass_pg=frame['mass_pg'], crystallized=grown.tolist(),
                      attached_pg=float(mass[tags == 0].sum()*1e15),
                      unresolved_pg=float(mass[tags == -1].sum()*1e15),
                      max_eddy_m2_s=float(eddy), max_compression=float(compression))
    extra = {}
    if heat_map is not None:
        import afterpulse
        signal = afterpulse.acoustic(c['acoustic'], times, dz[:n//nr], heat_map, gpu, report)
        extra['acoustic'] = signal
        if peak.max() > 0:
            warnings.append('Плавление или абляция. Прямая линейная фотоакустика даёт только ориентировочную оценку.')
        if signal['integral_error'] > .01:
            warnings.append('Сигнал недоразрешён по времени. Сократите интервал остывания.')
    if heat3 is not None:
        import thermosound
        s = slice(0, n//nr)
        if gpu or 'shear' in c:
            import solidwave
            extra['wave3d'] = solidwave.solve(c,times,heat3,rho[s],dz[s],layer[s],d,report,gpu)
        else:
            extra['wave3d'] = thermosound.solve(c, times, heat3, rho[s], dz[s], layer[s], d, report)
    if 'nano' in c:
        extra['cloud'] = gas.cloud.result(gas.grid)
        if film is not None:
            cloud = gas.cloud
            extra['carry'] = dict(gap=idle,timeline=timeline_rows,
                                  isolated_uJ=single*(parts.sum() if burst else 1.)*1e6,
                                  interference_uJ=(pulse-single*parts.sum())*1e6 if burst else 0.,
                                  recycled_pg=film.evaporated.sum()*1e15 if recycle else 0.,
                                  recycled_pJ=vapor_return*1e12,backheat_pJ=back[1].sum()*1e12,in_gas_pg=incoming_pg,out_gas_pg=gas.area@gas.mass*1e15,
                                  in_dust_pg=cloud.incoming*1e15,out_dust_pg=cloud.mom[:,0].sum()*1e15,
                                  drag_heat_J=cloud.drag_heat,drag_impulse_Ns=cloud.drag_impulse,
                                  gas_abs_uJ=plume['absorbed_uJ'])
            if cloud.maxwell is not None:
                result_em = cloud.maxwell.result()
                if 'balance' in result_em:
                    extra['carry']['global_energy'] = combined(pulse,budget,cloud.maxwell,strict)
                    extra['carry']['mechanics'] = dict(work_J=work_sph,wall_heat_J=wall_heat,viscous_J=viscous)
                extra['carry']['maxwell'] = result_em
                if result_em.get('pair_events',[0]*8)[3]:
                    warnings.append('Большой угол кулоновского рассеяния. Уменьшите шаг PIC и проверьте сходимость.')
                if result_em.get('events',[0]*5)[4]:
                    warnings.append('Не все рождения PIC помещаются в резерв вторичных пар. Результат ионизации занижен.')
                if film.cfg.get('pic') and not result_em['pic_count']:
                    warnings.append('Нет активных электронов PIC. Проверьте начальную плотность и выход частиц из области.')
                if result_em['phase_step']>.5:
                    warnings.append('Крупный шаг расщепления Максвелла. Увеличьте число подшагов и проверьте сходимость полей.')
        if gas.cloud.limited:
            warnings.append('Быстрый перенос частиц. Проверьте сходимость по времени.')
    if 'aerosol' in c:
        import afterpulse
        particles = afterpulse.aerosol(c['aerosol'], plume['volume']['escaped_pg']*1e-15,
                                      nr*area, gas.atom, rho[0], p['tb'][0], p['vapor'][0],
                                      ambient, gpu, report)
        extra['aerosol'] = particles
        if len(spec['layers']) > 1:
            warnings.append('Для смешанного пара приняты параметры верхнего слоя.')
        if particles['limited']:
            warnings.append('Рост ограничен запасом пара. Проверьте сходимость при удвоении числа шагов.')
        if particles['histogram']:
            diameter = particles['histogram'][-1][0]
            if np.pi*diameter/350 > .3 or diameter > particles['thickness_nm']:
                warnings.append('Размер частиц велик для дипольной модели или толщины слоя. Спектр эффективной среды оценочный.')
        else:
            warnings.append('Из вышедшего пара осадка нет. Для него показана чистая подложка.')
    if 'grains' in c:
        import grains
        grains.solve(c, extra, warnings, report, film)
        if film is not None:
            film.fdtd.append(extra.get('grains', {}).get('fdtd'))
    if film is not None:
        gas.cloud.progress = None
    return dict(model='coupled', **extra, device=device, buffer_bytes=gpu.bytes if gpu else 0,
                spray=spray_data, steps=steps, history=log, plasma=plume, warnings=warnings,
                pulse_uJ=float(pulse*1e6), absorbed_uJ=float(absorbed*1e6),
                peak_K=float(max_temp), speed_m_s=float(speed), energy_error=float(error),
                mass_error=float(mass_error), budget_uJ={k: float(v*1e6) for k, v in budget.items()})
