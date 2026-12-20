"""Planar photoacoustics and a separate, downstream single-species aerosol parcel (SI)."""
import numpy as np
from scipy.constants import k, hbar, e, c
from laser import _num

LIMITS = {
    'acoustic': dict(gamma=(0, 10), sound=(100, 30000), range_mm=(0, 1000),
                     receiver=(.01, 200), medium=(.01, 200), speed=(100, 30000)),
    'aerosol': dict(height_um=(.01, 1e6), span_ns=(.01, 1e8), cooling_ns=(.01, 1e8),
                    expansion=(0, 1e5), sigma=(.001, 10), sticking=(0, 1),
                    deposit=(0, 1e5), fill=(.001, .3), substrate=(1, 5),
                    eps=(1, 50), plasma=(.1, 50), damping=(.001, 5), surface=(0, 5e6))
}


def validate(cfg):
    for name, bounds in LIMITS.items():
        if name not in cfg:
            continue
        opt = cfg[name]
        if 'volume' not in cfg or not isinstance(opt, dict):
            raise ValueError('Для фотоакустики и наночастиц включите объёмную плазму.')
        for key, limits in bounds.items():
            _num(opt.get(key), key, *limits)
        if name == 'aerosol' and opt.get('steps') not in (256, 512, 1024):
            raise ValueError('Для роста частиц выберите 256, 512 или 1024 шага.')


def acoustic(opt, times, widths, heat, gpu, report):
    """heat[j,z] in J/m² deposited uniformly in each time-depth rectangle."""
    delays = np.r_[0., widths.cumsum()]/opt['sound']
    offset = opt['range_mm']*1e-3/opt['speed']
    trans = 2*opt['medium']/(opt['medium']+opt['receiver'])
    j, z = np.nonzero(heat)
    start = times[j]+delays[z]
    duration = np.diff(times)[j]
    crossing = np.diff(delays)[z]
    scale = .5*opt['gamma']*trans*heat[j,z]/(widths[z]*duration)
    stop = float(np.max(start+duration+crossing, initial=0)) or times[-1]+delays[-1]
    # Uniform samples for the FFT. Each source gives a trapezoid at the detector.
    t = np.linspace(0, stop, 2049)
    pressure = np.zeros_like(t)
    batch = 8192 if gpu else 512
    for a in range(0, len(j), batch):
        report(99, 'Фотоакустика · прямой сигнал')
        sl = slice(a, a+batch)
        block = np.column_stack((start[sl], duration[sl], crossing[sl], scale[sl]))
        if gpu:
            pressure += gpu.run('acoustic', len(t), [len(block), t[1]], [block], len(t))
        else:
            x = t[:, None]-block[:, 0]
            overlap = np.minimum(x, block[:, 1])-np.maximum(0., x-block[:, 2])
            pressure += np.sum(np.maximum(0., overlap)*block[:, 3], axis=1)
    integral = .5*opt['gamma']*trans*heat.sum()/opt['sound']
    error = abs(np.sum(pressure)*t[1]-integral)/max(integral, 1e-300)
    # Zero padding for smoother display, relative power includes DC.
    power = abs(np.fft.rfft(pressure, 8192))**2
    freq = np.fft.rfftfreq(8192, t[1])
    cutoff = None
    if power[0]:
        power /= power[0]
        below = np.flatnonzero(power <= .5)
        if below.size:
            i = below[0]
            cutoff = float(np.interp(.5, power[i-1:i+1][::-1], freq[i-1:i+1][::-1])*1e-6)
    return dict(wave=np.column_stack(((t+offset)*1e9, pressure)).tolist(),
                spectrum=np.column_stack((freq*1e-6, power)).tolist(),
                peak_Pa=float(pressure.max()), peak_ns=float((offset+t[pressure.argmax()])*1e9) if pressure.any() else None,
                cutoff_MHz=cutoff, integral_error=float(error), heat_J_m2=float(heat.sum()))


def coating(opt, radii, weights, thickness, gpu):
    """Volume-weighted dipole factors in air and coherent normal incidence."""
    wl = np.arange(350., 1001.)
    energy = 2*np.pi*hbar*c/e*1e9/wl
    if weights.size:
        damping = opt['damping']+hbar/e*opt['surface']/radii
        if gpu:
            factors = gpu.run('dipoles', len(wl), [len(weights), opt['eps'], opt['plasma']**2],
                              [energy, damping, weights], 2*len(wl)).reshape(-1, 2)
            beta = factors[:,0]+1j*factors[:,1]
        else:
            w = energy[:,None]
            eps = opt['eps']-opt['plasma']**2/(w*(w+1j*damping))
            beta = np.sum(weights*(eps-1)/(eps+2), axis=1)
    else:
        beta = np.zeros_like(wl)
    f = opt['fill']*beta
    n = np.sqrt((1+2*f)/(1-f)+0j)
    ns = opt['substrate']
    r1, r2 = (1-n)/(1+n), (n-ns)/(n+ns)
    phase = np.exp(2j*np.pi*n*thickness*1e9/wl)
    den = 1+r1*r2*phase**2
    R = abs((r1+r2*phase**2)/den)**2
    T = ns*abs((1+r1)*(1+r2)*phase/den)**2
    if not np.isfinite(R+T).all() or np.max(R+T) > 1+1e-9:
        raise ArithmeticError('Нарушена пассивность покрытия.')
    return np.column_stack((wl, R, T, np.maximum(0, 1-R-T), n.real, n.imag)).tolist()


def aerosol(opt, mass, area, atom, rho, tb, latent, ambient, gpu, report):
    """Cooling parcel at prescribed temperature. One cohort per nucleation time."""
    steps = int(opt['steps'])
    dt = opt['span_ns']*1e-9/steps
    height = opt['height_um']*1e-6
    volume = atom/rho
    sigma, alpha = opt['sigma'], opt['sticking']
    if gpu:
        raw, (counts, volumes) = gpu.parcel(steps, [mass, area, atom, rho, tb, latent, ambient,
            dt, height, opt['expansion'], opt['cooling_ns']*1e-9, alpha, sigma, opt['deposit']], report)
        vapor, suspended, deposited = raw[-1, 1:4]
        limited = int(raw[:, 9].sum())
        history = [[0., float(tb), mass*1e15, 0., 0.]]
        history.extend(np.column_stack((np.arange(1, steps+1)*dt*1e9, raw[:,0], raw[:,1:4]*1e15)).tolist())
    else:
        counts = volumes = np.array([])
        number, radius = np.zeros((2, steps))
        vapor, deposited = mass, 0.
        history = [[0., float(tb), mass*1e15, 0., 0.]]
        sizes, amounts = [], []
        limited = 0
        for i in range(steps):
            if i % 64 == 0:
                report(99, 'Конденсация и осаждение наночастиц')
            time = (i+.5)*dt
            depth = height+opt['expansion']*time
            cell = depth*area
            T = ambient+(tb-ambient)*np.exp(-time/(opt['cooling_ns']*1e-9))
            kt = k*T
            sat = 101325*np.exp(latent*atom/k*(1/tb-1/T))
            p = vapor*kt/(atom*cell)
            if p > sat and alpha and vapor > 1e-230:
                log_s = np.log(p)-np.log(101325)-latent*atom/k*(1/tb-1/T)
                critical = 2*sigma*volume/(kt*max(log_s, 1e-20))
                barrier = 4*np.pi*sigma*critical**2/(3*kt)
                rate = alpha*volume*(p/kt)**2*np.sqrt(2*sigma/(np.pi*atom))*np.exp(-barrier)
                radius[i] = max(critical, (3*volume/(4*np.pi))**(1/3))
                # Ignore subnormal cohort weights before cubing SI radii.
                births = rate*cell*dt
                number[i] = births if births > 1e-200 else 0.
                dr = dt*alpha*(p-sat)*np.sqrt(atom/(2*np.pi*kt))/rho
                old = radius[:i]**3
                change = (radius[:i]+dr)**3-old
                demand = 4*np.pi*rho/3*(number[:i]@change+number[i]*radius[i]**3)
                available = vapor*(1-sat/p)
                ratio = min(1., available/demand) if demand else 1.
                limited += int(ratio < 1.)
                number[i] *= ratio
                radius[:i] = np.cbrt(old+ratio*change)
                vapor = max(0., vapor-ratio*demand)
            r, count = radius[:i+1], number[:i+1]
            caught = count*(-np.expm1(-opt['deposit']*dt/depth))
            count -= caught
            deposited += 4*np.pi*rho/3*(caught@r**3)
            suspended = 4*np.pi*rho/3*(count@r**3)
            # Group deposits by log diameter without growing deposited particles.
            active = caught > 1e-240
            if active.any():
                sizes.append(r[active])
                amounts.append(caught[active])
            history.append([(i+1)*dt*1e9, float(T), vapor*1e15, suspended*1e15, deposited*1e15])
        if sizes:
            r, count = np.concatenate(sizes), np.concatenate(amounts)
            edges = np.geomspace(r.min()*.999, r.max()*1.001, 129)
            ids = np.searchsorted(edges, r)-1
            counts = np.bincount(ids, count)
            volumes = np.bincount(ids, count*r**3)
    error = abs(vapor+suspended+deposited-mass)/max(mass, 1e-300)
    if not np.isfinite(error) or error > 1e-8:
        raise ArithmeticError('Нарушен баланс массы наночастиц.')
    radii = weights = np.array([])
    histogram = []
    if counts.any():
        if abs(volumes.sum()*4*np.pi*rho/3-deposited) > 1e-8*max(mass, 1e-300):
            raise ArithmeticError('Нарушен баланс осаждённой фракции.')
        keep = counts > 0
        counts, volumes = counts[keep], volumes[keep]
        radii = np.cbrt(volumes/counts)
        weights = volumes/volumes.sum()
        histogram = np.column_stack((2e9*radii, counts/area, weights)).tolist()
    thickness = deposited/(area*rho*opt['fill'])
    return dict(history=history, histogram=histogram, thickness_nm=float(thickness*1e9),
                deposited_pg=float(deposited*1e15), mass_error=float(error), limited=limited,
                latent_J=float((mass-vapor)*latent), count_m2=float(sum(row[1] for row in histogram)),
                optics=coating(opt, radii, weights, thickness, gpu))
