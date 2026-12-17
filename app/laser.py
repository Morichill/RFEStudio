"""Normal-incidence optical absorption and axisymmetric transient laser heating.

The public entry point run(data) returns JSON-compatible values. SI internally
except where indicated in names or in the public interface (see docs/Laser.md).
The optical stage is a scattering recursion, independent of the FDTD worker.
"""
import math
import numpy as np
from scipy.linalg import eigh_tridiagonal, solve_banded
from scipy.special import gammainc, gamma
from optics import sample, ri

_HC = 6.62607015e-34 * 299792458
_Q = 1.602176634e-19
_KB_EV = 1.380649e-23 / _Q
_PI = math.pi


def _num(v, description, low, high):
    if (type(v) not in (float, int) or not math.isfinite(v)
            or not low <= v <= high):
        raise ValueError(f"{description} — введите число от {low:g} до {high:g}.")
    return float(v)


def _beam_shape(u, kind):
    """Unnormalised irradiance at radius u = r / w."""
    x = u*u
    if kind == 'flat':
        return np.asarray(u <= 1, dtype=float)
    if kind == 'anti':
        return -np.expm1(-2*x) * (u <= 1)
    if kind == 'ring':
        return x * np.exp(-2*x)
    if kind == 'gaussian':
        return np.exp(-2*x)
    if kind == 'super':
        return np.exp(-2*x**4)
    raise ValueError("Неизвестный пространственный профиль.")


def _encircled(u, kind):
    """Integral of unnormalised irradiance over a disk of radius u."""
    x = u*u
    if kind == 'flat':
        return _PI*np.minimum(x, 1)
    if kind == 'anti':
        x = np.minimum(x, 1)
        return _PI*(x + np.expm1(-2*x)/2)
    if kind == 'ring':
        return _PI/4*(-np.expm1(-2*x) - 2*x*np.exp(-2*x))
    if kind == 'gaussian':
        return -_PI/2*np.expm1(-2*x)
    if kind == 'super':
        return _PI*gamma(1.25)*gammainc(.25, 2*x**4)/2**.25
    raise ValueError("Неизвестный пространственный профиль.")


def _beam(cfg):
    """Compute beam dimensions and energy with no material assumptions."""
    lam = _num(cfg.get('wavelength'), 'Длина волны, нм', 1, 1e7) * 1e-9
    inp = _num(cfg.get('radius'), 'Радиус пучка, мкм', .001, 1e6)*1e-6
    m2 = _num(cfg.get('m2', 1), 'M²', 1, 1e4)
    f = cfg.get('f', 0)
    if f != 0:
        f = _num(f, 'Фокусное расстояние, мм', 10, 300) / 1000
    dz = _num(cfg.get('defocus', 0), 'Расфокусировка, мм', -1e5, 1e5)/1000
    power = _num(cfg.get('power'), 'Мощность или энергия', 1e-18, 1e18)
    tau = _num(cfg.get('duration'), 'Длительность, нс', 1e-7, 1e13)*1e-9
    mode = cfg.get('mode', 'energy')
    kind = cfg.get('profile', 'gaussian')
    temporal = 'flat' if mode == 'cw' else cfg.get('temporal', 'gaussian')
    if temporal not in ('flat', 'gaussian'):
        raise ValueError('Неизвестная временная огибающая.')
    width = tau * (math.sqrt(_PI/(4*math.log(2))) if temporal == 'gaussian' else 1)
    warnings = []
    if mode == 'energy':
        energy = power * 1e-6
    elif mode in ('peak', 'cw'):
        energy = power * width
    elif mode == 'average':
        rate = _num(cfg.get('rate'), 'Частота, Гц', 1e-9, 1e15)
        if rate*tau > 1+1e-12:
            raise ValueError('Длительность импульса превышает период следования.')
        if temporal == 'gaussian' and rate*tau > 1/4:
            warnings.append('Импульсы могут перекрываться. Вычислена изолированная огибающая.')
        warnings.append('Средняя мощность пересчитана на один импульс. Накопление тепла в серии не учтено.')
        energy = power/rate
    else:
        raise ValueError('Выберите однократный импульс или непрерывное облучение.')
    peak = energy/width
    zin = _PI*inp**2/(m2*lam)
    if f:
        # q at the lens is purely imaginary, s=0 in the Gaussian thin lens equation.
        w0 = inp*f/math.hypot(f, zin)
        focus = f/(1 + (f/zin)**2)
        zr = _PI*w0**2/(m2*lam)
        if dz+focus <= 0:
            raise ValueError('Плоскость образца оказалась перед линзой. Измените расфокусировку.')
        w = w0 * math.hypot(1, dz/zr)
        if inp / f > .2:
            warnings.append('Большой угол фокусировки. Параксиальная модель тонкой линзы может быть неточной.')
        if kind != 'gaussian':
            warnings.append('Фокусировка даёт эквивалентный гауссов радиус. Заданная форма пятна относится к плоскости образца.')
    else:
        w = w0 = inp
        focus, zr = 0., zin
        if dz:
            warnings.append('Без линзы радиус задан на образце. Расфокусировка не применяется.')
    if w < 3*lam:
        warnings.append('Размер пятна сопоставим с длиной волны. Нормальное падение и локальное приближение требуют проверки.')
    if tau < 1e-11:
        warnings.append('Для импульсов короче 10 пс вероятно электронно-решёточное неравновесие. Однотемпературная модель ориентировочная.')
    peak_u = {'ring':math.sqrt(.5), 'anti':1.}.get(kind, 0.)
    # All analytical profiles agree with their infinite integrals at u = 10
    # to machine precision. Include the step of the truncated anti-Gaussian.
    norm = float(_encircled(10., kind))
    area = w*w*norm / float(_beam_shape(peak_u, kind))
    u = np.unique(np.r_[np.linspace(0, 2.5, 301), 1., 1.00001, peak_u])
    profile = np.c_[u*w*1e6, _beam_shape(u, kind)*energy/(norm*w*w)*1e-4].tolist()
    b = dict(waist_um=w0*1e6, focus_mm=focus*1e3, rayleigh_um=zr*1e6,
             radius_um=w*1e6, peak_W=peak, energy_uJ=energy*1e6,
             fluence_J_cm2=energy/area*1e-4, intensity_W_cm2=peak/area*1e-4,
             peak_r_um=peak_u*w*1e6)
    return dict(beam=b, profile=profile, warnings=warnings)


def _optical(nks, d, lam, grids=None):
    """S-matrix recursion. Layer thicknesses, edges and wavelength in metres.

    The normalised flux in a homogeneous layer at z is
    Re[(F+B) conj(N (F-B))]. F and B reference opposite boundaries, so all
    propagation factors are attenuating even inside optically thick metals.
    """
    coef = 2j*_PI/lam
    tail = 0j
    end = 1+0j
    mats = [complex(*v) for v in nks]
    terms = [None]*len(mats)
    for j in reversed(range(len(mats))):
        n = mats[j]
        f = (n-end)/(n+end)
        bot = (f+tail)/(1+f*tail)
        phase = np.exp(coef*n*d[j])
        tail = bot*phase*phase
        terms[j] = (tail, bot, phase)
        end = n
    a = 1+0j
    incoming = 1+0j
    layer_abs, cell_abs = [], []
    for j,n in enumerate(mats):
        top, bot, phase = terms[j]
        f = (a-n)/(a+n)
        forward = incoming*(1+f)/(1+f*top)
        if j == 0:
            R = float(abs((f+top)/(1+f*top))**2)
        incoming = forward*phase
        backward = bot*incoming
        if grids is not None:
            edges = grids[j]
            F = forward*np.exp(coef*n*edges)
            B = backward*np.exp(coef*n*(d[j]-edges))
            flux = ((F+B)*np.conj(n*(F-B))).real
            delta = -np.diff(flux)
            if np.min(delta) < -1e-8:
                raise ArithmeticError('Сбой послойного баланса энергии. Проверьте n и k.')
            absorb = np.maximum(delta, 0) if n.imag else np.zeros_like(delta)
            cell_abs.append(absorb)
            layer_abs.append(float(absorb.sum()))
        a = n
    T = float(abs(incoming*2*a/(a+1))**2)
    if grids is not None:
        residual = 1-R-T-sum(layer_abs)
        if not math.isfinite(residual) or abs(residual)>1e-7:
            raise ArithmeticError('Баланс оптических потоков не сошёлся.')
        return R,T,layer_abs,np.concatenate(cell_abs)
    return R,T,max(0.,1-R-T)


def _z_edges(d, n, k, lam, diff, tau, mesh):
    """Symmetric grid clustered near both interfaces (m)."""
    skin = lam/(4*_PI*k) if k else d
    target = min(d/12, skin/6, math.sqrt(diff*tau)/5, lam/(20*n))/mesh
    # Logarithmic grading limits cost for thick substrates. Hydro/thermal
    # deposition uses exact interface power differences even in thick cells.
    target = max(target,d*1e-11)
    growth = 1+.22/mesh
    m = max(6*mesh,math.ceil(math.log1p(.5*d*(growth-1)/target)/math.log(growth)))
    left = np.expm1(np.arange(m+1)*math.log(growth))
    left *= d*.5/left[-1]
    return np.r_[left, d-left[-2::-1]]


def _radial_mesh(w, maxdiff, t_end, kind, energy, mesh):
    n = 16*mesh
    rad = list(np.arange(4*n+1)/n)
    maxradius = 4+6*math.sqrt(maxdiff*t_end)/w
    step = 1/n
    while rad[-1] < maxradius:
        step *= 1+.23/mesh
        rad.append(rad[-1]+step)
    radii = np.array(rad)
    # Differences of encircled energies give ring-averaged fluence, no
    # quadrature bias at the sharp edge of a disk or an annulus.
    weight = _encircled(radii,kind)/_encircled(10.,kind)
    history = np.maximum(0,np.diff(weight))
    history *= energy/history.sum()
    edge = w*radii
    area = _PI*np.diff(edge**2)
    centres = .5*(edge[1:]+edge[:-1])
    return centres, area, edge, history/area


def _time_steps(tau, gaussian, cool, mesh):
    n = 100*mesh
    if gaussian:
        # A pulse centred at 3 FWHM, negligible truncated tails (<2e-12).
        on = np.linspace(0,6*tau,2*n+1)
        cum = np.array([math.erf(2*math.sqrt(math.log(2))*(t/tau-3)) for t in on])
        cum = (cum-cum[0])/(cum[-1]-cum[0])
    else:
        on = np.linspace(0,tau,n+1)
        cum = on/tau
    fractions = np.diff(cum)
    if cool == 0:
        return on,fractions
    count = min(320*mesh,max(60*mesh,int(25*mesh*math.log1p(cool/tau))))
    tail = np.geomspace(min(tau/1000,cool/count),cool,count)
    times = np.r_[on, on[-1]+tail]
    return times,np.r_[fractions,np.zeros(len(tail))]


def _pulse_train(tau, gaussian, cool, mesh, count, rate):
    """Construct non-overlapping pulses. Each pulse deposits unit integrated weight."""
    span = (6 if gaussian else 1)*tau
    period = 1/rate
    if period < span*(1-1e-12):
        raise ValueError('Период должен быть не короче 6τ для гауссовых импульсов или τ для прямоугольных.')
    period = max(period, span)
    times, weights = [0.], []
    for i in range(count):
        gap = cool if i == count-1 else period-span
        if gap < span*1e-12:
            gap = 0.
        t, w = _time_steps(tau,gaussian,gap,mesh)
        times.extend(t[1:]+period*i)
        weights.extend(w)
    if np.any(np.diff(times) <= 0):
        raise ValueError('Временные масштабы слишком различаются. Проверьте частоту, длительность и охлаждение.')
    return np.asarray(times), np.asarray(weights)


def _diffuse(z_width, capacity, conductivity, abs_cells, times,
             fractions, rear, radial, layer_ids, count, ambient, report=None, cell_energy=None):
    """Finite volumes in (r,z), backwards Euler, insulated outer edge.

    A disk's exact area is the radial mass. Diagonalise the self-adjoint
    radial operator in that weight to reduce every implicit time step to
    independent tridiagonal systems along z. Only material interfaces normal
    to z are allowed. The harmonic interface conductance uses the two half
    widths, so it remains valid on a graded mesh.
    """
    centres, area, edges, fluence = radial
    nz, nr = len(z_width), len(area)
    if nz*nr > 230000:
        raise ValueError('Слишком много тепловых ячеек. Уменьшите детализацию или число слоёв.')
    rad_links = 2*_PI*edges[1:-1] / np.diff(centres)
    rad_diag = (np.r_[0.,rad_links]+np.r_[rad_links,0.])/area
    rad_off = -rad_links/np.sqrt(area[1:]*area[:-1])
    val, vec = eigh_tridiagonal(rad_diag,rad_off,lapack_driver='stev')
    # The exact constant radial eigenfunction has zero eigenvalue.
    val[0] = 0.
    if min(val)<0:
        raise ArithmeticError('Слишком велик контраст радиальных масштабов. Укоротите расчёт охлаждения.')
    basis = vec/np.sqrt(area[:,None])
    if cell_energy is None:
        projected = (basis.T @ (area*fluence))[:,None]*abs_cells[None,:]
        pulse_energy = (area @ fluence)*abs_cells.sum()
    else:
        # Keep both transforms in the same explicit summation order. The
        # bundled ARM BLAS matrix product failed energy closure under QEMU.
        projected = np.einsum('rk,rz->kz', basis, cell_energy, optimize=False)
        pulse_energy = cell_energy.sum()
    conductance = 2/(z_width[1:]/conductivity[1:]+z_width[:-1]/conductivity[:-1])
    g_back = 2*conductivity[-1]/z_width[-1] if rear == 'fixed' else 0
    axial = np.r_[0.,conductance] + np.r_[conductance,g_back]
    mass = capacity*z_width  # heat capacity of each cell per unit transverse area
    diag = axial[None,:] + val[:,None]*(conductivity*z_width)[None,:]
    lower = np.tile(np.r_[-conductance,0.],nr)
    band = np.zeros((3,nr*nz))
    x = np.zeros_like(projected)
    peak, t_peak, pos = 0., 0., 0
    peak_slice = np.zeros(nz)
    max_layers = np.zeros(count)
    # Axial cells belonging to a given layer are contiguous.
    offsets = np.r_[0, np.where(np.diff(layer_ids))[0]+1]
    temperatures = np.zeros_like(x)
    surface = [np.zeros(nr)]
    spatial_peak = [0.]
    removed = 0.
    for step, (a, b, weight) in enumerate(zip(times[:-1],times[1:],fractions)):
        if report and step % 25 == 0:
            report(100*step/len(fractions), 'Теплоперенос')
        dt = b-a
        rhs = x*mass[None,:] + weight*projected
        band[0,1:] = dt*lower[:-1]
        band[1,:] = (mass[None,:]+dt*diag).ravel()
        band[2,:-1] = dt*lower[:-1]
        x = solve_banded((1,1),band,rhs.ravel(),overwrite_b=True,check_finite=False).reshape(nr,nz)
        # Keep this deterministic even on machines with threaded BLAS.
        temperatures = np.einsum('rk,kz->rz',basis,x,optimize=False)
        surface.append(temperatures[:,0].copy())
        max_z = temperatures.max(axis=0)
        max_layers = np.maximum(max_layers,np.maximum.reduceat(max_z,offsets))
        value = float(max_z.max())
        spatial_peak.append(value)
        if value > peak:
            peak,t_peak = value,float(b)
            pos = int(temperatures[:,int(max_z.argmax())].argmax())
            peak_slice = temperatures[pos].copy()
        if g_back:
            removed += float(area @ temperatures[:,-1])*g_back*dt
    stored = float((area @ temperatures) @ mass)
    deposited = float(pulse_energy*np.sum(fractions))
    rel_error = abs(stored+removed-deposited)/deposited if deposited else 0.
    if not math.isfinite(rel_error) or rel_error>.03 or not np.isfinite(peak_slice).all():
        raise ArithmeticError('Не сошёлся тепловой баланс. Уменьшите контраст масштабов по глубине и времени.')
    history = np.c_[times*1e9,ambient+np.asarray(surface)[:,pos],ambient+np.asarray(spatial_peak)].tolist()
    z = np.cumsum(z_width)-z_width*.5
    depth = np.c_[z*1e9,ambient+peak_slice].tolist()
    means = np.bincount(layer_ids,weights=peak_slice*z_width)/np.bincount(layer_ids,weights=z_width)
    public = dict(history=history,depth=depth,peak_K=ambient+peak,time_ns=t_peak*1e9,
                  peak_radius_um=float(centres[pos])*1e6,energy_error=rel_error,
                  absorbed_uJ=deposited*1e6,retained_uJ=stored*1e6,removed_uJ=removed*1e6,
                  cells_z=nz,cells_r=nr)
    return public, ambient+means, ambient+max_layers


def _positive(m, key):
    value = m.get(key)
    if type(value) not in (int,float) or not math.isfinite(value) or value <= 0:
        return None
    return value


def _sigma_model(m):
    if _positive(m,'sigma') and m.get('alphaR') is not None:
        return 'linear'
    if _positive(m,'sigma') and _positive(m,'Ea'):
        return 'activated'
    if m.get('kind') == 'semiconductor' and _positive(m,'Eg'):
        if (m.get('intrinsic') is True and _positive(m,'sigma')) or (
                m.get('sigma') is None and _positive(m,'ni')
                and _positive(m,'mu_n') and _positive(m,'mu_p')):
            return 'intrinsic'
    return 'reference'


def conductivity_at(m, temp_K):
    """S/m. A measured intrinsic sigma anchors the thermal variation at Tref.

    For a missing sigma, use charge times intrinsic density and mobility sum.
    A supplied sigma without alphaR, Ea or the explicit intrinsic flag must not
    implicitly acquire a temperature coefficient.
    """
    t = float(temp_K)
    if not math.isfinite(t) or t <= 0 or t >= (_positive(m,'Tm') or math.inf):
        return None
    tref = _positive(m,'Tref') or 300.
    sigma0 = _positive(m,'sigma')
    if sigma0 and math.isclose(t,tref,abs_tol=1e-10):
        return sigma0
    if not ((_positive(m,'Tmin') or 0.) <= t <= (_positive(m,'Tmax') or math.inf)):
        return None
    mode = _sigma_model(m)
    if mode=='linear':
        den = 1+float(m['alphaR'])*(t-tref)
        return sigma0 / den if den>0 else None
    if mode=='activated':
        expo = m['Ea']/_KB_EV*(1/tref-1/t)
        return sigma0*math.exp(expo) if abs(expo)<400 else None
    if mode=='intrinsic':
        expo = m['Eg']/(2*_KB_EV)*(1/tref-1/t)
        if abs(expo) > 400:
            return None
        anchor = sigma0 or _Q*(m['mu_n']+m['mu_p'])*m['ni']
        return anchor*(t/tref)**1.5*math.exp(expo)
    return None


def _electrical(m, temp, ambient, valid, photon_J, dose, absorbed_per_m3):
    """Thermal DC response, distinct from the limiting excess-carrier signal."""
    eg = _positive(m,'Eg')
    semi = m.get('kind') == 'semiconductor'
    g = None
    photo = None
    mobilities = _positive(m,'mu_n'),_positive(m,'mu_p')
    if semi and eg:
        permitted = photon_J >= eg*_Q
        g = absorbed_per_m3/photon_J if permitted else 0.
        if all(mobilities):
            photo = _Q*sum(mobilities)*dose if permitted else 0.
    mode = _sigma_model(m)
    sigma = _positive(m,'sigma') if mode=='reference' else conductivity_at(m,ambient)
    hot = conductivity_at(m,temp) if valid and mode!='reference' else None
    return dict(sigma=sigma,sigma_hot=hot,sigma_basis=mode,
                G=g,photon_J=photon_J,photon_dose=dose,d_sigma_photo_max=photo)


def _coefficients(m, wavelength_nm, name, warnings):
    from physics_data import optical_slopes
    dn,dk = optical_slopes(m,wavelength_nm)
    reference = _positive(m,'lambda_ref_nm')
    if reference and abs(reference-wavelength_nm)>.01*reference:
        warnings.append(f'{name} • термооптические коэффициенты для {reference:g} нм применены при {wavelength_nm:g} нм. Это приближение.')
    return dn,dk


def _apply_changes(out, layers, physics, nks, d, lam, la, means, peaks, ambient):
    beam = out['beam']
    warnings = out['warnings']
    hot_nks = []
    hot_available = True
    modeled_optical = False
    result = []
    missing = []
    photon_J = _HC/lam
    for j,(layer,m) in enumerate(zip(layers,physics)):
        name = f"{j+1}. {layer.get('name', 'слой')}"
        temp = float(means[j])
        peak = float(peaks[j])
        n,k = nks[j]
        dn,dk = _coefficients(m, lam*1e9,name,warnings)
        pair = m.get('thermo_pair') or {}
        if pair and layer.get('mat')!=pair.get('cold') and (dn is not None or dk is not None):
            warnings.append(f'{name} • термопроизводные взяты из отдельной оптической серии. Проверьте соответствие образца.')
        valid = True
        melting = _positive(m,'Tm')
        if melting and peak>=melting:
            warnings.append(f'{name} • расчётная температура достигла {melting:g} К или выше. Фазовые переходы не моделируются, результат за пределами модели.')
            valid = False
            hot_available = False
        t_min = _positive(m,'Tmin') or 0
        t_max = _positive(m,'Tmax') or math.inf
        if _sigma_model(m)=='activated' and dn is None and dk is None:
            if not t_min<=temp<=t_max:
                warnings.append(f'{name} • средняя температура вне диапазона активационной проводимости.')
        elif ambient<t_min or temp>t_max:
            warnings.append(f'{name} • температурные коэффициенты вне указанного диапазона. Пересчёт свойств отключён.')
            valid = False
            hot_available = False
        elif peak>t_max:
            warnings.append(f'{name} • локальный максимум выше диапазона коэффициентов. Для пересчёта взята средняя температура по толщине.')
        if temp>ambient+150:
            warnings.append(f'{name} • нагрев свыше 150 К, постоянные теплофизические свойства и линейные поправки требуют проверки.')
        if dn is None or dk is None:
            missing.append(name)
        n_hot = n+dn*(temp-ambient) if dn is not None and valid else None
        k_hot = k+dk*(temp-ambient) if dk is not None and valid else None
        if ((n_hot is not None and n_hot<=0) or (k_hot is not None and k_hot<0)):
            warnings.append(f'{name} • линейный пересчёт дал недопустимые n или k. Отключён вывод горячего спектра.')
            n_hot = k_hot = None
            hot_available = False
        hot_nks.append((n if n_hot is None else n_hot,k if k_hot is None else k_hot))
        modeled_optical |= n_hot is not None or k_hot is not None
        fluence = la[j]*beam['fluence_J_cm2']
        power = la[j]*beam['intensity_W_cm2']*1e4
        dose = fluence*1e4/(d[j]*photon_J)
        electrical = _electrical(m,temp,ambient,valid,photon_J,dose,power/d[j])
        if electrical['sigma_basis']=='activated':
            warnings.append(f"{name} • проводимость рассчитана по закону Аррениуса с энергией активации {m['Ea']:g} эВ. Проверьте диапазон температур.")
            if electrical['sigma'] is None:
                electrical['sigma'] = m['sigma']
                warnings.append(f"{name} • в качестве начальной проводимости показано справочное значение при {m.get('Tref',300):g} К.")
        if electrical['sigma_basis']=='intrinsic':
            warnings.append(f'{name} • собственная проводимость оценена при постоянных Eg и подвижностях, без легирования.')
        if electrical['sigma_basis']=='reference' and electrical['sigma'] is not None and m.get('Tref')!=ambient:
            warnings.append(f"{name} • проводимость без температурного коэффициента дана для справочных условий.")
        result.append(dict(name=layer.get('name','Слой'),A=la[j],n=n,k=k,n_hot=n_hot,
                           k_hot=k_hot,mean_K=temp,peak_K=peak,integrated_J_cm2=fluence,
                           absorbed_W_m2=power,thickness_nm=layer['thickness'],
                           mat=layer.get('mat'),dn_dT=dn,dk_dT=dk,**electrical))
    if missing:
        warnings.append('Нет части термооптических коэффициентов. В пересчёте соответствующие n или k приняты неизменными для слоёв '+', '.join(missing)+'.')
    rh,th,ah = None,None,None
    if hot_available and modeled_optical:
        rh,th,ah = _optical(hot_nks,d,lam)
    out.update(layers=result,Rhot=rh,Thot=th,Ahot=ah)


def run(data, *, pulses=1, report=None):
    """Laser API. One sample and an isolated exposure or a pulse train."""
    cfg = data.get('laser',{})
    out = _beam(cfg)
    if data.get('preview'):
        return out
    warnings = out['warnings']
    wavelength = cfg['wavelength']
    lam = wavelength*1e-9
    tau = cfg['duration']*1e-9
    mesh = cfg.get('mesh',1)
    if type(mesh) not in (float,int) or mesh not in (1,2):
        raise ValueError('Детализация должна быть 1 или 2.')
    mesh = int(mesh)
    rear = cfg.get('rear','insulated')
    if rear not in ('fixed','insulated'):
        raise ValueError('Проверьте граничное условие на тыльной стороне.')
    ambient = _num(cfg.get('ambient',300.),'Начальная температура, К',.01,1e5)
    cool = _num(cfg.get('cool',0.),'Время охлаждения, нс',0,1e13)*1e-9
    gaussian = cfg.get('mode','energy')!='cw' and cfg.get('temporal','gaussian')=='gaussian'
    layers = data.get('project',{}).get('layers',[])
    if not 1<=len(layers)<=100:
        raise ValueError('Для лазерного расчёта задайте от 1 до 100 плоских слоёв.')
    if any(v.get('shape','film')!='film' for v in layers):
        raise ValueError('Лазерный расчёт применим только к плоским слоям. Для островков доступен оптический расчёт Meep.')
    if any(v.get('incoherent') for v in layers):
        raise ValueError('Для монохроматического лазера требуется когерентная оптика. Проверьте длину когерентности и отключите усреднение фазы в свойствах слоёв.')
    physics = data.get('physics',[])
    if len(physics)!=len(layers):
        raise ValueError('Укажите теплофизические свойства для каждого слоя.')
    materials = data.get('materials',{})
    nks, d, capacities, conductivities, grids = [], [], [], [], []
    for i,(l,m) in enumerate(zip(layers,physics)):
        label = f"{i+1}. {l.get('name','слой')}"
        if not isinstance(m,dict):
            raise ValueError(f'{label} • укажите теплофизические свойства.')
        rho = _num(m.get('rho'),label+' • плотность, кг/м³',1e-10,1e7)
        cp = _num(m.get('cp'),label+' • удельная теплоёмкость, Дж/(кг·К)',1e-6,1e10)
        conductivity = _num(m.get('kappa'),label+' • теплопроводность, Вт/(м·К)',1e-10,1e8)
        thickness = _num(l.get('thickness'),label+' • толщина, нм',1e-4,1e10)*1e-9
        material = l['mat']
        if isinstance(material,str):
            if material in materials:
                material = materials[material]
            else:
                if not material.startswith(('ec:','user:')) and not ri.details(material)['has_k']:
                    warnings.append(f'{label} • нет k, принято k = 0. Прямое поглощение этого слоя не моделируется.')
                material = dict(id=material)
        n,k = sample(material,[wavelength])[0]
        nks.append((n,k))
        d.append(thickness)
        capacities.append(rho*cp)
        conductivities.append(conductivity)
        grids.append(_z_edges(thickness,n,k,lam,conductivity/(rho*cp),tau,mesh))
    if sum(d)*1e6 > .25*out['beam']['rayleigh_um']:
        warnings.append('Толщина образца сравнима с длиной Рэлея. Изменение радиуса пучка в толще образца не учтено.')
    optical_delay = 2*sum(v[0]*h for v,h in zip(nks,d))/299792458
    if optical_delay > tau/10:
        warnings.append('Время обхода слоёв сравнимо с длительностью экспозиции. Запаздывание и спектральная ширина импульса не учитываются.')
    R,T,la,omega = _optical(nks,d,lam,grids)
    out.update(R=R,T=T,A=sum(la),wavelength=wavelength)
    if sum(la)<1e-12:
        warnings.append('Практически нет поглощения на выбранной длине волны. Проверьте значения коэффициента экстинкции k.')
    if type(pulses) is not int or not 1 <= pulses <= 32:
        raise ValueError('Допустимо от 1 до 32 импульсов.')
    if pulses > 1:
        if cfg.get('mode') == 'cw':
            raise ValueError('Выберите импульсный режим излучения.')
        rate = _num(cfg.get('rate'), 'Частота, Гц', 1e-9, 1e15)
        times,fractions = _pulse_train(tau,gaussian,cool,mesh,pulses,rate)
        warnings[:] = [s for s in warnings if not s.startswith('Средняя мощность пересчитана')]
        warnings.append('Оптические свойства неизменны. Энергия нагрева дана за серию, параметры пучка и фотогенерация — за один импульс.')
        out.update(pulses=pulses, rate_Hz=rate, incident_uJ=pulses*out['beam']['energy_uJ'])
    else:
        times,fractions = _time_steps(tau,gaussian,cool,mesh)
    layer_ids = np.repeat(np.arange(len(layers)),[len(g)-1 for g in grids])
    dz = np.concatenate([np.diff(g) for g in grids])
    capacity = np.array(capacities)[layer_ids]
    conductivity = np.array(conductivities)[layer_ids]
    diff = conductivity/capacity
    radial = _radial_mesh(out['beam']['radius_um']*1e-6,float(diff.max()),times[-1],
                          cfg.get('profile','gaussian'),out['beam']['energy_uJ']*1e-6,mesh)
    heat,means,peaks = _diffuse(dz,capacity,conductivity,omega,times,fractions,rear,
                                radial,layer_ids,len(layers),ambient,report)
    out.update(heat)
    if out['energy_error']>.0001:
        warnings.append('Невязка теплового баланса больше 0,01 %. Проверьте сетку и время расчёта.')
    _apply_changes(out,layers,physics,nks,d,lam,la,means,peaks,ambient)
    return out
