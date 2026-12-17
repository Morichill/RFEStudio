"""Steady-state n-Si, ionized impurity scattering and BGK lattice thermalization.

Borzdov et al. (2023), doi:10.21883/FTP.2023.01.54925.4425, equations
(7), (11), (13), (15). See docs/Transport.md for derivation and limitations.
Internal quantities are SI except kinetic energies in eV.
"""
import math
import numpy as np
from scipy.constants import e, epsilon_0, m_e, hbar, k
from scipy.special import roots_legendre

MODELS = ('borzdov', 'ridley', 'bh')
LIMITS = dict(field=(700, 0, 10000), density=(1e17, 1e15, 1e18), temp=(300, 200, 500),
              probe=(10, 0.1, 1000), particles=(8192, 512, 32768), count=(15, 2, 41),
              seed=(42, 0, 2147483647), mu300=(1400, 200, 1600), power=(2.3, 0, 3),
              alpha=(0.5, 0, 1), mass=(0.36, 0.2, 0.5), eps=(11.7, 8, 16))
RANGES = dict(field=(0, 3000), density=(1e15, 1e18), temp=(200, 500))


def _settings(d):
    axis, model = d.get('axis', 'density'), d.get('model', 'borzdov')
    if axis not in tuple(RANGES) or model not in MODELS[:2]:
        raise ValueError('Выберите ось серии и метод разыгрывания угла.')
    out = dict(axis=axis, model=model)
    bounds = LIMITS[axis][1:]
    for key, (default, lo, hi) in dict(LIMITS, low=(RANGES[axis][0], *bounds),
                                       high=(RANGES[axis][1], *bounds)).items():
        v = d.get(key, default)
        if type(v) not in (int, float) or not lo <= v <= hi:
            raise ValueError(f'{key} — допустимы значения от {lo:g} до {hi:g}.')
        if key in ('seed', 'count', 'particles'):
            if int(v) != v:
                raise ValueError(f'{key} должно быть целым числом.')
            v = int(v)
        out[key] = v
    if out['low'] >= out['high']:
        raise ValueError('Конец диапазона должен превышать начало.')
    return out


class Gas:
    def __init__(self, d):
        self.n = n = d['density'] * 1e6
        self.f = d['field'] * 100
        self.t = k * d['temp'] / e
        self.m = m = d['mass'] * m_e
        self.alpha = a = d['alpha']
        self.mu_lat = d['mu300'] * 1e-4 * (300 / d['temp'])**d['power']
        self.spacing = n**(-1/3)
        eps = d['eps'] * epsilon_0
        beta2 = e * n / (eps * self.t)
        coulomb = e*e / (4*np.pi*eps)
        self.g0 = 8*m*e / (hbar*hbar*beta2)
        self.l0 = n*self.spacing*4*np.pi*(2*m*coulomb / (hbar*hbar*beta2))**2
        # The total Ridley rate is bounded by both v/a and v*n*sigma_BH.
        # With g=g0*E*(1+alpha*E), sigma_BH proportional to (1+h*g)/(1+g),
        # the latter rate peaks at g=1/(1-2*h). Their crossing gives a tighter
        # majorant if above this peak. For no crossing use the asymptotic maximum speed.
        h = 4*a / self.g0
        if h >= .5:
            raise ValueError('Параметры зоны вне диапазона расчёта частоты столкновений.')
        peak = 1/(1-2*h)
        cross = (self.l0-1)/(1-self.l0*h) if h*self.l0 < 1 else 0
        g = max(peak, cross)
        v = math.sqrt(2*e*g/(m*self.g0*(1+h*g)))
        self.ceiling = 1.0000001 * v/self.spacing * self.l0*(1+h*g)/(1+g)
        if h*self.l0 >= 1:
            self.ceiling = 1.0000001 * math.sqrt(e/(2*m*a))/self.spacing
        self.v2 = 2*e/m
        # One energy grid per material, shared by all three moment calculations.
        self.en = u = self.t * np.geomspace(1e-7, 1e5, 360)
        self.dos = u*np.sqrt(u*(1+a*u))*(1+2*a*u)  # includes dE per d(log E)
        self.speed2 = self.v2*u*(1+a*u)/(1+2*a*u)**2
        w = self.weights(self.t)
        self.thermal = w @ u
        self.nu = (w @ self.speed2)/(3*self.t*self.mu_lat)

    def weights(self, t):
        p = self.dos*np.exp(-self.en/t)
        return p/p.sum()

    def rates(self, en):
        z = en*(1+self.alpha*en)
        g = self.g0*z
        u = 1+2*self.alpha*en
        lam = self.l0*u*u/(1+g)
        speed = np.sqrt(self.v2*z)/u
        return g, lam, speed/self.spacing * (-np.expm1(-lam)), speed/self.spacing * lam


def _joint(x, lam):
    """Right hand side of Eq. 15, using x=pi*b^2/sigma_BH."""
    return ((1-x)*np.exp(-lam*x)*(-np.expm1(-lam*(1-x)))/(-np.expm1(-lam)))


def _cos(model, g, lam, r1, r2):
    if model == 'bh':
        x = r1
    elif model == 'ridley':
        x = -np.log1p(-r1*(-np.expm1(-lam)))/lam
    else:
        # Solve the monotone equation in scaled impact area. From h(x) <=
        # exp(-lambda*x), the inverse has the upper bound -log(r1*r2)/lambda.
        r = np.maximum(1e-300, r1*r2)
        hi = np.minimum(1., -np.log(r)/lam)
        lo = np.zeros_like(hi)
        for _ in range(32):
            mid = (lo+hi)*.5
            right = _joint(mid, lam) > r
            hi = np.where(right, hi, mid)
            lo = np.where(right, mid, lo)
        x = (lo+hi)*.5
    return np.clip(1-2*(1-x)/(1+g*x), -1, 1)


_quad, _weight = roots_legendre(64)
_quad = (_quad+1)/2
_weight = _weight/2


def _angular(g, lam):
    """E[1-cos(theta)] using a survival integral in y = 1-cos(theta)."""
    g, lam = np.atleast_1d(g)[:, None], np.atleast_1d(lam)[:, None]
    span = np.log1p(g)
    z = _quad*span
    y = 2*np.expm1(z)/g
    jac = 2*span*np.exp(z)/g*_weight
    x = (1-y*.5)/np.exp(z)
    h = _joint(x, lam)
    # P(U1 U2 < h) = h(1-log h). Near h=1 use log1p for small tails.
    joint_cdf = 1-h+h*np.log(np.maximum(h, 1e-300))
    ridley_cdf = -np.expm1(-lam*x)/(-np.expm1(-lam))
    return np.array([np.sum(jac*p, axis=1) for p in (joint_cdf, ridley_cdf, x)])


def _moments(gas):
    g, lam, rate_r, rate_bh = gas.rates(gas.en)
    tr = _angular(g, lam)*np.array([rate_r, rate_r, rate_bh])
    kernels = gas.speed2 / (gas.nu+tr)
    cold = kernels @ gas.weights(gas.t)/(3*gas.t)
    result = []
    for kernel, mu0 in zip(kernels, cold):
        # Thermal closure for finite fields. Balance power input F * v_d
        # against energy relaxation by complete lattice resets.
        def balance(te):
            w = gas.weights(te)
            mu = (w @ kernel)/(3*te)
            avg = w @ gas.en
            return avg-gas.thermal-mu*gas.f**2/gas.nu, mu, avg
        low, high = gas.t, gas.t*2
        while balance(high)[0] < 0:
            high *= 2
            if high > 1000*gas.t:
                raise ValueError('Слишком сильный разогрев. Уменьшите поле.')
        for _ in range(32):
            te = .5*(low+high)
            diff, mu, avg = balance(te)
            if diff > 0:
                high = te
            else:
                low = te
        if not gas.f:
            te, mu, avg = gas.t, mu0, gas.thermal
        result.append(dict(mu=mu*1e4, mu0=mu0*1e4, drift=mu*gas.f,
                           energy=avg*1000, temp_e=te*e/k, sigma=e*gas.n*mu))
    return result


def _flights(gas, model, pairs, rng):
    """Stationary, continuous-time Monte Carlo, paired opposite initial momenta.

    Renewal at the last lattice collision gives an exponential age. Sample each
    path only from that reset until observation. Elastic collisions use thinning
    with a global majorant and exact field propagation between candidates.
    """
    a = gas.alpha
    # Invert the thermal Kane DOS in sqrt(E/kT), uniform fine grid.
    z = np.linspace(0, 8, 4097)
    w = z*z*np.sqrt(1+a*gas.t*z*z)*(1+2*a*gas.t*z*z)*np.exp(-z*z)
    cdf = np.cumsum(np.r_[0., w[1:]+w[:-1]])
    E = gas.t*np.interp(rng.random(pairs), cdf/cdf[-1], z)**2
    # Scaled momentum p/sqrt(2*m*e), positive along the electron force.
    p = np.sqrt(E*(1+a*E))
    parallel = p*rng.uniform(-1, 1, pairs)
    long = np.stack((parallel, -parallel))
    trans2 = np.stack([np.maximum(0, p*p-parallel*parallel)]*2)
    remain = rng.exponential(1/gas.nu, pairs)
    active = np.arange(pairs)
    scale = gas.f*math.sqrt(e/(2*gas.m))
    count, total = 0, 0
    while active.size:
        total += active.size
        if total > 5_000_000:
            raise ValueError('Слишком много столкновений. Уменьшите число частиц.')
        dt = rng.exponential(1/gas.ceiling, active.size)
        long[:, active] += scale*np.minimum(dt, remain[active])
        remain[active] -= dt
        active = active[remain[active] > 0]
        if not active.size:
            break
        q = long[:, active]**2+trans2[:, active]
        en = 2*q/(1+np.sqrt(1+4*a*q))
        g, lam, rate, _ = gas.rates(en)
        if np.any(rate > gas.ceiling):
            raise ArithmeticError('Ошибка верхней границы частоты рассеяния.')
        side, j = np.nonzero(rate > gas.ceiling*rng.random(active.size))
        if not j.size:
            continue
        count += j.size
        r = rng.random((3, active.size))
        c = _cos(model, g[side, j], lam[side, j], r[0, j], r[1, j])
        idx = side, active[j]
        s = np.sqrt(np.maximum(0, trans2[idx]*(1-c*c)))
        new = c*long[idx]+(1-2*side)*s*np.cos(2*np.pi*r[2, j])
        long[idx] = new
        trans2[idx] = np.maximum(0, q[side, j]-new*new)
    q = long**2+trans2
    en = 2*q/(1+np.sqrt(1+4*a*q))
    drift = (np.sqrt(gas.v2)*long/(1+2*a*en)).mean(axis=0)
    energy = 1000*en.mean(axis=0)
    return dict(pairs=pairs, collisions=count, drift=drift.mean(),
                drift_se=drift.std(ddof=1)/math.sqrt(pairs), energy=energy.mean(),
                energy_se=energy.std(ddof=1)/math.sqrt(pairs),
                mu=drift.mean()*1e4/gas.f if gas.f else None)


def run(d):
    cfg = _settings(d)
    gas = Gas(cfg)
    rng = np.random.default_rng(cfg['seed'])
    n = cfg['particles']
    probe = cfg['probe']*.001
    g, lam, r, b = gas.rates(probe)
    angles = []
    r1, r2 = rng.random((2, n))
    for model in MODELS:
        cos = _cos(model, g, lam, r1, r2)
        hist, edges = np.histogram(np.arccos(cos), bins=72, range=(0., np.pi), density=True)
        angles.append(hist)
    hist = np.column_stack(((edges[:-1]+edges[1:])*0.5, *angles))
    moment = _angular(g, lam)[:, 0]
    mc = _flights(gas, cfg['model'], n//2, rng)
    ref = _moments(gas)
    sweep = []
    space = np.geomspace if cfg['axis'] == 'density' else np.linspace
    for value in space(cfg['low'], cfg['high'], cfg['count']):
        pt = Gas({**cfg, cfg['axis']: value})
        sweep.append(dict(x=value, values=_moments(pt)))
    warns = []
    if n % 2:
        warns.append('Для парных пролётов взято ближайшее меньшее чётное число частиц.')
    if cfg['field'] and abs(mc['drift']) < 4*mc['drift_se']:
        warns.append('Дрейф слабо различим на фоне шума. Увеличьте ансамбль или используйте μ₀.')
    if max([v['temp_e'] for v in ref]+[v['temp_e'] for p in sweep for v in p['values']]) > 650:
        warns.append('Сильный разогрев выходит за пределы простой модели рассеяния на решётке.')
    if max(cfg['field'], cfg['high'] if cfg['axis']=='field' else 0) > 2500:
        warns.append('В сильном поле необходимы явные междолинные переходы. Насыщение скорости не калибровано.')
    return dict(settings=cfg, models=MODELS, reference=ref, mc=mc, sweep=sweep,
                histogram=hist.tolist(), moments=moment.tolist(), rates=[r, r, b],
                lattice_rate=gas.nu, debye_nm=1e9*math.sqrt(cfg['eps']*epsilon_0*gas.t/(gas.n*e)),
                warnings=warns)
