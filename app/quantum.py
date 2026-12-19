"""Nonrelativistic Fermi sea, state availability and charge-changing resonances."""
import numpy as np
from scipy.constants import k, e, h, c
from scipy.special import expit
from dense import FERMI, eos

CM = h*c*100
COLD = .6*k*FERMI
FUGACITY = 4/(3*np.sqrt(np.pi))


def cold(column, length, gpu=None):
    """Zero-temperature energy in J/m². Column counts free electrons/m²."""
    if gpu:
        n = len(column)
        return gpu.run('sea', n, [COLD], [column, length], n)
    return COLD*column*(column/length)**(2/3)


def eta(tf, temp):
    """Reduced chemical potential at fixed density, including both spin states."""
    theta = eos()[1]
    v = np.divide(temp, tf, out=np.full_like(temp, 1.e100, dtype=float), where=tf > 0)
    index = np.interp(v, theta, np.arange(len(theta)))
    mid = 80.-100.*index/(len(theta)-1)
    v = np.maximum(v, 1.e-100)
    return np.where(v < theta[0], 1./v-np.pi**2*v/12.,
                    np.where(v > theta[-1], np.log(FUGACITY)-1.5*np.log(v), mid))


def impact(mu):
    """Average both vacancies over an exponential excess with equal sharing."""
    a = np.exp(np.clip(mu, -10., 350.))
    return np.where(mu < -10., 1.-(4./3.)*np.exp(np.minimum(mu, -10.)),
                    2.*(np.log1p(a)-a/(1.+a))/a/a)


def collision(mu, tf_over_t, jump):
    """Constant collision strength integral, normalized by the Maxwell limit."""
    # log(1+exp(mu))-log(1+exp(mu-jump)), without cancellation at large mu.
    delta = np.minimum(np.maximum(mu, 0.), jump)
    logdiff = delta+np.log1p(np.exp(-abs(mu)))-np.log1p(np.exp(-abs(mu-jump)))
    norm = FUGACITY*tf_over_t**1.5*(-np.expm1(-jump))
    return np.divide(logdiff, norm, out=np.ones_like(mu), where=mu >= -16.)


def photo_vacancy(gas, excess):
    """Final electron availability, excess in J, shape (bands, cells)."""
    cap = 1.5*k*gas.ne*gas.length
    classical = np.divide(gas.ee, cap, out=np.zeros_like(cap), where=cap > 0)
    from dense import temperature
    temp = np.maximum(temperature(classical, gas.ne), 1.)
    tf = FERMI*gas.ne**(2/3)
    if gas.gpu:
        logs, _ = eos()
        return gas.gpu.run('vacancy', excess.size, [len(temp), len(logs), k],
                           [tf, temp, excess], excess.size, gas.gpu.fermi_table(True)).reshape(excess.shape)
    return expit(excess/(k*temp)-eta(tf, temp))


def validate(cfg, levels, opt):
    for name in ('cold', 'pauli'):
        if type(cfg.get(name, False)) is not bool:
            raise ValueError('Давление и блокировка задаются переключателями.')
    rows = cfg.get('auto', [])
    if not isinstance(rows, list) or len(rows) > 8:
        raise ValueError('Допускается до восьми каналов автоионизации.')
    if not rows:
        return
    if ('adas' in cfg or cfg.get('branches') or any(any(r[4:]) for r in opt.get('capture', []))):
        raise ValueError('Для явных резонансов отключите ACD и ветви каскадов. Оставьте таблицу RR с нулевыми DR или пустое поле.')
    weights = dict(levels)
    # Register all resonances first. A daughter may itself autoionize.
    for row in rows:
        if (not isinstance(row, list) or len(row) not in (9, 10)
                or any(type(x) not in (int, float) or not 0 <= x <= 1e15 for x in row)):
            raise ValueError('Для каждого канала автоионизации нужны девять чисел и при необходимости Υ.')
        weights.setdefault(tuple(row[:2]), row[2])
    exits, lines, resonances = set(), set(), set()
    for row in rows:
        z, w, ga, parent, gp, aa, final, ar, width = row[:9]
        strength = row[9] if len(row) == 10 else 0.
        if (z not in (0, 1, 2) or not 0 < w <= 1e8 or (z, w) in levels
                or (z, final) not in weights or (parent and (z+1, parent) not in levels)
                or not all(1 <= g <= 1000 and g == int(g) for g in (ga, gp))
                or weights.setdefault((z, w), ga) != ga or weights.setdefault((z+1, parent), gp) != gp
                or not aa+ar or strength > 1e4 or (not ar and (width or strength)) or w <= final):
            raise ValueError('Проверьте заряд 0–2, энергии, веса, выходы Aa и Ar, родительский и конечный уровни.')
        resonances.add((z, w))
        for rate, dest, seen in ((aa, parent, exits), (ar, final, lines)):
            if rate:
                if (z, w, dest) in seen:
                    raise ValueError('Выход резонанса повторён. Для дополнительной ветви обнулите уже заданную скорость.')
                seen.add((z, w, dest))
    if len(weights) > 8 or {v[:2] for v in exits} != resonances:
        raise ValueError('До восьми уровней вместе с родителями и резонансами. Для каждого резонанса укажите Aa > 0.')


class Quantum:
    def __init__(self, cfg):
        self.cold = cfg.get('cold', False)
        self.pauli = cfg.get('pauli', False)
        self.rows = cfg.get('auto', [])
        self.active = bool(self.cold or self.pauli or self.rows)
        self.peak = 0.
        self.yields = np.zeros((len(self.rows), 6))
        self.history = []
        self.limited = 0

    def sample(self, gas, time):
        pressure = energy = 0.
        if self.cold:
            u = gas.sea()
            energy = (u@gas.area)*1e12
            pressure = np.max((2/3)*u/gas.length)*1e-6
            self.peak = max(self.peak, pressure)
        self.history.append([time*1e9, pressure, energy, *self.yields.ravel().tolist()])

    def result(self):
        return dict(history=self.history, peak_MPa=self.peak, limited=self.limited, auto=self.rows,
                    cold=self.cold, pauli=self.pauli)

    def resonances(self, gas, dt, radiation, profiles):
        """Joint backward Euler for all parents, resonances and radiative daughters."""
        from spatial import line_profile
        from excitation import advance
        cr = gas.cr
        specs = []
        weights = {(row[5], row[i]): row[i+2] for row in cr.rows for i in (0, 1)}
        weights.update({(r[0], r[1]): r[2] for r in self.rows})
        for z, w, ga, parent, gp, aa, final, ar, _, *strength in self.rows:
            specs.append([cr.index[z, w], cr.index[z+1, parent], cr.index[z, final],
                          ga/gp, aa, ar, (w-parent)*CM-gas.threshold[int(z)]*e,
                          (w-final)*CM, (strength or [0.])[0], weights[z, final], ga, int(z)])
        t = np.maximum(1., gas.temp)
        tf = FERMI*gas.ne**(2/3)
        # The lowered continuum changes resonance energies. Keep vacuum
        # binding energies in the inventory and exchange the shift with ions.
        delta = cr.continuum.shift(gas)*e
        n, m = cr.values.shape
        if gas.gpu:
            theta = eos()[1] if self.pauli else []
            stride = m+5*len(specs)
            y = gas.gpu.run('resonances', n, [m, len(specs), len(theta), dt, k, FUGACITY],
                            [specs, np.column_stack((cr.values, t, tf, gas.ne, delta))],
                            stride*n, gas.gpu.fermi_table(self.pauli)).reshape(n, stride)
            after = y[:, :m]
            counts = y[:, m:].reshape(n, -1, 5)
        else:
            mu = eta(tf, t) if self.pauli else None
            edges = []
            for a, p, b, ratio, aa, ar, energy, jump, strength, gl, gu, z in specs:
                x = (max(0., energy)+delta[:, z])/(k*t)
                if self.pauli:
                    f, vacant = expit(mu-x), expit(x-mu)
                else:
                    f, vacant = FUGACITY*(tf/t)**1.5*np.exp(-x), 1.
                common = strength*8.629e-12*gas.ne/np.sqrt(t)
                d = jump/(k*t)
                if self.pauli:
                    common *= collision(mu, tf/t, d)
                edges.extend(((p, a, aa*ratio*f), (a, p, aa*vacant), (a, b, ar),
                              (b, a, common*np.exp(-d)/gl), (a, b, common/gu)))
            after = advance(cr.values, edges, dt)
            counts = np.column_stack([dt*after[:, i]*rate for i, _, rate in edges]).reshape(n, -1, 5)
        if not np.isfinite(after).all() or np.any(after < 0.) or not np.isfinite(counts).all():
            raise ArithmeticError('Неустойчивая кинетика резонансов. Уменьшите шаг.')
        # Positive net capture consumes free electrons and their resonant energy.
        net = counts[:, :, 0]-counts[:, :, 1]
        excitations = counts[:, :, 3]-counts[:, :, 4]
        shifts = np.sum(net*delta[:, [s[-1] for s in specs]], axis=1)
        work = np.sum(net*np.array(specs)[:, 6]+excitations*np.array(specs)[:, 7], axis=1)+shifts
        cost = work.copy()
        old = gas.pop[:, 1:]@np.arange(1., 4.)
        shift = -net.sum(axis=1)
        if self.cold:
            initial_sea = gas.sea()
            cost += cold(np.maximum(0., old+shift), gas.length, gas.gpu)-initial_sea
        scale = np.minimum(1., np.divide(.99*gas.ee, cost, out=np.ones(n), where=cost > 0.))
        scale = np.minimum(scale, np.divide(.99*gas.eh, -shifts, out=np.ones(n), where=shifts < 0.))
        self.limited += int(np.count_nonzero(scale < 1.))
        gas.eh += shifts*scale
        # A convex blend with the initial state limits the entire reaction network.
        counts *= scale[:, None, None]
        cr.values = (1.-scale[:, None])*cr.values+scale[:, None]*after
        for z, ids in cr.groups.items():
            gas.pop[:, z] = cr.values[:, ids].sum(axis=1)
        for j, (a, p, b, _, _, ar, *_) in enumerate(specs):
            self.yields[j, :5] += (counts[:, j]*gas.area[:, None]).sum(axis=0)
            if ar:
                ids, lam, width, _, _, offsets, widths = next(profiles)
                power = counts[:, j, 2]*(cr.energy[a]-cr.energy[b])
                phi = line_profile(offsets, widths, lam, width, gas.atom, gas.heavy, gas.gpu)
                radiation[ids] += phi*widths[:, None]*power
                self.yields[j, 5] += (power@gas.area)*1e12
        if self.cold:
            gas.ee -= work*scale
            gas.ee -= gas.sea()-initial_sea
        else:
            gas.ee -= cost*scale
        if np.any(gas.ee < -1e-10*np.maximum(gas.u, 1e-30)):
            raise ArithmeticError('Недостаточно энергии для резонансного захвата. Уменьшите шаг.')
        gas.ee = np.maximum(0., gas.ee)
        gas.state()
