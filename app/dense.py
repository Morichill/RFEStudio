"""Dense-plasma closures. Thermal energy excludes the zero-temperature sea."""
from functools import lru_cache
import numpy as np
from scipy.constants import k, hbar, m_e, epsilon_0, e, h, c

COULOMB = e/(4*np.pi*epsilon_0)
FERMI = hbar**2*(3*np.pi**2)**(2/3)/(2*m_e*k)


def validate(opt, levels):
    cfg = opt.get('dense', {})
    if (not isinstance(cfg, dict) or cfg.get('screen') not in (None, 'sp', 'ek', 'mek')
            or any(type(cfg.get(key, False)) is not bool for key in ('fermi', 'free_bound'))
            or type(cfg.get('gaunt', 0)) not in (float, int) or not 0 <= cfg.get('gaunt', 0) <= 10):
        raise ValueError('Проверьте модель экранирования, статистику и фактор Гаунта (0–10).')
    if 'adas' in cfg:
        import adas
        adas.validate(cfg['adas'])
        if 'capture' in opt:
            raise ValueError('ACD заменяет таблицу RR и DR. Уберите одну из таблиц.')
    if cfg.get('screen') == 'ek':
        z = cfg.get('nuclear')
        if type(z) is not int or not 1 <= z <= 118 or cfg.get('adas', {}).get('Z', z) != z:
            raise ValueError('Укажите порядковый номер элемента от 1 до 118, совпадающий с ACD при импорте.')
    branches = cfg.get('branches', [])
    if not isinstance(branches, list) or len(branches) > 4:
        raise ValueError('Укажите до четырёх ветвей каскада.')
    if (branches or cfg.get('free_bound')) and 'capture' not in opt:
        raise ValueError('Для каскадов и свободно-связанного континуума нужны раздельные RR и DR.')
    sums = np.zeros((3, 2))
    for row in branches:
        if (not isinstance(row, list) or len(row) != 6 or any(type(x) not in (float, int) for x in row)
                or row[0] not in (0, 1, 2) or tuple(row[:2]) not in levels or not row[1] > 0
                or not 0 <= row[2] <= 1 or not 0 <= row[3] <= 1 or not row[2]+row[3] > 0
                or (not row[3] and row[4:] != [0, 0])):
            raise ValueError('Ветвь требует заряд, возбуждённый уровень CR, доли RR и DR, λ и ширину сателлита (нули без DR).')
        sums[int(row[0])] += row[2:4]
    if np.any(sums > 1.):
        raise ValueError('Сумма долей захвата одного типа и заряда больше единицы.')


@lru_cache(maxsize=1)
def eos():
    # x = sqrt(E/kT), quadrature of I_1/2 and I_3/2. Eliminate eta at fixed n.
    x = np.linspace(0., 11., 1537)
    weights = np.array([x**2, x**4]).T*(2*x[1])
    values = []
    for eta in np.array_split(np.linspace(80., -20., 4097), 65):
        # Explicit reductions keep the two moments independent of the
        # platform's small-matrix BLAS kernel. Exponents are in [-80, 141].
        occupation = 1./(1.+np.exp(x**2-eta[:, None]))
        values.append(np.column_stack([np.sum(occupation*w, axis=1) for w in weights.T]))
    a, b = np.vstack(values).T
    theta = (2/(3*a))**(2/3)
    u = theta*b/a-.6
    if not np.all(np.diff(u) > 0.) or not np.all(np.diff(theta) > 0.):
        raise ArithmeticError('Нарушена монотонность таблицы Ферми — Дирака.')
    return np.log(u), theta


def temperature(classical, ne):
    """Invert U_th/(N k TF), T and TF in K. Sommerfeld and dilute tails."""
    tf = FERMI*ne**(2/3)
    u = np.divide(1.5*classical, tf, out=np.zeros_like(tf), where=tf > 0)
    logs, theta = eos()
    v = np.log(np.maximum(u, 1.e-300))
    middle = tf*np.interp(v, logs, theta)
    return np.where(v < logs[0], tf*(2/np.pi)*np.sqrt(u),
                    np.where(v > logs[-1], classical+.4*tf, middle))


def screening(model, ne, ni, t, nuclear=None):
    """Return first ionization depression in eV before the energy/level cap."""
    if model in ('ek', 'mek'):
        r = np.cbrt(4*np.pi/3*(ni+ne))
        if model == 'ek':
            # At n_c, R(n_c)/lambda(n_c) = sqrt(3)/Z_nuc.
            t_ev = k*np.maximum(t, 1.)/e
            weak = np.sqrt(4*np.pi*COULOMB*(ni+ne)/t_ev)
            r = np.where(r <= t_ev/(COULOMB*nuclear**2), weak, np.sqrt(3.)*r/nuclear)
        return COULOMB*r*(ne > 0)
    inv = np.sqrt(ne*e**2/(epsilon_0*k*np.maximum(t, 1.)))
    if not model:
        return COULOMB*inv
    inv *= np.sqrt(1.+np.divide(ne, ni, out=np.zeros_like(inv), where=ni > 0))
    r = np.cbrt(4*np.pi/3*ni)
    # Stable form of [(1+x³)^(2/3)-x²] for x=lambda_D/R >> 1.
    x = np.divide(r, inv, out=np.zeros_like(r), where=inv > 0)
    big = np.maximum(x, 1.)
    small = np.minimum(x, 1.)
    shape = np.where(x > 1., big**2*np.expm1((2/3)*np.log1p(big**-3)),
                     (1.+small**3)**(2/3)-small**2)
    return np.where(inv > 0, 1.5*COULOMB*r*shape, 0.)


def spectrum(edges, t, threshold=0.):
    """Fractional energy by wavelength. Last edge 0 denotes infinity."""
    energy = np.zeros(len(edges))
    energy[:-1] = h*c*1e9/edges[:-1]
    survival = np.exp(-np.maximum(0., energy[:, None]-threshold)/(k*np.maximum(1., t)))
    return np.diff(survival, axis=0, prepend=0.)


def bremsstrahlung(gas, dt, gaunt):
    # W/m³ integrated over all frequencies, Maxwellian, nonrelativistic.
    z2 = gas.pop[:, 1:]@np.array([1., 4., 9.])
    return 1.426e-40*dt*gaunt*np.sqrt(gas.temp)*gas.ne*z2
