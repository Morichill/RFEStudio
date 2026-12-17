"""Normal-incidence scalar Helmholtz problem, air on both sides.

Quadratic C0 finite elements on layer-fitted intervals. Unknowns at the
midpoints are condensed locally, giving a complex tridiagonal system.
Coordinates exposed to the UI are in nm. Assembly uses x = k0*z.
"""
from __future__ import annotations

import math
import sys

import optics

MAX_CELLS = 8192
MAX_NODES = 2 * MAX_CELLS + 1
_BULK = 0.70
_CHANNELS = ('R', 'T', 'A')


def _number(value, name, allow_zero=False):
    if (type(value) not in (int, float) or not 0 <= value <= sys.float_info.max
            or (not allow_zero and value == 0)):
        raise ValueError(f'Проверьте значение «{name}».')
    return float(value)


def _settings(spec, options):
    if not isinstance(options, dict) or set(options) - {'levels', 'tol'}:
        raise ValueError('Неизвестный параметр адаптивного расчёта.')
    tol = _number(options.get('tol', .001), 'допуск')
    levels = _number(options.get('levels', 8), 'число сеток')
    if not 1e-8 <= tol <= .2 or not (levels.is_integer() and 1 <= levels <= 12):
        raise ValueError('Укажите допуск от 10⁻⁸ до 0,2 и от 1 до 12 сеток.')
    if not isinstance(spec, dict):
        raise ValueError('Не задана структура.')
    ws, layers = spec.get('wavelengths'), spec.get('layers')
    if not isinstance(ws, (list, tuple)) or len(ws) != 1:
        raise ValueError('Для адаптивного МКЭ выберите одну длину волны.')
    wave = _number(ws[0], 'длина волны')
    if not isinstance(layers, list) or not 1 <= len(layers) <= 100:
        raise ValueError('Нужно задать от 1 до 100 плёнок.')
    for j, layer in enumerate(layers, 1):
        if not isinstance(layer, dict) or layer.get('shape') != 'film' or layer.get('incoherent'):
            raise ValueError(f'Слой {j}. Для МКЭ нужны сплошные когерентные плёнки без усреднения фазы.')
        _number(layer.get('thickness'), f'толщина слоя {j}')
    return wave, tol, int(levels)


def estimate(project, options):
    """Validate before n,k lookup. Size is capped independently of material."""
    _settings(project, options)
    return dict(project, mode='tmm')


def _initial(layers, wave):
    import numpy as np
    # Fit interfaces exactly and keep the optical phase per element <= pi/2.
    # Work out the total size before allocating any mesh-dependent arrays.
    indices, edges, counts = [], [0.0], []
    for j, layer in enumerate(layers, 1):
        nk = layer.get('nk')
        if not (isinstance(nk, (list, tuple)) and len(nk) == 1
                and isinstance(nk[0], (list, tuple)) and len(nk[0]) == 2):
            raise ValueError(f'Слой {j}. Нужна одна пара n, k для выбранной длины волны.')
        n = _number(nk[0][0], f'n слоя {j}')
        k = _number(nk[0][1], f'k слоя {j}', True)
        index = complex(n, k)
        thickness = float(layer['thickness'])
        width = 4 * (thickness / wave) * abs(index)
        if not math.isfinite(width) or width > MAX_CELLS:
            raise ValueError(f'Для слоя {j} нужно больше {MAX_CELLS} элементов. Используйте TMM.')
        counts.append(max(1, math.ceil(width)))
        indices.append(index)
        edges.append(edges[-1] + thickness)
    if sum(counts) > MAX_CELLS:
        raise ValueError(f'Исходная сетка превышает {MAX_CELLS} элементов. Используйте TMM.')
    if not math.isfinite(edges[-1]):
        raise ValueError('Слишком велика суммарная толщина слоёв.')
    parts = [np.linspace(a, b, count + 1)[:-1]
             for a, b, count in zip(edges, edges[1:], counts)]
    z = np.concatenate(parts + [np.array([edges[-1]])])
    layer = np.repeat(np.arange(len(counts)), counts)
    return z, layer, np.square(np.asarray(indices, dtype=np.complex128)), edges


def _fem(z, eps, wave):
    import numpy as np
    from scipy.linalg import solve_banded
    dz = np.diff(z)
    mids = z[:-1] + dz * .5
    if np.any((mids <= z[:-1]) | (mids >= z[1:])):
        raise ValueError('Слишком большой перепад толщин для деления сетки при данной точности чисел.')
    h = (2 * math.pi / wave) * dz
    a = 1 / (3 * h)
    b = eps * h / 30
    # Local K - eps*M has [d,c,e; c,m,c; e,c,d] on (left,mid,right).
    d, c, e, m = 7*a - 4*b, -8*a - 2*b, a + b, 16*a - 16*b
    factor = -c / m
    d, e = d + factor*c, e + factor*c

    # In air u'(0)+i*u(0)=2i, u'(L)-i*u(L)=0 for unit incidence from z<0.
    mat = np.zeros((3, len(z)), dtype=np.complex128)
    mat[0, 1:] = mat[2, :-1] = e
    mat[1, :-1] = d
    mat[1, 1:] += d
    mat[1, 0] -= 1j
    mat[1, -1] -= 1j
    rhs = np.zeros(len(z), dtype=np.complex128)
    rhs[0] = -2j
    u = solve_banded((1, 1), mat, rhs, overwrite_ab=True, overwrite_b=True)
    mid = factor * (u[:-1] + u[1:])
    if not (np.all(np.isfinite(u)) and np.all(np.isfinite(mid))):
        raise ArithmeticError('Недостаточная точность решения МКЭ для выбранной структуры.')

    # Legendre coefficients on [-1,1]. Orthogonality gives exact integrals
    # of |u_h|² and |u_h'' + eps*u_h|² without quadrature error.
    v0 = (u[:-1] + 4*mid + u[1:]) / 6
    v1 = (u[1:] - u[:-1]) / 2
    v2 = ((u[:-1] - mid) + (u[1:] - mid)) / 3
    variance = abs(v1)**2 / 3 + abs(v2)**2 / 5
    absorbed = eps.imag * h * (abs(v0)**2 + variance)
    row = dict(wavelength=wave, R=float(abs(u[0]-1)**2),
               T=float(abs(u[-1])**2), A=float(absorbed.sum()))

    # Interior jump terms are shared between the adjacent elements. The
    # radiation boundary residuals belong to the end elements in full.
    residual = 12*v2 / h**2 + eps*v0
    eta2 = h**3 * (abs(residual)**2 + abs(eps)**2 * variance)
    dl, dr = 2*(v1 - 3*v2)/h, 2*(v1 + 3*v2)/h
    jumps = .5 * abs(dr[:-1] - dl[1:])**2
    eta2[:-1] += h[:-1]*jumps
    eta2[1:] += h[1:]*jumps
    eta2[0] += h[0] * abs(dl[0] + 1j*(u[0] - 2))**2
    eta2[-1] += h[-1] * abs(dr[-1] - 1j*u[-1])**2
    if not np.all(np.isfinite(eta2)) or not all(math.isfinite(x) for x in row.values()):
        raise ArithmeticError('Невязка МКЭ не определена. Проверьте параметры материала.')
    return row, u, mid, mids, absorbed, eta2


def _mark(eta2, room):
    import numpy as np
    # Dörfler marking. Never exceed the hard cell limit, including ties.
    indices = np.argsort(-eta2, kind='stable')
    cumulative = np.cumsum(eta2[indices])
    if not room or not cumulative[-1] > 0:
        return indices[:0]
    count = int(np.searchsorted(cumulative, _BULK*cumulative[-1])) + 1
    return np.sort(indices[:min(room, count)])


def _interleave(vertices, midpoints):
    import numpy as np
    data = np.empty(2*len(midpoints) + 1, dtype=vertices.dtype)
    data[::2], data[1::2] = vertices, midpoints
    return data


def solve(spec, options, report):
    """Compute one wavelength. TMM is only a comparator, never the FEM answer."""
    import numpy as np
    wave, tol, levels = _settings(spec, options)
    report(0, 'Подготовка границ слоёв и эталонного расчёта TMM')
    history, warnings = [], []
    try:
        with np.errstate(over='raise', divide='raise', invalid='raise'):
            z, layer, eps, interfaces = _initial(spec['layers'], wave)
            coherent = dict(layers=[dict(l, incoherent=False) for l in spec['layers']])
            reference = optics.film_series(coherent, 0, wave)
            if not all(math.isfinite(reference[k]) for k in _CHANNELS):
                raise ValueError('Не удалось получить конечное решение TMM.')
            for level in range(1, levels + 1):
                row, u, mid, mids, absorption, eta2 = _fem(z, eps[layer], wave)
                residual = {k: abs(row[k]-reference[k]) for k in _CHANNELS}
                error = max(residual.values())
                balance = abs(sum(row[k] for k in _CHANNELS) - 1)
                if balance > 1e-6:
                    raise ArithmeticError('Нарушен баланс потока. Проверьте масштабы толщин и значения n, k.')
                converged = error <= tol
                cells = len(layer)
                marked = _mark(eta2, MAX_CELLS - cells) if not converged and level < levels else []
                step = np.diff(z)
                history.append(dict(level=level, cells=cells, nodes=2*cells+1, hmin=float(step.min()),
                                    hmax=float(step.max()), errorMax=error, errors=residual, balance=balance,
                                    marked=len(marked), **row))
                report(100 if not len(marked) else 100*level/levels,
                       f'МКЭ · сетка {level}, элементов {cells}, отличие от TMM {error:.3g}',
                       dict(history=history.copy(), reference=reference))
                if not len(marked):
                    break
                # A split creates a new vertex at the old quadratic midpoint.
                z = np.insert(z, marked + 1, mids[marked])
                layer = np.insert(layer, marked + 1, layer[marked])
    except (FloatingPointError, OverflowError, ZeroDivisionError, np.linalg.LinAlgError) as exc:
        raise ValueError('Неустойчивая система МКЭ. Проверьте толщины, длину волны и значения n, k.') from exc

    if not converged:
        reason = (f'Достигнут предел {MAX_CELLS} элементов.' if cells == MAX_CELLS else
                  'Достигнут предел числа сеток.' if level == levels else
                  'Локальные индикаторы равны нулю.')
        warnings.append(f'{reason} Отличие МКЭ от TMM {error:.4g} превышает допуск {tol:.4g}.')
    field = _interleave(u, mid)
    profile = dict(z=_interleave(z, mids).tolist(), re=field.real.tolist(),
                   im=field.imag.tolist(), intensity=(abs(field)**2).tolist())
    mesh = dict(z=z.tolist(), h=step.tolist(), layer=layer.tolist(),
                indicator=np.sqrt(eta2).tolist(), interfaces=interfaces, absorption=absorption.tolist())
    return dict(**row, rows=[row], reference=reference, converged=converged, tol=tol,
                errorMax=error, history=history, mesh=mesh, profile=profile,
                warnings=warnings, done=True, error='')
