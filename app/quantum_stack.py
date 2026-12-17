"""Planar, passive TMM export of GaAs/AlGaAs quantum-device geometry.

Only dimensions and alloy fractions are transported. Optical data are independent
of quantum states and temperature. See docs/QuantumOptics.md for limitations.
"""
import bisect
import cmath
from functools import lru_cache
import math
from uuid import uuid4

from optics import sample


WAVELENGTHS = range(400, 821)  # vacuum nm
GROUP = 'Квантовые структуры · AlGaAs'
# Actual Al fractions in the RI records, rather than nominal alloy labels.
KNOTS = (0., .099, .198, .315, .419, .491, .590, .700, .804, 1.)
KEYS = tuple('other/AlAs-GaAs/Aspnes-' + code for code in
             ('0', '9.9', '19.8', '31.5', '41.9', '49.1', '59.0', '70.0', '80.4')) + ('main/AlAs/Rakic',)
ASP = 'D. E. Aspnes и др. (1986), DOI 10.1063/1.337426'
RAK = 'A. D. Rakić, M. L. Majewski (1996), DOI 10.1063/1.363586'


def _number(value, low, high, name):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f'{name} должно быть в диапазоне {low:g}…{high:g}.')
    return float(value)


def _slices(rows):
    """Integrate the linear interpolant exactly, including off-grid knots."""
    if not isinstance(rows, list) or not 81 <= len(rows) <= 321:
        raise ValueError('Нужно от 81 до 321 отсчёта профиля нанопроволоки.')
    z, x = [], []
    for i, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            raise ValueError(f'В строке {i+1} профиля нужны глубина и доля алюминия.')
        depth = _number(row[0], 0, 80, 'z, нм')
        if (not i and depth != 0) or (i and depth <= z[-1]):
            raise ValueError('Глубина z должна начинаться с нуля и строго возрастать.')
        z.append(depth)
        x.append(_number(row[1], 0, 1, 'x'))
    height = _number(z[-1], 20, 80, 'H, нм')
    layers = []
    for j in range(20):
        a, b = height*(j/20), height*((j+1)/20)
        # Integrate each overlapped segment directly to avoid subtracting
        # cumulative integrals when Al concentrations are small.
        terms = []
        first = bisect.bisect_right(z, a) - 1
        last = bisect.bisect_left(z, b)
        for k in range(first, last):
            left, right = max(a, z[k]), min(b, z[k+1])
            t = ((left-z[k]) + (right-z[k])) / (2*(z[k+1]-z[k]))
            terms.append((right-left) * ((1-t)*x[k] + t*x[k+1]))
        fraction = min(1., max(0., math.fsum(terms)/(b-a)))
        if layers and abs(layers[-1][2]-fraction) <= 1e-14:
            start, _, prior = layers.pop()
            fraction = (prior*(a-start) + fraction*(b-a))/(b-start)
            a = start
        layers.append((a, b, fraction))
    return [(f'z = {a:.6g}–{b:.6g} нм', b-a, x) for a, b, x in layers]


def _geometry(d):
    if not isinstance(d, dict):
        raise ValueError('Нужно описание квантовой структуры.')
    if d.get('kind') == 'rtd':
        a = _number(d.get('a'), 2, 15, 'a, нм')
        b = _number(d.get('b'), .5, 5, 'b, нм')
        x = _number(d.get('x'), .05, 1, 'x')
        return 'РТД · два барьера', [('Барьер 1', b, x), ('Яма', a, 0.), ('Барьер 2', b, x)]
    if d.get('kind') == 'qfet':
        return 'Нанопроволока · плоская модель', _slices(d.get('profile'))
    raise ValueError('Выберите двухбарьерную структуру или профиль нанопроволоки.')


@lru_cache(maxsize=len(KEYS))
def _catalog(index):
    return tuple(complex(n, k) for n, k in sample({'id': KEYS[index]}, WAVELENGTHS))


def _material(x):
    j = bisect.bisect_left(KNOTS, x)
    if KNOTS[j] == x:
        indices = [j]
        spectrum = _catalog(j)
        method = 'Табличный состав.'
    else:
        indices = [j-1, j]
        t = (x-KNOTS[j-1]) / (KNOTS[j]-KNOTS[j-1])
        spectrum = (cmath.sqrt((1-t)*a*a+t*b*b) for a, b in zip(_catalog(j-1), _catalog(j)))
        method = (f'Линейная интерполяция комплексной ε по x между {KNOTS[j-1]:g} и {KNOTS[j]:g}. '
                  'Вблизи края поглощения возможна систематическая ошибка.')
    sources = ' и '.join(KEYS[i] for i in indices)
    papers = ' · '.join(dict.fromkeys(RAK if i == len(KEYS)-1 else ASP for i in indices))
    desc = ('GaAs' if x == 0 else 'AlAs' if x == 1 else f'AlGaAs · x = {x:.10g}')
    source = (f'RefractiveIndex.INFO · {sources}. {papers}. {method} '
              'Объёмные константы, 400–820 нм. Температура, поле и квантовое ограничение '
              'из расчёта прибора не влияют на n,k. См. docs/QuantumOptics.md.')
    rows = [[w, m.real, m.imag] for w, m in zip(WAVELENGTHS, spectrum)]
    return dict(id='user:'+str(uuid4()), group=GROUP, name=desc, alFraction=x, source=source, rows=rows)


def run(d):
    """Return a self-contained RFE Studio v2 project, without session settings."""
    name, slices = _geometry(d)
    materials, compositions, layers = {}, {}, []
    for label, thickness, x in slices:
        # Match tabulated fractions to machine precision after quadrature.
        x = next((k for k in KNOTS if abs(k-x) <= 1e-14), x)
        if x not in compositions:
            material = _material(x)
            compositions[x] = material
            materials[material['id']] = material
        m = compositions[x]
        color = '#%02x%02x%02x' % (round(61+134*x), round(120+26*x), round(207-135*x))
        layers.append(dict(name=label+' · '+m['name'], mat=m['id'], shape='film',
                           thickness=thickness, alFraction=x, x=180, y=120, color=color,
                           physics='', incoherent=False))
    project = dict(name=name, mode='tmm', lo=WAVELENGTHS[0], hi=WAVELENGTHS[-1], count=len(WAVELENGTHS),
                   px=360, py=360, dx=1, r=210, t=210, pad=300, pml=495, decay=120, pol='Ex', layers=layers)
    return dict(version=2, project=project, materials=materials, groups=[GROUP], ownPhysics=[], result=None)
