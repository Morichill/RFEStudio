"""Local OPEN-ADAS ADF11 ACD reader. No distributed atomic coefficients."""
import re
import numpy as np


def validate(data):
    error = 'Нужна неразрешённая таблица ADF11 ACD с возрастающими осями и log₁₀ α в см³/с.'
    if not isinstance(data, dict) or type(data.get('Z')) is not int or not 1 <= data['Z'] <= 118:
        raise ValueError(error)
    for key in ('density', 'temperature', 'log_acd'):
        values = data.get(key)
        if not isinstance(values, list) or len(values) > 3*128**2:
            raise ValueError(error)
        if any(type(v) not in (float, int) or not -100 <= v <= 100 for v in values):
            raise ValueError(error)
        if key != 'log_acd' and (not 2 <= len(values) <= 128 or min(np.diff(values)) <= 0):
            raise ValueError(error)
    if (len(values) != min(3, data['Z'])*len(data['density'])*len(data['temperature'])
            or max(values) > 0):
        raise ValueError(error)


def parse(name, text, digest):
    if not re.fullmatch(r'acd\d+_[a-z]{1,2}\.dat', name.lower()):
        raise ValueError('Выберите суммарные ACD, например acd96_si.dat. Таблицы метастабильных состояний не поддерживаются.')
    from io import StringIO
    lines = iter(StringIO(text, newline=None))
    header = next(lines, '').split('/')[0].split()
    error = 'Проверьте заголовок, блоки Z1 и размеры сетки ADF11 ACD.'
    if len(header) != 5:
        raise ValueError(error)
    z, nx, ny, first, last = map(int, header)
    if not (1 == first <= last == z <= 118 and 2 <= nx <= 128 and 2 <= ny <= 128
            and next(lines, '').strip().startswith('---')):
        raise ValueError(error)

    def read(count):
        values = []
        while len(values) < count:
            line = next(lines, '').strip()
            if not line or len(line) > 4096:
                raise ValueError(error)
            values.extend(float(v) for v in line.upper().replace('D', 'E').split())
        if len(values) != count:
            raise ValueError(error)
        return values

    axes = read(nx+ny)
    coeff = []
    for q in range(1, z+1):
        marker = next(lines, '')
        fields = dict(re.findall(r'(IGRD|IPRT|Z1)\s*=\s*(\d+)', marker))
        if int(fields.get('Z1', 0)) != q or any(int(fields.get(key, 1)) != 1 for key in ('IGRD', 'IPRT')):
            raise ValueError(error)
        block = read(nx*ny)
        if q <= 3:
            coeff.extend(block)
    data = dict(source=name, sha256=digest, Z=z, density=axes[:nx], temperature=axes[nx:], log_acd=coeff)
    validate(data)
    return data


def interpolate(axes, x, y):
    """Bilinear interpolation in all three logarithmic coordinates."""
    def bracket(grid, v):
        i = np.clip(np.searchsorted(grid, v), 1, len(grid)-1)
        return i, np.clip((v-grid[i-1])/(grid[i]-grid[i-1]), 0., 1.)
    a, b, coeff = axes
    i, f = bracket(a, x)
    j, g = bracket(b, y)
    def row(k):
        return coeff[:, k, i-1]*(1-f)+coeff[:, k, i]*f
    return 10.**(row(j-1)*(1-g)+row(j)*g-6.)
