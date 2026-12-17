"""Analog photon histories in plane-parallel, incoherent, weakly absorbing media."""
import hmac
import math
import secrets
import numpy as np

from laser import _beam, _num

BATCH = 4096
MAX_EVENTS = 512
GENERATORS = ('system', 'sha256', 'sha512')


class Uniforms:
    """System bytes, or replayable HMAC_DRBG streams for numerical experiments.

    The published initialization string is part of the simulation record.
    Never reuse the output as secrets.
    """
    def __init__(self, algorithm, seed=''):
        if algorithm not in GENERATORS:
            raise ValueError('Неизвестный генератор.')
        self.algorithm = algorithm
        if algorithm == 'system':
            if seed:
                raise ValueError('Системный поток не принимает начальное значение.')
            self.seed = None
        else:
            if not isinstance(seed, str) or (seed and (len(seed) != 96 or
                    any(c not in '0123456789abcdefABCDEF' for c in seed))):
                raise ValueError('Для повтора укажите 96 шестнадцатеричных знаков.')
            self.seed = seed.lower() or secrets.token_hex(48)
            size = 32 if algorithm == 'sha256' else 64
            self.key = bytes(size)
            self.value = b'\x01' * size
            self._update(bytes.fromhex(self.seed))
        self.buffer = np.empty(0)

    def _mac(self, data):
        return hmac.digest(self.key, data, self.algorithm)

    def _update(self, data=b''):
        for flag in (b'\0', b'\1') if data else (b'\0',):
            self.key = self._mac(self.value + flag + data)
            self.value = self._mac(self.value)

    def _block(self):
        if self.algorithm == 'system':
            return secrets.token_bytes(32768)
        block = bytearray()
        while len(block) < 32768:
            self.value = self._mac(self.value)
            block.extend(self.value)
        self._update()
        return block

    def draw(self, n):
        while self.buffer.size < n:
            # Midpoints of 2^52 intervals. Neither 0 nor 1 can occur.
            bits = np.frombuffer(self._block(), dtype='<u8') >> 12
            self.buffer = np.concatenate((self.buffer, (bits.astype(float) + .5) * 2**-52))
        out, self.buffer = self.buffer[:n], self.buffer[n:]
        return out


def fresnel(n1, n2, cosine):
    """Unpolarized power reflectance and transmitted absolute direction cosine."""
    other = np.sqrt(np.maximum(0., 1 - (n1/n2)**2 * (1 - cosine**2)))
    rs = (n1*cosine - n2*other) / (n1*cosine + n2*other)
    rp = (n2*cosine - n1*other) / (n2*cosine + n1*other)
    return np.clip(.5*(rs*rs + rp*rp), 0, 1), other


def scatter(mu, g, u, azimuth, heading=None):
    # Inverse Henyey-Greenstein CDF, with the isotropic limit.
    c = 2*u - 1
    mask = np.abs(g) > 1e-7
    a = g[mask]
    c[mask] = (1 + a*a - ((1-a*a)/(1+a*c[mask]))**2)/(2*a)
    sin_product = np.sqrt(np.maximum(0., (1-mu*mu)*(1-c*c)))
    phi = 2*np.pi*azimuth
    new_mu = np.clip(mu*c + sin_product*np.cos(phi), -1, 1)
    if heading is None:
        return new_mu
    # Rotate in the local meridional/transverse frame. Azimuth is preserved
    # across a specular boundary, even when the axial cosine changes sign.
    sine = np.sqrt(np.maximum(0., 1-c*c))
    along = np.sqrt(np.maximum(0., 1-mu*mu))*c - mu*sine*np.cos(phi)
    return new_mu, heading + np.arctan2(sine*np.sin(phi), along)


def batch(count, edges, index, absorption, scattering, g, rng, limit, grid=None):
    # Layer IDs 1..L. Outside media 0 and L+1 are air.
    layers = len(edges)-1
    hits = np.zeros(layers+3, dtype=np.int64)
    entry = ((index[1]-1)/(index[1]+1))**2
    hits[0] = np.count_nonzero(rng.draw(count) < entry)
    ids = np.ones(count-hits[0], dtype=int)
    z, mu = np.zeros(len(ids)), np.ones(len(ids))
    if grid is not None:
        x, y, heading = grid.launch(rng, len(ids))
    extinction = absorption + scattering
    for _ in range(limit):
        if not len(ids):
            break
        # The residual optical depth is memoryless at every interface.
        sign = np.where(mu >= 0, 1, -1)
        boundary = edges[ids - (sign < 0)]
        rate = extinction[ids]
        with np.errstate(divide='ignore', invalid='ignore'):
            path = np.where(rate > 0, -np.log(rng.draw(len(ids)))/rate, np.inf)
            distance = np.where(mu != 0, np.maximum(0, (boundary-z)/mu), np.inf)
        crossing = np.flatnonzero((distance <= path) & np.isfinite(distance))
        collision = np.flatnonzero(path < distance)
        if grid is not None:
            flight = np.minimum(distance, path)
            transverse = np.where(np.isfinite(flight), flight, 0.) * np.sqrt(np.maximum(0., 1-mu**2))
            x += transverse*np.cos(heading)
            y += transverse*np.sin(heading)
        if len(crossing):
            i = crossing
            z[i] = boundary[i]
            to = ids[i]+sign[i]
            reflect, transmitted = fresnel(index[ids[i]], index[to], np.abs(mu[i]))
            passed = rng.draw(len(i)) >= reflect
            mu[i] = np.where(passed, sign[i]*transmitted, -mu[i])
            ids[i[passed]] = to[passed]
        if len(collision):
            i = collision
            absorbed = rng.draw(len(i)) < absorption[ids[i]]/rate[i]
            lost = i[absorbed]
            hits += np.bincount(ids[lost], minlength=len(hits))
            if grid is not None and len(lost):
                grid.deposit(ids[lost]-1, np.hypot(x[lost], y[lost]), z[lost]+path[lost]*mu[lost])
            ids[lost] = -1
            j = i[~absorbed]
            z[j] += path[j]*mu[j]
            args = mu[j], g[ids[j]], rng.draw(len(j)), rng.draw(len(j))
            if grid is None:
                mu[j] = scatter(*args)
            else:
                mu[j], heading[j] = scatter(*args, heading[j])
        hits[0] += np.count_nonzero(ids == 0)
        hits[-2] += np.count_nonzero(ids == layers+1)
        keep = (ids > 0) & (ids <= layers)
        ids, z, mu = ids[keep], z[keep], mu[keep]
        if grid is not None:
            x, y, heading = x[keep], y[keep], heading[keep]
    hits[-1] = len(ids)
    if hits.sum() != count:
        raise ArithmeticError('Потеряна история фотона.')
    return hits


def interval(hits, n):
    """Marginal 95% Wilson score interval for a binomial outcome."""
    p = hits/n
    z = 1.95996398454
    radius = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    center, norm = p + z*z/(2*n), 1 + z*z/n
    return [0. if hits == 0 else (center-radius)/norm, 1. if hits == n else (center+radius)/norm]


def solve(spec, options, report):
    layers = spec['layers']
    if not 1 <= len(layers) <= 100 or any(l.get('shape') != 'film' for l in layers):
        raise ValueError('Нужны плоские слои без островков.')
    config = options['laser']
    beam = _beam(config)
    wavelength = config['wavelength']
    if spec['wavelengths'] != [wavelength]:
        raise ValueError('Длина волны лазера не совпадает с оптическими данными.')
    count = options.get('histories')
    if type(count) is not int or not 100 <= count <= 500000:
        raise ValueError('Укажите от 100 до 500 000 целых траекторий.')
    rng = Uniforms(options.get('generator'), options.get('seed', ''))
    medium = options.get('medium')
    if not isinstance(medium, list) or len(medium) != len(layers):
        raise ValueError('Задайте параметры рассеяния каждого слоя.')
    index, thickness, mua, mus, anisotropy = [1.], [], [0.], [0.], [0.]
    warnings = list(beam['warnings'])
    for layer, props in zip(layers, medium):
        n, k = layer['nk'][0]
        index.append(_num(n, 'n', .01, 100))
        _num(k, 'k', 0, 100)
        if k > .1*n:
            raise ValueError('Модель границ требует слабого поглощения (k/n ≤ 0,1). Для металлов используйте TMM.')
        d = _num(layer['thickness'], 'Толщина, нм', .001, 1e10)
        thickness.append(d)
        mua.append(4*math.pi*k/wavelength)  # nm^-1
        mus.append(_num(props['mus'], 'μs, мм⁻¹', 0, 1e7)*1e-6)
        anisotropy.append(_num(props['g'], 'g', -.999, .999))
        if d*n < 10*wavelength:
            warnings.append('Есть оптически тонкие слои. Проверьте интерференцию отдельным расчётом TMM.')
    index.append(1.)
    edges = np.cumsum([0., *thickness])
    if np.any(np.diff(edges) <= 0):
        raise ValueError('Слишком большой контраст толщин.')
    args = tuple(map(np.asarray, (edges, index, mua, mus, anisotropy)))
    grid = None
    heating = options.get('thermal', 'none')
    if 'mapRadius' in options or heating != 'none':
        from deposition import Grid
        grid = Grid(spec, options, beam)
    hits = np.zeros(len(layers)+3, dtype=np.int64)
    for first in range(0, count, BATCH):
        hits += batch(min(BATCH, count-first), *args, rng, MAX_EVENTS, grid)
        report((100 if heating == "none" else 55)*int(hits.sum())/count, 'Перенос фотонов')
    totals = dict(R=int(hits[0]), T=int(hits[-2]), A=int(hits[1:-2].sum()), U=int(hits[-1]))
    if totals['U']:
        warnings.append('Достигнут предел событий. R, T, A — нижние оценки. Остаток U не включён в доверительные интервалы других исходов.')
    energy = beam['beam']['energy_uJ']
    rows = [dict(name=l['name'], A=int(hits[i])/count, absorbed_uJ=energy*int(hits[i])/count,
                 ci95=interval(int(hits[i]),count), mua_mm=mua[i]*1e6, n=index[i],
                 k=l['nk'][0][1], thickness_nm=thickness[i-1], mus=mus[i]*1e6, g=anisotropy[i])
            for i,l in enumerate(layers,1)]
    result = dict(histories=count, generator=rng.algorithm, seed=rng.seed, limit=MAX_EVENTS,
                wavelength=wavelength, energy_uJ=energy, layers=rows, hits=totals,
                ci95={k:interval(v,count) for k,v in totals.items()},
                **{k:v/count for k,v in totals.items()}, warnings=warnings)

    if grid is not None:
        if not np.array_equal(grid.counts.sum(axis=0).reshape(len(layers), -1).sum(axis=1)
                              + grid.outside, hits[1:-2]):
            raise ArithmeticError('Нарушен послойный баланс карты поглощения.')
        packet = energy*1e-6/count
        grid.finish(result, grid.counts*packet, grid.outside*packet, report, monte=True)
    return result
