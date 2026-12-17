"""Finite-look simultaneous binomial bounds for independent photon batches."""
import hashlib
import hmac
import math
import secrets
import numpy as np
from scipy.special import betaincinv

import photons
from laser import _num


def bounds(k, n, tail):
    """Two-sided Clopper-Pearson endpoints, including all-zero cells."""
    k = np.asarray(k)
    lo = betaincinv(np.maximum(k, 1), n-k+1, tail)
    hi = betaincinv(k+1, np.maximum(n-k, 1), 1-tail)
    return np.where(k == 0, 0., lo), np.where(k == n, 1., hi)


def solve(spec, options, report):
    batches = options.get('batches')
    count = options.get('histories')
    if type(batches) is not int or not 4 <= batches <= 20 or type(count) is not int or not 100 <= count <= 500000:
        raise ValueError('Нужно 4–20 серий по 100–500 000 пакетов.')
    tolerance = _num(options.get('tolerance', 0), 'Допуск, процентные пункты', 0, 100)/100
    generator = options['generator']
    master = options.get('seed', '')
    if generator != 'system':
        master = master or secrets.token_hex(48)
        photons.Uniforms(generator, master)  # validate before derivation
    elif master:
        raise ValueError('У системного потока нет начального значения.')
    curves, runs, seeds = [], [], []
    totals = np.zeros(4, dtype=np.int64)
    for i in range(batches):
        seed = hmac.digest(bytes.fromhex(master), b'RFE/map/v1/'+bytes([i]), 'sha512')[:48].hex() if master else ''
        seeds.append(seed)
        def update(p, _):
            report((100*i+p)/batches, f'Независимая серия {i+1} из {batches}')
        row = photons.solve(spec, dict(options, thermal='none', mapRadius=options.get('mapRadius', 3),
                                      seed=seed), update)
        grid = row['map']
        cells = np.array(grid['counts'], dtype=np.int64)
        if i == 0:
            summed = np.zeros_like(cells)
            r = np.array(grid['r_um'])*1e-6
            z = np.array(grid['z_nm'])*1e-9
            volume = math.pi*np.diff(r*r)[:, None]*np.diff(z)
            # Family-wise coverage across every planned look, including empty bins.
            tail = .025/(batches*(cells.size+4))
            packet = row['energy_uJ']*1e-6/count
            warnings = [w for w in row['warnings'] if not w.startswith(('Есть ячейки','Вне карты','Достигнут предел'))]
        summed += cells
        hits = np.array([row['hits'][k] for k in 'RTAU'])
        totals += hits
        runs.append((hits/count).tolist())
        n = (i+1)*count
        unique, inverse = np.unique(summed.ravel(), return_inverse=True)
        lower, upper = bounds(unique, n, tail)
        low, high = lower[inverse].reshape(summed.shape), upper[inverse].reshape(summed.shape)
        p = summed/n
        # Every unresolved packet could still end in any one of the bins.
        a, b = bounds(totals, n, tail)
        cell_error = np.maximum(p-low, np.minimum(1., high+b[3])-p)
        a_error = max(totals[2]/n-a[2], min(1., b[2]+b[3])-totals[2]/n)
        se = np.sqrt(p*(1-p)/(n-1))
        relative = float(np.linalg.norm((se/volume).ravel())/np.linalg.norm((p/volume).ravel())) if summed.any() else None
        curves.append([n, 100*totals[2]/n, 100*a_error, 100*cell_error.max(), relative])
        met = bool(i >= 3 and tolerance > 0 and summed.any() and max(a_error, cell_error.max()) <= tolerance)
        if met:
            break
    if totals[3]:
        warnings.append('Остаток U учтён в верхних границах. Плотность построена только по завершённым поглощениям.')
    if not summed.any():
        warnings.append('Внутри карты нет поглощений. Для нулевых ячеек смотрите верхнюю границу.')
    if tolerance and not met:
        warnings.append('Лимит серий исчерпан, заданная точность не достигнута.')
    if master:
        warnings.append('Для повтора укажите исходное значение всей серии из JSON.')
    scale = packet*count/volume
    outside = (totals[2]-int(summed.sum()))/n
    if outside:
        warnings.append('Вне карты поглощено {:.5g} % падающей энергии.'.format(100*outside))
    upper_outcomes = np.minimum(1., b+np.array([b[3], b[3], b[3], 0.]))
    return dict(model='convergence', generator=generator, seed=master or None, seeds=seeds, runs=runs,
                histories=n, curves=curves, fractions=dict(zip('RTAU', (totals/n).tolist())),
                bounds95=dict(zip('RTAU', np.column_stack((a, upper_outcomes)).tolist())),
                covariance_RT=float(np.cov(np.array(runs)[:, :2].T, ddof=1)[0,1]),
                sd_A=float(np.std(np.array(runs)[:,2], ddof=1)), tolerance_pp=100*tolerance,
                met=met, criterion='simultaneous-CP-95-A-and-every-cell-including-U',
                empty=int(np.sum(summed == 0)), warnings=warnings,
                map=dict(r_um=grid['r_um'], z_nm=grid['z_nm'], cells_per_layer=grid['cells_per_layer'],
                         beam_radius_um=grid['beam_radius_um'], counts=summed.tolist(),
                         density_J_m3=(p*scale).tolist(), error_J_m3=(cell_error*scale).tolist(),
                         se_J_m3=(se*scale).tolist(), lower_J_m3=(low*scale).tolist(),
                         upper_J_m3=(np.minimum(1., high+b[3])*scale).tolist(),
                         inside_uJ=float(p.sum()*row['energy_uJ']), outside_uJ=float(outside*row['energy_uJ'])))
