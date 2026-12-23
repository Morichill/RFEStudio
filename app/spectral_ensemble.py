"""Correlated radiative-centre draws and sequential full transport replicates."""
from copy import deepcopy
import numpy as np
from line_transfer import UNIT
from scipy.constants import e


def validate(s):
    n = s.get('gas_cov_samples',0)
    seed = s.get('gas_cov_seed',271828)
    if type(n)!=int or (n!=0 and not 2<=n<=64) or type(seed)!=int or not 0<=seed<=2**32-1:
        raise ValueError('Ансамбль требует 2–64 реализации и целое начальное число от 0 до 2³²−1.')
    if n and not s.get('gas_cov_detector'):
        raise ValueError('Для ансамбля задайте параметры спектрометра.')
    return n,seed


def draws(covariance,num_lines,n,seed):
    matrix = np.asarray(covariance['matrix_eV2'])*(e/UNIT)**2
    values,vectors = np.linalg.eigh(matrix)
    root = vectors*np.sqrt(np.maximum(values,0.))
    out = np.zeros((n,num_lines))
    out[:,np.asarray(covariance['lines'])-1] = np.random.default_rng(seed).standard_normal((n,len(values))) @ root.T
    return out


class Moments:
    def __init__(self,n):
        self.n = 0
        self.mean = np.zeros(n)
        self.m2 = np.zeros((n,n))

    def add(self,value):
        self.n += 1
        delta = np.asarray(value)-self.mean
        self.mean += delta/self.n
        self.m2 += np.outer(delta,np.asarray(value)-self.mean)

    def summary(self):
        cov = (self.m2+self.m2.T)/(2*(self.n-1))
        return cov,np.sqrt(np.maximum(0.,cov.diagonal()))


def records(result):
    return [r['maxwell']['neutrals']['redistribution'] for r in result['series']['records']]


def run(solver,spec,options,report):
    from multifluid import propagated_covariance
    config = options['coupled']['series']
    n,seed = validate(config)
    from spectral_uncertainty import settings
    from spectral_measurements import settings as measurement_settings,compare
    covariance = propagated_covariance(config)
    detector_config = settings(config,covariance)
    measured,calibration = measurement_settings(config,detector_config)
    shifts = draws(covariance,len(config['gas_lines']),n,seed)

    def progress(index):
        return lambda pct,msg:report((100*index+pct)/(n+1),f'Спектры {index}/{n} · {msg}')

    nominal = solver(spec,deepcopy(options),progress(0))
    reference = records(nominal)
    if measured and max(measured)>=len(reference):
        raise ValueError('Для одного из окон с измерениями связанный расчёт завершился досрочно.')
    prediction = {w:([],[],[]) for w in measured}
    stats = [Moments(len(r['detector']['photons'])) for r in reference]
    transfers = [np.zeros_like(r['transfer'],dtype=float) for r in reference]
    for i,shift in enumerate(shifts,1):
        progress(i)(0.,'Коррелированный сдвиг линий')
        params = deepcopy(options)
        params['coupled']['series']['_gas_line_shift_cm'] = shift.tolist()
        # One solver/device allocation at a time. Each member starts with
        # identical initial conditions and keeps its shifts for the full series.
        try:
            member = solver(spec,params,progress(i))
        except (ValueError,ArithmeticError) as exc:
            raise type(exc)(f'Реализация спектра {i}/{n}: {exc}') from exc
        spectra = records(member)
        if len(spectra)!=len(reference):
            raise ArithmeticError('Число выходных окон изменилось в ансамбле.')
        for j,r in enumerate(spectra):
            stats[j].add(r['detector']['photons'])
            if j in prediction:
                counts,slopes,tilts = prediction[j]
                counts.append(r['detector']['photons'])
                slopes.append(r['detector']['calibration_derivative'])
                if calibration.slope:
                    tilts.append(r['detector']['calibration_tilt_derivative'])
            transfers[j] += r['transfer']
        del spectra,member
    for r,stat,transfer in zip(reference,stats,transfers):
        cov,sigma = stat.summary()
        linear = np.asarray(r['detector']['uncertainty_photons'])
        diff = stat.mean-np.asarray(r['detector']['photons'])
        norm = np.linalg.norm(linear)
        r['detector']['ensemble'] = dict(
            samples=n,seed=seed,mean_photons=stat.mean.tolist(),uncertainty_photons=sigma.tolist(),
            mean_error_photons=(sigma/np.sqrt(n)).tolist(),covariance_photons2=cov.tolist(),
            mean_shift_photons=diff.tolist(),
            relative_std_difference=float(np.linalg.norm(sigma-linear)/norm) if norm else None,
            mean_transfer_photons=(transfer/n).tolist())
    for w,(counts,slopes,tilts) in prediction.items():
        edges,response = detector_config
        reference[w]['detector']['comparison'] = compare(measured[w],calibration,edges,response,counts,slopes,tilts or None)
    nominal['spectral_ensemble'] = dict(samples=n,seed=seed,shifts_cm=shifts.tolist())
    return nominal
