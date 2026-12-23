"""Predictive intervals for calibrated photon counts from a finite ensemble."""
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr


@dataclass(frozen=True)
class Instrument:
    shift: float = 0.
    slope_ppm: float = 0.
    pivot_cm: float = 0.
    calibration_rho: float = 0.
    noise_rho: float = 0.

    @property
    def slope(self):
        return self.slope_ppm*1.e-6

    def factors(self,bias,tilt):
        # Factor J U J^T without subtracting nearly equal variances.
        coupled = bias*self.shift+tilt*self.slope*self.calibration_rho
        independent = tilt*self.slope*np.sqrt(1.-self.calibration_rho**2)
        return coupled,independent


def settings(s,detector):
    data = s.get('gas_measured_spectrum',[])
    shift = s.get('gas_detector_calibration_cm',0.)
    if type(shift) not in (int,float) or not np.isfinite(shift) or not 0<=shift<=1.e8:
        raise ValueError('Укажите стандартную неопределённость шкалы в см⁻¹.')
    tilt = s.get('gas_detector_slope_ppm',0.)
    rho_cal = s.get('gas_detector_calibration_rho',0.)
    rho_noise = s.get('gas_detector_noise_rho',0.)
    pivot = s.get('gas_detector_pivot_cm')
    bounded = [(tilt,0.,1.e6),(rho_cal,-1.,1.),(rho_noise,-.99,.99)]
    if pivot is not None:
        bounded.append((pivot,0.,1.e9))
    if any(type(x) not in (int,float) or not np.isfinite(x) or not lo<=x<=hi for x,lo,hi in bounded):
        raise ValueError('Проверьте наклон шкалы в ppm, опорное волновое число и коэффициенты корреляции.')
    if rho_cal and not (tilt and shift):
        raise ValueError('Для корреляции нуля и наклона нужны обе стандартные неопределённости.')
    if not isinstance(data,list):
        raise ValueError('Ожидается таблица измеренного спектра.')
    if not data:
        if shift or tilt or rho_noise or pivot is not None:
            raise ValueError('Для модели прибора загрузите измеренный спектр.')
        return {},Instrument()
    if not detector or not s.get('gas_cov_samples'):
        raise ValueError('Для сверки измерений включите спектрометр и ансамбль.')
    edges,_ = detector
    windows = 1 if s.get('burst') else s.get('shots',1)
    if len(data)>windows*(len(edges)-1):
        raise ValueError('Слишком много строк измерений для выбранных окон и интервалов.')
    rows = {}
    tolerance = min(np.diff(edges).min()*1.e-4,max(1.e-9,8*np.spacing(edges[-1])))
    for row in data:
        if (not isinstance(row,list) or len(row)!=5 or
            any(type(x) not in (int,float) or not np.isfinite(x) for x in row)):
            raise ValueError('Нужны пять чисел: окно, нижняя и верхняя границы, фотоны, стандартная неопределённость.')
        window,lo,hi,observed,u = row
        if not (1<=window<=windows and int(window)==window and 0<=u<=1.e100 and abs(observed)<=1.e100):
            raise ValueError('Проверьте номер окна, отсчёт и стандартную неопределённость.')
        j = int(np.argmin(abs(edges[:-1]-lo)))
        if abs(edges[j]-lo)>tolerance or abs(edges[j+1]-hi)>tolerance:
            raise ValueError(f'Границы {lo:g}–{hi:g} см⁻¹ не совпадают с интервалом расчётной сетки.')
        by_bin = rows.setdefault(int(window)-1,{})
        if j in by_bin:
            raise ValueError('Измеренный интервал повторяется в одном окне.')
        by_bin[j] = (observed,u)
    if pivot is None:
        pivot = .5*(edges[0]+edges[-1])
    return rows,Instrument(shift,tilt,pivot,rho_cal,rho_noise)


def quantile(mu,sigma,p):
    # The mixture may contain point masses from bins with exact observations.
    lo = (mu-12*sigma).min(axis=0)
    hi = (mu+12*sigma).max(axis=0)
    divisor = np.where(sigma>0,sigma,1.)
    for _ in range(60):
        x = .5*lo+.5*hi
        cdf = np.where(sigma>0,ndtr((x-mu)/divisor),x>=mu).mean(axis=0)
        lower = cdf<p
        lo = np.where(lower,x,lo)
        hi = np.where(lower,hi,x)
    return hi


def bounds(values,sigma):
    return [quantile(values,sigma,p) for p in (.025,.975)]


def compare(rows,instrument,edges,response,members,slopes,tilts=None):
    idx = np.array(sorted(rows))
    measured,u = np.asarray([rows[j] for j in idx]).T
    values = np.asarray(members)[:,idx]
    derivatives = np.asarray(slopes)[:,idx]
    tilt = np.zeros_like(derivatives) if tilts is None else np.asarray(tilts)[:,idx]
    old = derivatives*instrument.shift
    bias_term,tilt_term = instrument.factors(derivatives,tilt)
    before_sigma = np.hypot(u,np.abs(old))
    sigma = np.hypot(np.hypot(u,bias_term),tilt_term)
    if not np.isfinite(sigma).all():
        raise ArithmeticError('Переполнение неопределённости отсчётов спектрометра.')
    before_lo,before_hi = bounds(values,before_sigma)
    low,high = bounds(values,sigma)
    raw_lo,raw_hi = np.quantile(values,[.025,.975],axis=0,method='inverted_cdf')
    inside = (measured>=low)&(measured<=high)
    was_inside = (measured>=before_lo)&(measured<=before_hi)
    mean = values.mean(axis=0)
    delta = values-mean
    lag = abs(idx[:,None]-idx)
    noise = np.outer(u,u)*np.power(instrument.noise_rho,lag)
    n = len(values)
    between = delta.T @ delta/n
    before_cov = between+np.diag(u*u)+old.T @ old/n
    covariance = between+noise+(bias_term.T @ bias_term+tilt_term.T @ tilt_term)/n
    # Sum conditional variances before taking the mixture quantile. The
    # covariance uses the actual detector bin indices, including missing bins.
    band_values = values.sum(axis=1,keepdims=True)
    band_before = np.hypot(np.linalg.norm(u),old.sum(axis=1,keepdims=True))
    band_sigma = np.hypot(np.hypot(np.sqrt(max(0.,noise.sum())),bias_term.sum(axis=1,keepdims=True)),
                         tilt_term.sum(axis=1,keepdims=True))
    band_lo0,band_hi0 = (float(x[0]) for x in bounds(band_values,band_before))
    band_lo,band_hi = (float(x[0]) for x in bounds(band_values,band_sigma))
    band_count = float(measured.sum())
    if not np.isfinite(covariance).all() or not np.isfinite(before_cov).all():
        raise ArithmeticError('Переполнение ковариаций отсчётов спектрометра.')
    edge_bias,edge_tilt = instrument.factors(1.,edges-instrument.pivot_cm)
    return dict(level=.95,calibration_sigma_cm=instrument.shift,slope_ppm=instrument.slope_ppm,
                pivot_cm=instrument.pivot_cm,calibration_rho=instrument.calibration_rho,noise_rho=instrument.noise_rho,
                calibration_linear_warning=bool(np.hypot(edge_bias,edge_tilt).max()>.25*min(response,np.diff(edges).min())),
                samples=n,covered=int(inside.sum()),covered_before=int(was_inside.sum()),bins=len(idx),
                covariance_before_photons2=before_cov.tolist(),covariance_photons2=covariance.tolist(),
                band=dict(observed=band_count,mean=float(band_values.mean()),
                          before_lower=band_lo0,before_upper=band_hi0,lower=band_lo,upper=band_hi,
                          inside_before=band_lo0<=band_count<=band_hi0,inside=band_lo<=band_count<=band_hi),
                rows=[dict(bin=int(k+1),lo_cm=edges[k],hi_cm=edges[k+1],observed=float(y),
                           measurement_sigma=float(u0),mean=float(m),raw_lo=float(a),raw_hi=float(b),
                           before_lower=float(c0),before_upper=float(d0),inside_before=bool(ok0),
                           lower=float(c),upper=float(d),inside=bool(ok))
                      for k,y,u0,m,a,b,c0,d0,ok0,c,d,ok in zip(idx,measured,u,mean,raw_lo,raw_hi,
                                                           before_lo,before_hi,was_inside,low,high,inside)])
