"""Predictive intervals for calibrated photon counts from a finite ensemble."""
import numpy as np
from scipy.special import ndtr


def settings(s,detector):
    data = s.get('gas_measured_spectrum',[])
    shift = s.get('gas_detector_calibration_cm',0.)
    if type(shift) not in (int,float) or not np.isfinite(shift) or not 0<=shift<=1.e8:
        raise ValueError('Укажите стандартную неопределённость шкалы в см⁻¹.')
    if not isinstance(data,list):
        raise ValueError('Ожидается таблица измеренного спектра.')
    if not data:
        if shift:
            raise ValueError('Для неопределённости калибровки загрузите измеренный спектр.')
        return {},shift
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
    return rows,shift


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


def compare(rows,calibration,edges,response,members,slopes):
    idx = np.array(sorted(rows))
    measured,u = np.asarray([rows[j] for j in idx]).T
    values = np.asarray(members)[:,idx]
    derivatives = np.asarray(slopes)[:,idx]
    sigma = np.hypot(u,np.abs(derivatives)*calibration)
    if not np.isfinite(sigma).all():
        raise ArithmeticError('Переполнение неопределённости отсчётов спектрометра.')
    low,high = [quantile(values,sigma,p) for p in (.025,.975)]
    raw_lo,raw_hi = np.quantile(values,[.025,.975],axis=0,method='inverted_cdf')
    inside = (measured>=low)&(measured<=high)
    return dict(level=.95,calibration_sigma_cm=calibration,
                calibration_linear_warning=bool(calibration>.25*min(response,np.diff(edges).min())),
                samples=len(values),covered=int(inside.sum()),bins=len(idx),
                rows=[dict(bin=int(k+1),lo_cm=edges[k],hi_cm=edges[k+1],observed=float(y),
                           measurement_sigma=float(u0),mean=float(mean),raw_lo=float(a),raw_hi=float(b),
                           lower=float(c),upper=float(d),inside=bool(ok))
                      for k,y,u0,mean,a,b,c,d,ok in zip(idx,measured,u,values.mean(axis=0),
                                                        raw_lo,raw_hi,low,high,inside)])
