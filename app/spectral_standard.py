"""Repeated reference-line and stable detector exposures for instrument checks."""
import numpy as np


def frames(rows,noise=False,line_width=3):
    width,limit = (4,256) if noise else (line_width,32)
    if not isinstance(rows,list) or not 1<=len(rows)<=128*limit:
        raise ValueError('Проверьте размер таблицы повторных измерений.')
    series = {}
    for row in rows:
        if (not isinstance(row,list) or len(row)!=width
            or any(type(x) not in (int,float) or not np.isfinite(x) for x in row)):
            raise ValueError('Строки повторных измерений должны содержать числа.')
        scan,x,y,*extra = row
        if not (1<=scan<=1.e9 and scan==int(scan)):
            raise ValueError('Номер повтора должен быть положительным целым.')
        if noise:
            if not (1<=x<=256 and x==int(x) and abs(y)<=1.e100 and 1.e-100<=extra[0]<=1.e100):
                raise ValueError('Проверьте индекс отсчёта, число фотонов и его ненулевую неопределённость.')
        elif not (0<x<=1.e9 and 0<y<=1.e9):
            raise ValueError('Волновые числа стандарта должны быть положительными и не более 10⁹ см⁻¹.')
        if not noise and line_width>=4 and (abs(extra[0])>1.e12 or line_width==5 and not 1.e-9<=extra[1]<=1.e6):
            raise ValueError('Проверьте время в секундах и положительную неопределённость центра в см⁻¹.')
        frame = series.setdefault(int(scan),{})
        if x in frame:
            raise ValueError('В повторе дублируется линия или отсчёт.')
        frame[x] = row[2:]
    ids = sorted(series)
    x = sorted(series[ids[0]])
    if not 8<=len(ids)<=128 or not 3<=len(x)<=limit or any(set(series[k])!=set(x) for k in ids):
        raise ValueError('Нужны 8–128 повторов с одним и тем же набором линий или отсчётов (от трёх).')
    data = np.asarray([[series[k][j] for j in x] for k in ids],dtype=float)
    return ids,np.asarray(x),data


def heldout_line_error(x,y):
    # Predict each standard line using the other lines in the same repeat.
    constant = np.empty_like(y)
    affine = np.empty_like(y)
    for j in range(len(x)):
        selected = np.arange(len(x))!=j
        z = x[selected]
        design = np.column_stack((np.ones(len(z)),z))
        coefficients = np.linalg.lstsq(design,y[:,selected].T,rcond=None)[0]
        constant[:,j] = y[:,j]-y[:,selected].mean(axis=1)
        affine[:,j] = y[:,j]-np.array([1.,x[j]])@coefficients
    return [float(np.sqrt(np.mean(r*r))) for r in (constant,affine)]


def calibration(rows,pivot,instrument,windows=None,*,monitor=False,alarm_threshold=None,weak_threshold=None,
                multiscale_threshold=None,adaptive_threshold=None,transition_plan=None):
    width = len(rows[0]) if isinstance(rows,list) and rows and isinstance(rows[0],list) else 3
    if width not in (3,4,5):
        raise ValueError('Для линий стандарта допустимы три, четыре или пять столбцов.')
    ids,reference,data = frames(rows,line_width=width)
    if pivot is None:
        pivot = .5*(reference[0]+reference[-1])
    span = reference[-1]-reference[0]
    if span<1.e-3 or np.diff(reference).min()<1.e-6:
        raise ValueError('Эталонные линии должны иметь различимые волновые числа.')
    if windows is not None:
        if width<4:
            raise ValueError('Для скользящей проверки нужны временные метки.')
        from spectrometer_repeatability import decompose
        return dict(decomposition=decompose(ids,reference,data,pivot,windows,monitor=monitor,
                                           alarm_threshold=alarm_threshold,weak_threshold=weak_threshold,
                                           multiscale_threshold=multiscale_threshold,adaptive_threshold=adaptive_threshold,
                                           transition_plan=transition_plan))
    x = (reference-reference.mean())/span
    displacement = data[:,:,0]-reference
    design = np.column_stack((np.ones(len(x)),x))
    coef = np.linalg.lstsq(design,displacement.T,rcond=None)[0].T
    slopes = coef[:,1]/span
    shifts = coef[:,0]+slopes*(pivot-reference.mean())
    params = np.column_stack((shifts,slopes*1.e6))
    train = params[::2]
    mean = train.mean(axis=0)
    cov = np.cov(train,rowvar=False)
    sigma = np.sqrt(np.maximum(0.,cov.diagonal()))
    rho = np.clip(cov[0,1]/np.prod(sigma),-1.,1.) if np.all(sigma>0) else 0.
    before,after = heldout_line_error(x,displacement[1::2])
    dx = (reference-pivot)*1.e-6
    residual = displacement[1::2]-mean[0]-mean[1]*dx
    def coverage(a,b,r):
        width = 1.959963984540054*np.hypot(a+b*r*dx,b*np.sqrt(1.-r*r)*dx)
        return int(np.count_nonzero(abs(residual)<=width))
    expected = coverage(instrument[0],instrument[1],instrument[2])
    fitted = coverage(sigma[0],sigma[1],rho)
    result = dict(pivot_cm=float(pivot),train_count=len(train),test_count=len(params[1::2]),
                mean_zero_cm=float(mean[0]),mean_slope_ppm=float(mean[1]),
                zero_sigma_cm=float(sigma[0]),slope_sigma_ppm=float(sigma[1]),rho=float(rho),
                covariance=cov.tolist(),offset_only_rmse_cm=before,affine_rmse_cm=after,
                configured_in_95=expected,fitted_in_95=fitted,test_lines=residual.size,
                repeats=[dict(repeat=k,group='train' if j%2==0 else 'test',zero_cm=float(p[0]),slope_ppm=float(p[1]))
                         for j,(k,p) in enumerate(zip(ids,params))])
    if width>=4:
        from spectrometer_repeatability import decompose
        result['decomposition'] = decompose(ids,reference,data,pivot)
    return result


def noise_statistics(indices,data):
    if not np.all(data[:,:,1]==data[:1,:,1]):
        raise ValueError('Стандартная неопределённость каждого отсчёта должна быть одинаковой во всех его повторах.')
    photons = data[:,:,0]
    scaled = (photons-photons.mean(axis=0))/data[0,:,1]
    # Normalize per bin before pooling products. This gives equal weight
    # to each available pair and keeps rho independent of its amplitude.
    scale = abs(scaled).max(initial=0.)
    if not np.isfinite(scale):
        raise ValueError('Слишком велико отношение разброса к неопределённости отсчёта.')
    z = scaled/scale if scale else scaled
    strength = float(scale*np.sqrt(np.sum(z*z)/((len(z)-1)*len(indices))))
    norms = np.linalg.norm(z,axis=0)
    unit = np.divide(z,norms,out=np.zeros_like(z),where=norms>0)
    corr = unit.T @ unit
    distance = indices[None,:]-indices[:,None]
    valid = (norms[:,None]>0)&(norms[None,:]>0)
    return distance,corr,valid,strength


def noise(rows,configured):
    ids,indices,data = frames(rows,noise=True)
    if not np.all(data[:,:,1]==data[:1,:,1]):
        raise ValueError('Неопределённость отсчёта должна быть постоянной между повторами.')
    lag,corr,valid,scale_train = noise_statistics(indices,data[::2])
    adjacent = (lag==1)&valid
    if not adjacent.any():
        raise ValueError('Для оценки rho нужны соседние отсчёты с ненулевым разбросом.')
    fitted = float(np.clip(corr[adjacent].mean(),-.99,.99))
    lag,corr,valid,scale_test = noise_statistics(indices,data[1::2])
    pairs = (lag>0)&valid
    if not np.any(pairs&(lag==1)):
        raise ValueError('Проверочные повторы должны содержать соседние отсчёты с ненулевым разбросом.')
    before = configured**lag[pairs]
    after = fitted**lag[pairs]
    rmse = lambda pred:float(np.sqrt(np.mean((corr[pairs]-pred)**2)))
    lags = []
    for distance in np.unique(lag[pairs]):
        match = pairs&(lag==distance)
        lags.append(dict(lag=int(distance),pairs=int(match.sum()),observed=float(corr[match].mean()),
                         configured=float(configured**distance),fitted=float(fitted**distance)))
    return dict(train_count=len(data[::2]),test_count=len(data[1::2]),bins=len(indices),rho=fitted,
                configured_rho=configured,configured_rmse=rmse(before),fitted_rmse=rmse(after),
                independent_rmse=rmse(0.),scale_train=scale_train,scale_test=scale_test,lags=lags)


def analyze(options,*,windows=None,monitor=False,alarm_threshold=None,weak_threshold=None,
            multiscale_threshold=None,adaptive_threshold=None,transition_plan=None):
    lines = options.get('lines',[])
    readout = options.get('noise',[])
    pivot = options.get('pivot')
    configured = options.get('rho',0.)
    if not (lines or readout):
        raise ValueError('Загрузите повторные измерения линий или шума.')
    if (pivot is not None and (type(pivot) not in (int,float) or not np.isfinite(pivot) or not 0<=pivot<=1.e9)
        or type(configured) not in (int,float) or not np.isfinite(configured) or abs(configured)>.99):
        raise ValueError('Проверьте опорное волновое число и коэффициент корреляции шума.')
    instrument = [options.get(key,0.) for key in ('zero_sigma_cm','slope_sigma_ppm','calibration_rho')]
    if any(type(x) not in (int,float) or not np.isfinite(x) or not lo<=x<=hi
           for x,(lo,hi) in zip(instrument,[(0.,1.e8),(0.,1.e6),(-1.,1.)])):
        raise ValueError('Проверьте параметры действующей калибровки.')
    return dict(calibration=calibration(lines,pivot,instrument,windows,monitor=monitor,
                                       alarm_threshold=alarm_threshold,weak_threshold=weak_threshold,
                                       multiscale_threshold=multiscale_threshold,
                                       adaptive_threshold=adaptive_threshold,transition_plan=transition_plan) if lines else None,
                noise=noise(readout,configured) if readout else None)
