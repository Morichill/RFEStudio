"""Decompose dated reference-line fits into drift and random variance."""
import numpy as np


def decompose(ids,reference,data,pivot,windows=None,*,monitor=False,alarm_threshold=None,weak_threshold=None,
              multiscale_threshold=None,adaptive_threshold=None,transition_plan=None):
    time = data[:,0,1]
    if np.any(data[:,:,1]!=time[:,None]) or len(np.unique(time))!=len(time):
        raise ValueError('У линий одного повтора время должно совпадать, у разных повторов различаться.')
    order = np.argsort(time)
    time = time[order]
    data = data[order]
    span = time[-1]-time[0]
    if span<1.e-3:
        raise ValueError('Для оценки дрейфа длительность серии должна быть не менее 1 мс.')
    t = ((time-time[0])/span)
    t -= t.mean()
    frequency_span = reference[-1]-reference[0]
    centre = reference.mean()
    x = (reference-centre)/frequency_span
    design = np.column_stack((np.ones(len(x)),x))
    transform = np.array([[1.,(pivot-centre)/frequency_span],[0.,1.e6/frequency_span]])
    temporal_covariance_scale = None
    centre_variance = None
    if data.shape[2]==2:
        # Pool within-repeat affine residuals under a common centre variance.
        offsets = data[:,:,0]-reference
        coef = np.linalg.lstsq(design,offsets.T,rcond=None)[0]
        error = offsets-coef.T@design.T
        if windows is not None:
            # Keep unit covariances until the current training prefix sets the scale.
            centre_variance = np.sum(error**2,axis=1)/(len(x)-2)
            pooled_sigma = 1.
        else:
            pooled_sigma = float(np.sqrt(np.sum(error**2)/(len(t)*(len(x)-2))))
        if windows is None and len(t)>=12 and pooled_sigma:
            from spectrometer_temporal import split_count
            n = split_count(len(t))
            temporal_covariance_scale = float(np.sum(error[:n]**2)/(n*(len(x)-2)*pooled_sigma**2))
        data = np.concatenate((data,np.full((*data.shape[:2],1),pooled_sigma)),axis=2)
    else:
        pooled_sigma = None
    # Work in scaled spectral coordinates for rank and PSD checks.
    fits,fit_covariance = [],[]
    for observed,_,sigma in data.transpose(0,2,1):
        scale = float(sigma.max())
        weights = scale/sigma if scale else np.ones_like(sigma)
        weighted = design*weights[:,None]
        u,s,vh = np.linalg.svd(weighted,full_matrices=False)
        if s[-1]<=s[0]*1.e-10:
            raise ValueError('Неопределённости центров не позволяют устойчиво оценить нуль и наклон.')
        inverse = vh.T/s
        fits.append(inverse@(u.T@((observed-reference)*weights)))
        fit_covariance.append((inverse@inverse.T)*scale**2)
    fits = np.asarray(fits)
    fit_covariance = np.asarray(fit_covariance)
    if windows is not None:
        from spectrometer_temporal import rolling
        horizons,min_train = windows[:2]
        adaptive = len(windows)>2 and windows[2]
        if monitor in ('null_multiscale','null_adaptive_windows'):
            from spectrometer_online import multiscale_null_peaks
            return dict(repeats=len(time),**multiscale_null_peaks(
                time,fits,fit_covariance,min_train,centre_variance,adaptive=monitor=='null_adaptive_windows'))
        if monitor in ('null','null_weak'):
            from spectrometer_online import null_peak
            if monitor=='null_weak':
                scores = null_peak(time,fits,fit_covariance,min_train,centre_variance,two_stage=True)
                return dict(repeats=len(time),**scores)
            return dict(repeats=len(time),peak=null_peak(time,fits,fit_covariance,min_train,centre_variance))
        if monitor:
            from spectrometer_online import replay
            folds = replay(time,fits,fit_covariance,transform,horizons,min_train,centre_variance,
                           alarm_threshold=alarm_threshold,weak_threshold=weak_threshold,
                           multiscale_threshold=multiscale_threshold,adaptive_threshold=adaptive_threshold,
                           alarms_only=monitor=='audit',transition_plan=transition_plan)
        else:
            folds = rolling(time,fits,fit_covariance,transform,horizons,min_train,centre_variance,adaptive=adaptive)
        return dict(pivot_cm=float(pivot),duration_s=float(span),
                    repeats=[dict(repeat=ids[k],time_s=float(tm),zero_cm=float(p[0]),slope_ppm=float(p[1]))
                             for k,tm,p in zip(order,time,fits@transform.T)],
                    windows=folds)
    mean = fits.mean(axis=0)
    tt = t@t
    drift = t@fits/tt
    predicted = mean+t[:,None]*drift
    residual = fits-predicted
    leverage = 1./len(t)+t*t/tt
    dof = len(t)-2
    total = residual.T@residual/dof
    centroid = np.einsum('n,nij->ij',1.-leverage,fit_covariance)/dof
    difference = total-centroid
    values,vectors = np.linalg.eigh(difference)
    clipped = bool(values[0]<-1.e-12*max(abs(total).max(),abs(centroid).max()))
    repeat = (vectors*np.maximum(0.,values))@vectors.T
    rate_factor = 3600./span
    drift_cov = (repeat/tt+np.einsum('n,nij->ij',t*t,fit_covariance)/(tt*tt))*rate_factor**2

    def covariance(matrix):
        return (transform@matrix@transform.T).tolist()

    def uncertainty(matrix,vector):
        return float(np.sqrt(max(0.,vector@matrix@vector)))

    rates = transform@drift*rate_factor
    rate_sigma = np.sqrt(np.maximum(0.,np.diag(covariance(drift_cov))))
    temporal = None
    if len(time)>=12:
        from spectrometer_temporal import analyze
        uncertainty_scale = 1. if temporal_covariance_scale is None else temporal_covariance_scale
        temporal = analyze(time,fits,fit_covariance*uncertainty_scale,transform)
    return dict(temporal=temporal,duration_s=float(span),pivot_cm=float(pivot),pooled_centre_sigma_cm=pooled_sigma,
                zero_drift_cm_per_h=float(rates[0]),
                slope_drift_ppm_per_h=float(rates[1]),zero_rate_sigma=float(rate_sigma[0]),
                slope_rate_sigma=float(rate_sigma[1]),centroid_covariance=covariance(centroid),
                repeatability_covariance=covariance(repeat),detrended_covariance=covariance(total),
                unresolved_component=clipped,
                lines=[dict(reference_cm=float(nu),input_centre_rms_cm=float(np.linalg.norm(sigma)/np.sqrt(len(t))),
                            centre_fit_sigma_cm=uncertainty(centroid,v),repeatability_sigma_cm=uncertainty(repeat,v),
                            detrended_sigma_cm=uncertainty(total,v),drift_cm_per_h=float(v@drift*rate_factor))
                       for nu,sigma,v in zip(reference,data[:,:,2].T,design)],
                repeats=[dict(repeat=ids[k],time_s=float(tm),zero_cm=float(p[0]),slope_ppm=float(p[1]),
                              drift_zero_cm=float(f[0]),drift_slope_ppm=float(f[1]),
                              residual_zero_cm=float(r[0]),residual_slope_ppm=float(r[1]))
                         for k,tm,p,f,r in zip(order,time,fits@transform.T,predicted@transform.T,residual@transform.T)])
