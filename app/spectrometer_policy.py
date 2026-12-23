"""Model selection and split conformal intervals for independent standard series."""
from collections import defaultdict

import numpy as np


def groups(rows):
    result = defaultdict(list)
    for row in rows:
        result[row['horizon_repeats'],row['model'],row['quantity']].append(row)
    return result


def radius(row):
    return .5*(row['upper_95']-row['lower_95'])


def conformal_scale(rows):
    count = len(rows)
    rank = (95*(count+1)+99)//100
    if rank>count:
        raise ValueError('Для конечного 95% интервала нужны не менее 19 калибровочных серий.')
    widths = np.array([radius(row) for row in rows])
    if np.any(~np.isfinite(widths)) or np.any(widths<=0):
        raise ValueError('Калибровка требует конечных положительных полуширин исходных интервалов.')
    residuals = np.array([abs(row['observed']-row['prediction']) for row in rows])
    return float(np.sort(residuals/widths)[rank-1])


def fit(selection,calibration,horizons):
    selected,calibrated = groups(selection),groups(calibration)
    models = ('linear','linear_time','quadratic','quadratic_time')
    quantities = ('zero_cm','slope_ppm')
    policy = {}
    for horizon in horizons:
        errors = np.array([
            [np.mean([(row['observed']-row['prediction'])**2
                      for row in selected[horizon,model,quantity]]) for quantity in quantities]
            for model in models
        ])
        # Compare both outputs without adding squared cm^-1 to squared ppm.
        scale = np.where(errors[0]>0,errors[0],errors.max(axis=0))
        normalized = np.divide(errors,scale,out=np.zeros_like(errors),where=scale>0).mean(axis=1)
        name = models[int(normalized.argmin())]
        policy[horizon] = dict(model=name,selection_loss=dict(zip(models,normalized.tolist())),
                               interval_scale={q:conformal_scale(calibrated[horizon,name,q]) for q in quantities})
    return policy


def apply(policy,rows):
    """Yield nominal and calibrated variants of each chosen forecast."""
    for row in rows:
        entry = policy[row['horizon_repeats']]
        if row['model'] != entry['model']:
            continue
        common = dict(row,source_model=entry['model'])
        yield dict(common,model='auto_raw')
        width = radius(row)*entry['interval_scale'][row['quantity']]
        low,high = row['prediction']-width,row['prediction']+width
        yield dict(common,model='auto_calibrated',lower_95=low,upper_95=high,
                   inside_95=low<=row['observed']<=high)
