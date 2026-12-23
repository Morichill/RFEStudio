"""Model selection and split conformal intervals for independent standard series."""
from collections import defaultdict

import numpy as np

MODELS = ('linear','linear_time','quadratic','quadratic_time')
QUANTITIES = ('zero_cm','slope_ppm')
REGIMES = ('stable','changed')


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


def choose(selected,horizon,models):
    errors = np.array([
        [np.mean([(row['observed']-row['prediction'])**2
                  for row in selected[horizon,model,quantity]]) for quantity in QUANTITIES]
        for model in models
    ])
    # Compare both outputs without adding squared cm^-1 to squared ppm.
    scale = np.where(errors[0]>0,errors[0],errors.max(axis=0))
    normalized = np.divide(errors,scale,out=np.zeros_like(errors),where=scale>0).mean(axis=1)
    return dict(model=models[int(normalized.argmin())],selection_loss=dict(zip(models,normalized.tolist())))


def fit(selection,calibration,horizons):
    selected,calibrated = groups(selection),groups(calibration)
    fitted = {horizon:choose(selected,horizon,MODELS) for horizon in horizons}
    for horizon,entry in fitted.items():
        entry['interval_scale'] = {q:conformal_scale(calibrated[horizon,entry['model'],q]) for q in QUANTITIES}
    return fitted


def fit_adaptive(selection,calibration,horizons,baseline):
    selected = {regime:groups(row for row in selection if row['regime']==regime) for regime in REGIMES}
    calib = {regime:groups(row for row in calibration if row['regime']==regime) for regime in REGIMES}
    fitted = {}
    for horizon in horizons:
        entries,pools = {},{}
        for regime in REGIMES:
            count = len(selected[regime][horizon,'linear','zero_cm'])
            candidates = MODELS+tuple(f'recent_{name}' for name in MODELS) if regime=='changed' else MODELS
            entry = choose(selected[regime],horizon,candidates) if count>=8 else dict(model=baseline[horizon]['model'])
            name = entry['model']
            pools[regime] = {q:calib[regime][horizon,name,q] for q in QUANTITIES}
            entries[regime] = dict(entry,selection_n=count,calibration_n=len(pools[regime]['zero_cm']))
        stratified = all(entry['calibration_n']>=19 for entry in entries.values())
        pooled = {q:pools['stable'][q]+pools['changed'][q] for q in QUANTITIES}
        for regime,entry in entries.items():
            samples = pools[regime] if stratified else pooled
            entry.update(interval_scope=regime if stratified else 'pooled',
                         interval_scale={q:conformal_scale(samples[q]) for q in QUANTITIES})
        fitted[horizon] = entries
    return fitted


def apply(policy,rows,adaptive=False):
    """Yield nominal and calibrated variants of each chosen forecast."""
    for row in rows:
        entry = policy[row['horizon_repeats']]
        if adaptive:
            entry = entry[row['regime']]
        if row['model'] != entry['model']:
            continue
        common = dict(row,source_model=entry['model'])
        prefix = 'adaptive' if adaptive else 'auto'
        yield dict(common,model=f'{prefix}_raw')
        width = radius(row)*entry['interval_scale'][row['quantity']]
        low,high = row['prediction']-width,row['prediction']+width
        yield dict(common,model=f'{prefix}_calibrated',lower_95=low,upper_95=high,
                   inside_95=low<=row['observed']<=high)
