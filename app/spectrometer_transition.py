"""Fit a horizon- and alarm-strength-dependent forecast transition policy."""
from collections import defaultdict
import math

import numpy as np

TRANSITION_REPEATS = 6
DURATIONS = (0,3,6,9,12)
SMOOTH_DURATIONS = DURATIONS[1:]
POST_ALARM_REPEATS = max(DURATIONS)
CONFIDENCE_BANDS = ('near','moderate','high')
CONFIDENCE_EDGES = (1.15,1.40)
ALARM_KINDS = ('step','slope')
MIN_SERIES = 6
SWITCH_THRESHOLDS = (None,2.,1.7,1.4,1.15,1.)
NOISE_SWITCH = dict(window_repeats=16,lag_repeats=2,min_multiplier=.75,max_multiplier=1.6)
NOISE_STRENGTHS = (0.,.25,.5,.75,1.,1.5,2.)
NOISE_BANDS = ('low','nominal','high')
NOISE_EDGES = (.9,1.3)
MIN_NOISE_BAND_SERIES = 12


def local_noise_scale(clock,values):
    """MAD of three-point residuals with unit white-noise gain."""
    dt = np.diff(clock)
    fraction = (dt[:-1]/(dt[:-1]+dt[1:]))[:,None]
    residual = ((values[1:-1]-values[:-2])-fraction*(values[2:]-values[:-2]))
    residual /= np.sqrt(1.+fraction**2+(1.-fraction)**2)
    return np.median(np.abs(residual-np.median(residual,axis=0)),axis=0)


class SwitchNoise:
    def __init__(self,clock,values,min_train,config):
        self.reference = local_noise_scale(clock[:min_train],values[:min_train])
        self.clock,self.values,self.min_train,self.config = clock,values,min_train,config

    def at(self,n):
        end = n-self.config['lag_repeats']
        if end<=self.min_train:
            return 1.,1.
        start = end-self.config['window_repeats']-2
        scale = local_noise_scale(self.clock[start:end],self.values[start:end])
        relative = np.divide(scale,self.reference,out=np.ones_like(scale),
                             where=self.reference>np.finfo(float).eps)
        ratio = float(np.hypot(*relative)/math.sqrt(2.))
        multiplier = min(self.config['max_multiplier'],max(self.config['min_multiplier'],math.sqrt(ratio)))
        return ratio,multiplier


def confidence_band(ratio):
    return CONFIDENCE_BANDS[sum(ratio>=edge for edge in CONFIDENCE_EDGES)]


def noise_band(ratio,edges=NOISE_EDGES):
    return NOISE_BANDS[sum(ratio>=edge for edge in edges)]


def duration_model(duration):
    if duration==0:
        return 'adaptive_windows'
    if duration==TRANSITION_REPEATS:
        return 'adaptive_smooth'
    return f'transition_{duration}'


def selected_duration(policy,horizon,ratio,kind=None):
    entry = policy['horizons'][str(horizon)]
    band = confidence_band(ratio)
    if kind in entry.get('kinds',{}):
        return entry['kinds'][kind]['bands'][band]['duration']
    return entry['bands'][band]['duration']


def hybrid_duration(policy,horizon,ratio,kind):
    switch = policy['hybrid_switch']
    if kind==switch['kind'] and ratio>=switch['min_ratio']:
        return 0
    return selected_duration(policy,horizon,ratio,kind)


def switch_candidate(index):
    return f'switch_candidate_{index}'


def strength_candidate(index):
    return f'strength_candidate_{index}'


def threshold_duration(policy,horizon,ratio,kind,threshold):
    if threshold is not None and ratio>=threshold:
        return 0
    return selected_duration(policy,horizon,ratio,kind)


def tuned_hybrid_duration(policy,horizon,ratio,kind):
    return threshold_duration(policy,horizon,ratio,kind,tuned_switch_threshold(policy,horizon,kind))


def tuned_switch_threshold(policy,horizon,kind,multiplier=1.):
    entry = policy['switch_policy']['horizons'][str(horizon)].get(kind)
    fallback = policy['hybrid_switch']
    base = fallback['min_ratio'] if kind==fallback['kind'] else None
    if entry is not None:
        base = entry['min_ratio']
    return None if base is None else max(1.,base*multiplier)


def step_noise_threshold(policy,horizon,kind,multiplier,strength):
    if kind=='slope':
        return 1.
    config = policy['noise_switch']
    effective = min(config['max_multiplier'],max(config['min_multiplier'],multiplier**strength))
    return tuned_switch_threshold(policy,horizon,kind,effective)


def fit_switch_policy(rows,horizons,*,noise_strength=False,min_series=MIN_SERIES):
    """Score paired first-alarm forecasts for each candidate and horizon."""
    grid = NOISE_STRENGTHS if noise_strength else SWITCH_THRESHOLDS
    candidate_name = strength_candidate if noise_strength else switch_candidate
    parameter = 'strength' if noise_strength else 'min_ratio'
    kinds = ('step',) if noise_strength else ALARM_KINDS
    models = {f'{candidate_name(i)}_online':i for i in range(len(grid))}
    groups = defaultdict(list)
    for row in rows:
        if (row['model'] in models and row['alarm_index']==1 and row['alarm_kind'] in kinds
                and row['alarm_age']<POST_ALARM_REPEATS):
            groups[row['horizon_repeats'],row['alarm_kind']].append(row)
    horizons_policy = {}
    for h in horizons:
        entries = {}
        for kind in kinds:
            baseline = 1. if noise_strength else CONFIDENCE_EDGES[-1] if kind=='slope' else None
            records = groups[h,kind]
            widths,series = defaultdict(list),defaultdict(set)
            for row in records:
                i = models[row['model']]
                if grid[i]==baseline:
                    widths[row['quantity']].append(row['upper_95']-row['lower_95'])
                series[i].add(row['series'])
            count = len(series[0])
            if any(series[i]!=series[0] for i in range(len(grid))):
                raise ValueError('Кандидаты порога должны проверяться на одних и тех же сериях.')
            scales = {q:max(math.fsum(values)/len(values),1.e-12) for q,values in widths.items()}
            losses,immediate = defaultdict(lambda:defaultdict(list)),defaultdict(set)
            for row in records:
                i = models[row['model']]
                lo,hi,y = row['lower_95'],row['upper_95'],row['observed']
                score = (hi-lo+40.*(max(lo-y,0.)+max(y-hi,0.)))/scales[row['quantity']]
                losses[i][row['series']].append(score)
                threshold = grid[i]
                abrupt = (row['chosen_duration']==0 if noise_strength else
                          threshold is not None and row['alarm_ratio']>=threshold)
                if abrupt:
                    immediate[i].add(row['series'])
            candidates = []
            for i,value in enumerate(grid):
                means = [math.fsum(values)/len(values) for values in losses[i].values()]
                candidates.append({parameter:value,'score':math.fsum(means)/len(means) if means else None,
                                   'immediate_series':len(immediate[i])})
            best = min(candidates,key=lambda x:(x['score'],x[parameter]!=baseline)) if count>=min_series else None
            fallback = 'current_strength' if noise_strength else 'fixed_hybrid'
            entries[kind] = {parameter:best[parameter] if best is not None else baseline,'series_n':count,
                             'source':'tuned' if best is not None else fallback,'candidates':candidates}
        horizons_policy[str(h)] = entries
    return dict(candidates=list(grid),min_series=min_series,
                post_alarm_repeats=POST_ALARM_REPEATS,horizons=horizons_policy)


def fit_banded_noise_strength(rows,horizons):
    pooled = fit_switch_policy(rows,horizons,noise_strength=True)
    samples = defaultdict(list)
    for row in rows:
        samples[noise_band(row['alarm_noise_ratio'])].append(row)
    for band in NOISE_BANDS:
        fitted = fit_switch_policy(samples[band],horizons,noise_strength=True,min_series=MIN_NOISE_BAND_SERIES)
        for horizon,entry in pooled['horizons'].items():
            result = fitted['horizons'][horizon]['step']
            if result['source']!='tuned':
                result.update(strength=entry['step']['strength'],source='pooled')
            entry['step'].setdefault('noise_bands',{})[band] = result
    pooled.update(noise_edges=list(NOISE_EDGES),min_noise_band_series=MIN_NOISE_BAND_SERIES)
    return pooled


def noise_strength_at(policy,horizon,noise_ratio):
    entry = policy['horizons'][str(horizon)]['step']
    if 'noise_bands' in entry:
        return entry['noise_bands'][noise_band(noise_ratio,policy['noise_edges'])]['strength']
    return entry['strength']


def fit_transition_policy(rows,horizons,*,by_kind=False):
    """Use only the supplied tuning series, weighting a series once per objective."""
    model_durations = {f'{duration_model(d)}_online':d for d in DURATIONS}
    selected = defaultdict(list)
    for row in rows:
        if row['model'] in model_durations and row['alarm_age'] is not None and row['alarm_age']<POST_ALARM_REPEATS:
            selected[row['horizon_repeats']].append(row)
    policy = dict(candidates=list(SMOOTH_DURATIONS),baseline_duration=0,confidence_edges=list(CONFIDENCE_EDGES),
                  post_alarm_repeats=POST_ALARM_REPEATS,min_series=MIN_SERIES,horizons={})
    if by_kind:
        policy['alarm_kinds'] = list(ALARM_KINDS)
    for horizon in horizons:
        records = selected[horizon]
        widths = defaultdict(list)
        for row in records:
            if model_durations[row['model']]==0:
                widths[row['quantity']].append(row['upper_95']-row['lower_95'])
        scales = {q:max(math.fsum(w)/len(w),1.e-12) for q,w in widths.items()}
        losses = defaultdict(list)
        for row in records:
            lo,hi,y = row['lower_95'],row['upper_95'],row['observed']
            score = (hi-lo+40.*(max(lo-y,0.)+max(y-hi,0.)))/scales[row['quantity']]
            duration = model_durations[row['model']]
            key = duration,row['series']
            band = confidence_band(row['alarm_ratio'])
            losses[('pooled',*key)].append(score)
            losses[(band,*key)].append(score)
            kind = row.get('alarm_kind')
            if by_kind and kind in ALARM_KINDS:
                losses[((kind,'pooled'),*key)].append(score)
                losses[((kind,band),*key)].append(score)

        def summarize(band):
            per_duration = defaultdict(list)
            for (key,duration,_),series_losses in losses.items():
                if key==band:
                    per_duration[duration].append(math.fsum(series_losses)/len(series_losses))
            averages = {str(d):math.fsum(values)/len(values) for d,values in per_duration.items()}
            count = len(per_duration[0])
            if count and set(per_duration)!=set(DURATIONS):
                raise ValueError('Группа подбора содержит разные наборы длительностей.')
            return count,averages

        count,averages = summarize('pooled')
        pooled = min(SMOOTH_DURATIONS,key=lambda d:(averages[str(d)],d)) if count>=MIN_SERIES else TRANSITION_REPEATS
        bands = {}
        for band in CONFIDENCE_BANDS:
            available,scores = summarize(band)
            use_band = available>=MIN_SERIES
            duration = min(SMOOTH_DURATIONS,key=lambda d:(scores[str(d)],d)) if use_band else pooled
            source = band if use_band else 'pooled' if count>=MIN_SERIES else 'default'
            bands[band] = dict(duration=duration,series_n=available,source=source,scores=scores)
        entry = dict(pooled_duration=pooled,series_n=count,scores=averages,bands=bands)
        if by_kind:
            kinds = {}
            for kind in ALARM_KINDS:
                kind_count,kind_scores = summarize((kind,'pooled'))
                kind_best = (min(SMOOTH_DURATIONS,key=lambda d:(kind_scores[str(d)],d))
                             if kind_count>=MIN_SERIES else None)
                subgroups = {}
                for band in CONFIDENCE_BANDS:
                    available,scores = summarize((kind,band))
                    if available>=MIN_SERIES:
                        duration = min(SMOOTH_DURATIONS,key=lambda d:(scores[str(d)],d))
                        source = 'kind_band'
                    elif kind_best is not None:
                        duration,source = kind_best,'kind_pooled'
                    else:
                        duration,source = bands[band]['duration'],f'shared_{bands[band]["source"]}'
                    subgroups[band] = dict(duration=duration,series_n=available,source=source,scores=scores)
                kinds[kind] = dict(pooled_duration=kind_best,series_n=kind_count,scores=kind_scores,bands=subgroups)
            entry['kinds'] = kinds
        policy['horizons'][str(horizon)] = entry
    return policy
