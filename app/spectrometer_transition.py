"""Fit a horizon- and alarm-strength-dependent forecast transition policy."""
from collections import defaultdict
import math

TRANSITION_REPEATS = 6
DURATIONS = (0,3,6,9,12)
SMOOTH_DURATIONS = DURATIONS[1:]
POST_ALARM_REPEATS = max(DURATIONS)
CONFIDENCE_BANDS = ('near','moderate','high')
CONFIDENCE_EDGES = (1.15,1.40)
MIN_SERIES = 6


def confidence_band(ratio):
    return CONFIDENCE_BANDS[sum(ratio>=edge for edge in CONFIDENCE_EDGES)]


def duration_model(duration):
    if duration==0:
        return 'adaptive_windows'
    if duration==TRANSITION_REPEATS:
        return 'adaptive_smooth'
    return f'transition_{duration}'


def selected_duration(policy,horizon,ratio):
    return policy['horizons'][str(horizon)]['bands'][confidence_band(ratio)]['duration']


def fit_transition_policy(rows,horizons):
    """Use only the supplied tuning series, weighting a series once per objective."""
    model_durations = {f'{duration_model(d)}_online':d for d in DURATIONS}
    selected = defaultdict(list)
    for row in rows:
        if row['model'] in model_durations and row['alarm_age'] is not None and row['alarm_age']<POST_ALARM_REPEATS:
            selected[row['horizon_repeats']].append(row)
    policy = dict(candidates=list(SMOOTH_DURATIONS),baseline_duration=0,confidence_edges=list(CONFIDENCE_EDGES),
                  post_alarm_repeats=POST_ALARM_REPEATS,min_series=MIN_SERIES,horizons={})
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
            losses[('pooled',*key)].append(score)
            losses[(confidence_band(row['alarm_ratio']),*key)].append(score)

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
        policy['horizons'][str(horizon)] = dict(pooled_duration=pooled,series_n=count,scores=averages,bands=bands)
    return policy
