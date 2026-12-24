"""Fit a horizon- and alarm-strength-dependent forecast transition policy."""
from collections import defaultdict
import math

TRANSITION_REPEATS = 6
DURATIONS = (0,3,6,9,12)
SMOOTH_DURATIONS = DURATIONS[1:]
POST_ALARM_REPEATS = max(DURATIONS)
CONFIDENCE_BANDS = ('near','moderate','high')
CONFIDENCE_EDGES = (1.15,1.40)
ALARM_KINDS = ('step','slope')
MIN_SERIES = 6
SWITCH_THRESHOLDS = (None,2.,1.7,1.4,1.15,1.)


def confidence_band(ratio):
    return CONFIDENCE_BANDS[sum(ratio>=edge for edge in CONFIDENCE_EDGES)]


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


def threshold_duration(policy,horizon,ratio,kind,threshold):
    if threshold is not None and ratio>=threshold:
        return 0
    return selected_duration(policy,horizon,ratio,kind)


def tuned_hybrid_duration(policy,horizon,ratio,kind):
    entry = policy['switch_policy']['horizons'][str(horizon)].get(kind)
    if entry is None:
        return hybrid_duration(policy,horizon,ratio,kind)
    return threshold_duration(policy,horizon,ratio,kind,entry['min_ratio'])


def fit_switch_policy(rows,horizons):
    """Score paired first-alarm forecasts for each candidate and horizon."""
    models = {f'{switch_candidate(i)}_online':i for i in range(len(SWITCH_THRESHOLDS))}
    groups = defaultdict(list)
    for row in rows:
        if (row['model'] in models and row['alarm_index']==1 and row['alarm_kind'] in ALARM_KINDS
                and row['alarm_age']<POST_ALARM_REPEATS):
            groups[row['horizon_repeats'],row['alarm_kind']].append(row)
    horizons_policy = {}
    for h in horizons:
        entries = {}
        for kind in ALARM_KINDS:
            baseline = CONFIDENCE_EDGES[-1] if kind=='slope' else None
            records = groups[h,kind]
            widths,series = defaultdict(list),defaultdict(set)
            for row in records:
                i = models[row['model']]
                if SWITCH_THRESHOLDS[i]==baseline:
                    widths[row['quantity']].append(row['upper_95']-row['lower_95'])
                series[i].add(row['series'])
            count = len(series[0])
            if count and any(series[i]!=series[0] for i in range(len(SWITCH_THRESHOLDS))):
                raise ValueError('Кандидаты порога должны проверяться на одних и тех же сериях.')
            scales = {q:max(math.fsum(values)/len(values),1.e-12) for q,values in widths.items()}
            losses,immediate = defaultdict(lambda:defaultdict(list)),defaultdict(set)
            for row in records:
                i = models[row['model']]
                lo,hi,y = row['lower_95'],row['upper_95'],row['observed']
                score = (hi-lo+40.*(max(lo-y,0.)+max(y-hi,0.)))/scales[row['quantity']]
                losses[i][row['series']].append(score)
                threshold = SWITCH_THRESHOLDS[i]
                if threshold is not None and row['alarm_ratio']>=threshold:
                    immediate[i].add(row['series'])
            candidates = []
            for i,threshold in enumerate(SWITCH_THRESHOLDS):
                means = [math.fsum(values)/len(values) for values in losses[i].values()]
                candidates.append(dict(min_ratio=threshold,score=math.fsum(means)/len(means) if means else None,
                                       immediate_series=len(immediate[i])))
            best = (min(candidates,key=lambda x:(x['score'],x['min_ratio']!=baseline))
                    if count>=MIN_SERIES else dict(min_ratio=baseline))
            entries[kind] = dict(min_ratio=best['min_ratio'],series_n=count,
                                 source='tuned' if count>=MIN_SERIES else 'fixed_hybrid',candidates=candidates)
        horizons_policy[str(h)] = entries
    return dict(candidates=list(SWITCH_THRESHOLDS),min_series=MIN_SERIES,
                post_alarm_repeats=POST_ALARM_REPEATS,horizons=horizons_policy)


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
