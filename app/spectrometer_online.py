"""Causal replay of repeated drift changes and delayed interval feedback."""
import math

import numpy as np

from spectrometer_temporal import CHANGE_SCORE,detect_change,model
from spectrometer_policy import QUANTITIES
from spectrometer_transition import (DURATIONS,NOISE_STRENGTHS,POST_ALARM_REPEATS,SWITCH_THRESHOLDS,TRANSITION_REPEATS,
                                     SwitchNoise,duration_model,hybrid_duration,noise_band,noise_strength_at,
                                     selected_duration,step_noise_threshold,strength_candidate,switch_candidate,
                                     threshold_duration,tuned_hybrid_duration,tuned_switch_threshold)
from spectrometer_weak_change import MULTISCALE_WINDOWS,SINGLE_WINDOW,WeakEvidence

DETECTOR_WINDOW = 48
MODEL = (1,True)


def scan(clock,values,noise,begin):
    cut,score = detect_change(clock[begin:],values[begin:],noise[begin:],threshold=-np.inf)
    return (cut+begin,score) if cut is not None else (None,None)


def confirmed_score(previous,current):
    cut,score = current
    return min(previous[1],score) if cut is not None and cut==previous[0] else -np.inf


def prefix_noise(covariances,centre_variance,n):
    noise = covariances[:n]
    return noise if centre_variance is None else noise*centre_variance[:n].mean()


def null_peak(clock,values,covariances,min_train,centre_variance=None,*,two_stage=False):
    """Maximum score that could cause a first alarm in this stable series."""
    peak = CHANGE_SCORE
    weak_peak = 0.
    weak = WeakEvidence(clock[:min_train],values[:min_train]) if two_stage else None
    previous = None,None
    for n in range(min_train,len(clock)+1):
        noise = prefix_noise(covariances,centre_variance,n)
        begin = max(0,n-DETECTOR_WINDOW)
        current = scan(clock[:n],values[:n],noise,begin)
        peak = max(peak,confirmed_score(previous,current))
        previous = current
        if weak is not None:
            _,score = weak.update(clock[:n],values[:n],noise,0)
            weak_peak = max(weak_peak,score)
    if two_stage:
        return dict(peak=float(peak),weak_peak=float(weak_peak))
    return float(peak)


def multiscale_null_peaks(clock,values,covariances,min_train,centre_variance=None,*,adaptive=False):
    detectors = {'multiscale_peak':WeakEvidence(clock[:min_train],values[:min_train],MULTISCALE_WINDOWS)}
    if adaptive:
        detectors['adaptive_peak'] = WeakEvidence(clock[:min_train],values[:min_train],MULTISCALE_WINDOWS,adaptive=True)
    else:
        detectors['weak_peak'] = WeakEvidence(clock[:min_train],values[:min_train],SINGLE_WINDOW)
    peaks = dict.fromkeys(detectors,0.)
    for n in range(min_train,len(clock)+1):
        noise = prefix_noise(covariances,centre_variance,n)
        scans = {}
        for name,detector in detectors.items():
            _,score = detector.update(clock[:n],values[:n],noise,0,scans)
            peaks[name] = max(peaks[name],score)
    return peaks


def threshold_quantile(peaks,false_alarm_percent,*,minimum=CHANGE_SCORE):
    if not 1<=false_alarm_percent<100 or not all(math.isfinite(x) for x in peaks):
        raise ValueError('Нужны конечные оценки и допустимый процент ложных тревог.')
    rank = ((100-false_alarm_percent)*(len(peaks)+1)+99)//100
    if rank>len(peaks):
        raise ValueError('Недостаточно стабильных серий для выбранного процента ложных тревог.')
    return max(minimum,sorted(peaks)[rank-1]),rank


class ChangeTracker:
    def __init__(self,multiple,threshold=CHANGE_SCORE):
        self.multiple = multiple
        self.start = 0
        self.pending = None,None
        self.threshold = threshold

    def update(self,clock,values,covariances,scans=None):
        n = len(clock)
        if self.start and not self.multiple:
            return None
        begin = max(self.start,n-DETECTOR_WINDOW) if self.multiple else 0
        if scans is None:
            scans = {}
        if begin not in scans:
            scans[begin] = scan(clock,values,covariances,begin)
        cut,score = current = scans[begin]
        # A candidate moving with the right edge has not localized the change.
        strength = confirmed_score(self.pending,current) if self.multiple else score
        self.pending = current
        if strength is None or strength<=self.threshold:
            return None
        self.start,self.pending = cut,(None,None)
        return dict(change_after_n=cut,alarm_at_n=n,change_time_s=float(clock[cut]),
                    alarm_time_s=float(clock[-1]),score=score)


class TwoStageTracker:
    def __init__(self,clock,values,threshold,windows=SINGLE_WINDOW,*,adaptive=False):
        self.start = 0
        self.evidence = WeakEvidence(clock,values,windows,adaptive=adaptive)
        self.threshold = threshold

    def update(self,clock,values,covariances,scans=None):
        n = len(clock)
        cut,score = self.evidence.update(clock,values,covariances,self.start,scans)
        if cut is None or score<=self.threshold:
            return None
        self.start = cut
        kind = self.evidence.kind
        self.evidence.reset()
        return dict(change_after_n=cut,alarm_at_n=n,change_time_s=float(clock[cut]),
                    alarm_time_s=float(clock[-1]),score=score,change_kind=kind)


class OnlineScale:
    """Keep feedback for forecasts issued before their targets were measured."""
    def __init__(self,initial):
        self.log_scale = math.log(min(12.,max(.2,initial)))
        self.pending = {}
        self.resolved = 0

    def observe(self,index,value):
        interval = self.pending.pop(index,None)
        if interval is not None:
            low,high = interval
            miss = not low<=value<=high
            self.log_scale = min(math.log(12.),max(math.log(.2),self.log_scale+.25*(miss-.05)))
            self.resolved += 1

    def issue(self,index,centre,radius):
        scale = math.exp(self.log_scale)
        bounds = centre-radius*scale,centre+radius*scale
        self.pending[index] = bounds
        return bounds


class SmoothSwitch:
    def __init__(self):
        self.start = 0
        self.alarm = None
        self.anchor = []
        self.duration = TRANSITION_REPEATS

    def weight(self,n):
        if self.alarm is None or self.duration==0:
            return 1.
        age = min(1.,max(0.,(n-self.alarm)/self.duration))
        return age*age*(3.-2.*age)

    def components(self,n):
        weight = self.weight(n)
        parts = [(p*(1.-weight),start,end) for p,start,end in self.anchor if weight<1.]
        if weight>0.:
            parts.append((weight,self.start,n))
        return parts

    def switch(self,n,cut,duration=TRANSITION_REPEATS):
        self.anchor = self.components(n-1) if duration else []
        self.alarm,self.start = n,cut
        self.duration = duration


def blend_forecasts(parts):
    means = [np.asarray(fit['prediction']) for _,fit in parts]
    centre = sum(p*mean for (p,_),mean in zip(parts,means))
    variance = sum(p*(np.asarray(fit['standard_uncertainty'])**2+(mean-centre)**2)
                   for (p,fit),mean in zip(parts,means))
    # The spectrum consumes within-regime repeatability, not the differing trend means.
    covariance = sum(p*np.asarray(fit['repeatability_covariance']) for p,fit in parts)
    return dict(prediction=centre.tolist(),standard_uncertainty=np.sqrt(variance).tolist(),
                tau_s=sum(p*fit['tau_s'] for p,fit in parts),repeatability_covariance=covariance.tolist())


def fit_segment(clock,values,covariances,transform,targets,start,end,centre_variance):
    selected = np.r_[np.arange(start,end),targets]
    times = clock[selected]
    t = (times-times[0])/(clock[end-1]-times[0])
    uncertainty = covariances[selected]
    if centre_variance is not None:
        uncertainty *= centre_variance[start:end].mean()
    fit_values = np.vstack((values[start:end],np.zeros((len(targets),2))))
    try:
        fitted = model(t,times,fit_values,uncertainty,transform,end-start,*MODEL)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f'Неустойчивая подгонка после {end} повторов.') from exc
    return {key:fitted[key] for key in ('prediction','standard_uncertainty','tau_s','repeatability_covariance')}


def replay(clock,values,covariances,transform,horizons,min_train,centre_variance=None,*,
           alarm_threshold=None,weak_threshold=None,multiscale_threshold=None,adaptive_threshold=None,
           alarms_only=False,transition_plan=None):
    """Advance both trackers one observed repeat at a time."""
    if min_train<20 or min_train+(0 if alarms_only else max(horizons))>len(clock):
        raise ValueError('Онлайн-проверке нужны минимум 20 начальных повторов и доступные цели.')
    trackers = {} if multiscale_threshold is not None else {
        name:ChangeTracker(name=='multiple') for name in ('single','multiple')
    }
    if alarm_threshold is not None and multiscale_threshold is None:
        trackers['multiple_tuned'] = ChangeTracker(True,alarm_threshold)
    if weak_threshold is not None:
        trackers['two_stage'] = TwoStageTracker(clock[:min_train],values[:min_train],weak_threshold)
    switch_search = isinstance(transition_plan,dict) and transition_plan.get('switch_grid',False)
    strength_search = isinstance(transition_plan,dict) and transition_plan.get('noise_strength_grid',False)
    first_alarm_only = switch_search or strength_search
    if multiscale_threshold is not None and transition_plan!='candidates' and not first_alarm_only:
        trackers['multiscale'] = TwoStageTracker(clock[:min_train],values[:min_train],multiscale_threshold,MULTISCALE_WINDOWS)
    smooth,candidates,tuned = None,{},{}
    switch_noise = None
    strength_policy = transition_plan.get('noise_strength_policy',{}) if isinstance(transition_plan,dict) else {}
    noise_edges = strength_policy.get('noise_edges')
    alarm_noise_ratio = None
    alarm_switch_thresholds = {}
    alarm_n,ratio,alarm_kind,alarm_index = None,None,None,0
    if adaptive_threshold is not None:
        trackers['adaptive_windows'] = TwoStageTracker(clock[:min_train],values[:min_train],adaptive_threshold,
                                                      MULTISCALE_WINDOWS,adaptive=True)
        if not alarms_only:
            smooth = SmoothSwitch()
            if transition_plan=='candidates':
                candidates = {d:SmoothSwitch() for d in DURATIONS if d not in (0,TRANSITION_REPEATS)}
            elif switch_search:
                tuned = {switch_candidate(i):{h:SmoothSwitch() for h in horizons}
                         for i in range(len(SWITCH_THRESHOLDS))}
            elif strength_search:
                tuned = {strength_candidate(i):{h:SmoothSwitch() for h in horizons}
                         for i in range(len(NOISE_STRENGTHS))}
                switch_noise = SwitchNoise(clock,values,min_train,transition_plan['noise_switch'])
            elif transition_plan is not None:
                tuned['adaptive_tuned'] = {h:SmoothSwitch() for h in horizons}
                if 'alarm_kinds' in transition_plan:
                    tuned['typed_tuned'] = {h:SmoothSwitch() for h in horizons}
                if 'hybrid_switch' in transition_plan:
                    tuned['hybrid_tuned'] = {h:SmoothSwitch() for h in horizons}
                if 'switch_policy' in transition_plan:
                    tuned['hybrid_auto'] = {h:SmoothSwitch() for h in horizons}
                    if 'noise_switch' in transition_plan:
                        tuned['hybrid_noise'] = {h:SmoothSwitch() for h in horizons}
                        switch_noise = SwitchNoise(clock,values,min_train,transition_plan['noise_switch'])
                        if transition_plan.get('step_noise_switch'):
                            tuned['hybrid_step_noise'] = {h:SmoothSwitch() for h in horizons}
                        if 'noise_strength_policy' in transition_plan:
                            tuned['hybrid_step_tuned'] = {h:SmoothSwitch() for h in horizons}
    for n in range(min_train,len(clock)+1):
        if first_alarm_only and alarm_n is not None and n-alarm_n>=POST_ALARM_REPEATS:
            break
        steps = [] if alarms_only else [h for h in horizons if n+h<=len(clock)]
        targets = np.asarray([n-1+h for h in steps],dtype=int)
        # Detection uses only the newly available prefix.
        noise = prefix_noise(covariances,centre_variance,n)
        predictions,events,starts,cache,scans,weak_scans,mixes = {},{},{},{},{},{},{}
        def segment(start,end):
            key = start,end
            if key not in cache:
                cache[key] = fit_segment(clock,values,covariances,transform,targets,start,end,centre_variance)
            return cache[key]

        def mixed(switch):
            key = tuple(switch.components(n))
            if key not in mixes:
                pieces = [(p,segment(start,end)) for p,start,end in key]
                mixes[key] = pieces[0][1] if len(pieces)==1 else blend_forecasts(pieces)
            return mixes[key]

        for name,tracker in trackers.items():
            scores = weak_scans if isinstance(tracker,TwoStageTracker) else scans
            event = tracker.update(clock[:n],values[:n],noise,scores)
            if event is not None:
                events[name] = event
            start = tracker.start
            starts[name] = start
            if steps:
                predictions[name] = segment(start,n)
        fold = dict(n=n,steps=steps,predictions=predictions,events=events,starts=starts)
        if switch_noise is not None:
            noise_ratio,multiplier = switch_noise.at(n)
            fold.update(local_noise_ratio=noise_ratio,noise_multiplier=multiplier)
        if smooth is not None:
            if 'adaptive_windows' in events:
                if first_alarm_only and alarm_index:
                    break
                alarm_index += 1
                cut = starts['adaptive_windows']
                alarm_n = n
                event = events['adaptive_windows']
                ratio = event['score']/max(adaptive_threshold,1.e-12)
                alarm_kind = event['change_kind']
                if switch_noise is not None:
                    alarm_noise_ratio = noise_ratio
                if strength_search:
                    if alarm_kind!='step':
                        break
                    alarm_switch_thresholds = {
                        strength_candidate(i):{h:step_noise_threshold(transition_plan,h,alarm_kind,multiplier,value)
                                               for h in horizons}
                        for i,value in enumerate(NOISE_STRENGTHS)}
                elif switch_noise is not None:
                    alarm_switch_thresholds = {
                        name:{h:tuned_switch_threshold(transition_plan,h,alarm_kind,factor) for h in horizons}
                        for name,factor in (('hybrid_auto',1.),('hybrid_noise',multiplier))}
                    if 'hybrid_step_noise' in tuned:
                        alarm_switch_thresholds['hybrid_step_noise'] = (
                            dict.fromkeys(horizons,1.) if alarm_kind=='slope' else alarm_switch_thresholds['hybrid_noise'])
                    if 'hybrid_step_tuned' in tuned:
                        alarm_switch_thresholds['hybrid_step_tuned'] = {
                            h:step_noise_threshold(transition_plan,h,alarm_kind,multiplier,
                                                   noise_strength_at(strength_policy,h,alarm_noise_ratio))
                            for h in horizons}
                smooth.switch(n,cut)
                for d,switch in candidates.items():
                    switch.switch(n,cut,d)
                for index,(name,switches) in enumerate(tuned.items()):
                    kind = None if name=='adaptive_tuned' else alarm_kind
                    for h,switch in switches.items():
                        if switch_search:
                            duration = threshold_duration(transition_plan,h,ratio,kind,SWITCH_THRESHOLDS[index])
                        elif name in alarm_switch_thresholds:
                            duration = threshold_duration(transition_plan,h,ratio,kind,alarm_switch_thresholds[name][h])
                        else:
                            choose = {'hybrid_tuned':hybrid_duration,'hybrid_auto':tuned_hybrid_duration}.get(
                                name,selected_duration)
                            duration = choose(transition_plan,h,ratio,kind)
                        switch.switch(n,cut,duration)
            if steps:
                if switch_noise is not None:
                    fold['alarm_switch_thresholds'] = alarm_switch_thresholds
                if strength_search or noise_edges is not None:
                    fold['alarm_noise_ratio'] = alarm_noise_ratio
                if noise_edges is not None:
                    fold['alarm_noise_band'] = (noise_band(alarm_noise_ratio,noise_edges)
                                                if alarm_noise_ratio is not None else None)
                predictions['adaptive_smooth'] = mixed(smooth)
                starts['adaptive_smooth'] = smooth.start
                fold.update(transition_weight=smooth.weight(n),
                            window_weights=trackers['adaptive_windows'].evidence.weighting.weights.tolist())
                for d,switch in candidates.items():
                    name = duration_model(d)
                    predictions[name] = mixed(switch)
                    starts[name] = switch.start
                if transition_plan is not None:
                    fold.update(alarm_age=n-alarm_n if alarm_n is not None else None,alarm_ratio=ratio,alarm_kind=alarm_kind)
                    if first_alarm_only or 'hybrid_auto' in tuned:
                        fold['alarm_index'] = alarm_index
                for name,switches in tuned.items():
                    pieces = [mixed(switches[h]) for h in steps]
                    predictions[name] = dict(
                        prediction=[fit['prediction'][i] for i,fit in enumerate(pieces)],
                        standard_uncertainty=[fit['standard_uncertainty'][i] for i,fit in enumerate(pieces)],
                        tau_s=pieces[0]['tau_s'],repeatability_covariance=pieces[0]['repeatability_covariance'])
                    starts[name] = smooth.start
                    fold.setdefault('transition_weights',{})[name] = {h:switches[h].weight(n) for h in steps}
                    fold.setdefault('transition_durations',{})[name] = {
                        h:switches[h].duration if ratio is not None else None for h in steps}
                if 'adaptive_tuned' in tuned:
                    fold.update(tuned_weights=fold['transition_weights']['adaptive_tuned'],
                                tuned_durations=fold['transition_durations']['adaptive_tuned'])
        yield fold


def intervals(repeats,folds,initial):
    extra = {duration_model(d) for d in DURATIONS}-{duration_model(0),duration_model(TRANSITION_REPEATS)}
    states = {(name,step,q):OnlineScale(scale)
              for name in ('multiple','multiple_tuned','two_stage','multiscale','adaptive_windows','adaptive_smooth',
                           'adaptive_tuned','typed_tuned','hybrid_tuned','hybrid_auto','hybrid_noise','hybrid_step_noise',
                           'hybrid_step_tuned',*(strength_candidate(i) for i in range(len(NOISE_STRENGTHS))),
                           *sorted(extra),
                           *(switch_candidate(i) for i in range(len(SWITCH_THRESHOLDS))))
              for (step,q),scale in initial.items()}
    for fold in folds:
        n = fold['n']
        origin = repeats[n-1]
        for (_,_,q),state in states.items():
            state.observe(n,origin[q])
        rows = []
        for name,fit in fold['predictions'].items():
            for i,step in enumerate(fold['steps']):
                target = repeats[n+step-1]
                for k,q in enumerate(QUANTITIES):
                    centre = fit['prediction'][i][k]
                    radius = 1.959963984540054*fit['standard_uncertainty'][i][k]
                    width = radius*initial[step,q]
                    frozen = centre-width,centre+width
                    versions = {f'{name}_frozen':frozen}
                    live = states.get((name,step,q))
                    online = f'{name}_online'
                    if live is not None:
                        versions[online] = live.issue(n+step,centre,radius)
                    for version,(low,high) in versions.items():
                        row = dict(model=version,quantity=q,horizon_repeats=step,origin_n=n,target_n=n+step,
                                         active_after_n=fold['starts'][name],origin_repeat=origin['repeat'],
                                         repeat=target['repeat'],horizon_s=target['time_s']-origin['time_s'],
                                         observed=target[q],prediction=centre,lower_95=low,upper_95=high,
                                         inside_95=low<=target[q]<=high,feedback_n=live.resolved if version==online else 0)
                        if 'window_weights' in fold:
                            row['transition_weight'] = (fold['transition_weight'] if name=='adaptive_smooth' else
                                                        fold.get('transition_weights',{}).get(name,{}).get(step,1.))
                            weights = (fold['window_weights'] if name.startswith(('adaptive','hybrid_')) or
                                       name=='typed_tuned'
                                       else [None]*len(MULTISCALE_WINDOWS))
                            row.update({f'window_weight_{window}':w for window,w in zip(MULTISCALE_WINDOWS,weights)})
                        if 'alarm_age' in fold:
                            row.update(alarm_age=fold['alarm_age'],alarm_ratio=fold['alarm_ratio'],alarm_kind=fold['alarm_kind'],
                                       chosen_duration=fold.get('transition_durations',{}).get(name,{}).get(step))
                        if 'alarm_index' in fold:
                            row['alarm_index'] = fold['alarm_index']
                        if 'alarm_noise_ratio' in fold:
                            row['alarm_noise_ratio'] = fold['alarm_noise_ratio']
                        if 'alarm_noise_band' in fold:
                            row['alarm_noise_band'] = fold['alarm_noise_band']
                        if 'local_noise_ratio' in fold:
                            row.update(local_noise_ratio=fold['local_noise_ratio'],noise_multiplier=fold['noise_multiplier'],
                                       switch_ratio_threshold=fold['alarm_switch_thresholds'].get(name,{}).get(step))
                        rows.append(row)
        yield rows,fold['events']


def match_events(events,changes,clock):
    """Score one alarm per true change, within the declared localization and delay limits."""
    matched = set()
    scored = []
    for event in events:
        for i,cut in enumerate(changes):
            after = changes[i+1] if i+1<len(changes) else len(clock)
            alarm = event['alarm_at_n']
            if (i not in matched and cut<alarm<=min(cut+21,after)
                    and abs(cut-event['change_after_n'])<=5):
                matched.add(i)
                scored.append(dict(event,truth_after_n=cut,delay_repeats=alarm-cut-1,
                                   delay_s=event['alarm_time_s']-clock[cut]))
                break
        else:
            scored.append(dict(event,truth_after_n=None,delay_repeats=None,delay_s=None))
    return scored
