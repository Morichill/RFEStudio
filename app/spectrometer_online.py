"""Causal replay of repeated drift changes and delayed interval feedback."""
import math

import numpy as np

from spectrometer_temporal import detect_change,model
from spectrometer_policy import QUANTITIES

DETECTOR_WINDOW = 48
MODEL = (1,True)


class ChangeTracker:
    def __init__(self,multiple):
        self.multiple = multiple
        self.start = 0
        self.pending = None

    def update(self,clock,values,covariances):
        n = len(clock)
        if self.start and not self.multiple:
            return None
        begin = max(self.start,n-DETECTOR_WINDOW) if self.multiple else 0
        cut,score = detect_change(clock[begin:],values[begin:],covariances[begin:])
        if cut is not None:
            cut += begin
        # A candidate moving with the right edge has not localized the change.
        confirmed = cut is not None and (not self.multiple or cut==self.pending)
        self.pending = cut
        if not confirmed:
            return None
        self.start,self.pending = cut,None
        return dict(change_after_n=cut,alarm_at_n=n,change_time_s=float(clock[cut]),
                    alarm_time_s=float(clock[-1]),score=score)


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


def replay(clock,values,covariances,transform,horizons,min_train,centre_variance=None):
    """Advance both trackers one observed repeat at a time."""
    if min_train<20 or min_train+max(horizons)>len(clock):
        raise ValueError('Онлайн-проверке нужны минимум 20 начальных повторов и доступные цели.')
    trackers = {name:ChangeTracker(name=='multiple') for name in ('single','multiple')}
    for n in range(min_train,len(clock)+1):
        steps = [h for h in horizons if n+h<=len(clock)]
        targets = np.asarray([n-1+h for h in steps],dtype=int)
        # Detection uses only the newly available prefix.
        noise = covariances[:n] if centre_variance is None else covariances[:n]*centre_variance[:n].mean()
        predictions,events,starts,cache = {},{},{},{}
        for name,tracker in trackers.items():
            event = tracker.update(clock[:n],values[:n],noise)
            if event is not None:
                events[name] = event
            start = tracker.start
            starts[name] = start
            if not steps:
                continue
            if start not in cache:
                selected = np.r_[np.arange(start,n),targets]
                times = clock[selected]
                t = (times-times[0])/(clock[n-1]-times[0])
                uncertainty = covariances[selected]
                if centre_variance is not None:
                    uncertainty *= centre_variance[start:n].mean()
                fit_values = np.vstack((values[start:n],np.zeros((len(steps),2))))
                try:
                    fitted = model(t,times,fit_values,uncertainty,transform,n-start,*MODEL)
                except np.linalg.LinAlgError as exc:
                    raise ValueError(f'Неустойчивая подгонка после {n} повторов.') from exc
                cache[start] = {key:fitted[key] for key in ('prediction','standard_uncertainty',
                                                            'tau_s','repeatability_covariance')}
            predictions[name] = cache[start]
        yield dict(n=n,steps=steps,predictions=predictions,events=events,starts=starts)


def intervals(repeats,folds,initial):
    states = {(step,q):OnlineScale(scale) for (step,q),scale in initial.items()}
    for fold in folds:
        n = fold['n']
        origin = repeats[n-1]
        for (_,q),state in states.items():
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
                    live = states[step,q]
                    if name=='multiple':
                        versions['multiple_online'] = live.issue(n+step,centre,radius)
                    for version,(low,high) in versions.items():
                        rows.append(dict(model=version,quantity=q,horizon_repeats=step,origin_n=n,target_n=n+step,
                                         active_after_n=fold['starts'][name],origin_repeat=origin['repeat'],
                                         repeat=target['repeat'],horizon_s=target['time_s']-origin['time_s'],
                                         observed=target[q],prediction=centre,lower_95=low,upper_95=high,
                                         inside_95=low<=target[q]<=high,feedback_n=live.resolved if version=='multiple_online' else 0))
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
