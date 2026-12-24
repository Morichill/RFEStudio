"""Validate calibration drift forecasts independently on dated standard CSV files."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from capacity import Scheduler,estimate
from spectrometer_online import TRANSITION_REPEATS,intervals,match_events,threshold_quantile
from spectrometer_weak_change import MULTISCALE_WINDOWS
from spectrometer_transition import (ALARM_KINDS,CONFIDENCE_EDGES,DURATIONS,NOISE_BANDS,NOISE_STRENGTHS,NOISE_SWITCH,
                                     POST_ALARM_REPEATS,SWITCH_THRESHOLDS,confidence_band,fit_banded_noise_strength,
                                     fit_switch_policy,fit_transition_policy)
import spectrometer_policy as policy
from spectral_standard import analyze

LIMIT = 2*1024*1024
HEADER = ['repeat','reference_cm','observed_cm','time_s']


def load(path):
    with path.open('rb') as stream:
        raw = stream.read(LIMIT+1)
    if len(raw)>LIMIT:
        raise ValueError(f'{path.name} превышает 2 МиБ.')
    lines = [line.strip() for line in raw.decode('utf-8-sig').splitlines()
             if line.strip() and not line.lstrip().startswith('#')]
    if not lines:
        raise ValueError(f'{path.name} пуст.')
    # This schema is deliberately the same as the interactive standard tool.
    delimiter = ';' if ';' in lines[0] else '\t' if '\t' in lines[0] else ','
    parsed = list(csv.reader(lines,delimiter=delimiter))
    header = [field.strip() for field in parsed[0]]
    if header not in (HEADER,HEADER+['u_center_cm']):
        raise ValueError(f'{path.name} должен иметь заголовок с time_s и необязательным u_center_cm.')
    if len(parsed)>4097 or any(len(row)!=len(header) for row in parsed[1:]):
        raise ValueError(f'{path.name} имеет неверное число строк или столбцов.')
    return [[float(cell) for cell in row] for row in parsed[1:]],raw


def interval_score(observed,low,high):
    return high-low+40*(np.maximum(0.,low-observed)+np.maximum(0.,observed-high))


def run_series(path,scheduler,pivot=None,windows=None,single_origin=False):
    rows,raw = load(path)
    options = dict(lines=rows,pivot=pivot)
    _,ticket = scheduler.check(estimate('spectral-standard',options,len(raw)),True)
    try:
        result = analyze(options,windows=windows)['calibration']['decomposition']
        comparison = compare(result,windows,single_origin)
    finally:
        scheduler.release(ticket)
    return dict(source_sha256=hashlib.sha256(raw).hexdigest(),pivot_cm=result['pivot_cm'],
                span_s=result['duration_s'],**comparison)


def compare(result,windows,single_origin=False):
    repeats = result['repeats']
    first_time = repeats[0]['time_s']
    if windows is None:
        report = result['temporal']
        if not report or 'error' in report:
            raise ValueError(report['error'] if report else 'Для прогноза нужны минимум 12 повторов.')
        folds = [report]
        steps = range(1,report['test_count']+1)
    else:
        folds = [next(result['windows'])] if single_origin else result['windows']
        steps = windows[0]
    groups = defaultdict(list)
    for fold in folds:
        cutoff = fold['train_count']
        origin = repeats[cutoff-1]
        for name,model in fold['models'].items():
            for k,quantity in enumerate(('zero_cm','slope_ppm')):
                for i,step in enumerate(steps):
                    target = repeats[cutoff-1+step]
                    observed = target[quantity]
                    predicted = model['prediction'][i][k]
                    radius = 1.959963984540054*model['standard_uncertainty'][i][k]
                    lower,upper = predicted-radius,predicted+radius
                    row = dict(model=name,quantity=quantity,repeat=target['repeat'],
                               time_s=target['time_s']-first_time,horizon_s=target['time_s']-origin['time_s'],
                               observed=observed,prediction=predicted,lower_95=lower,upper_95=upper,
                               inside_95=lower<=observed<=upper)
                    if windows is not None:
                        row.update(horizon_repeats=step,origin_repeat=origin['repeat'],
                                   origin_time_s=origin['time_s']-first_time,train_n=cutoff,
                                   tau_s=model['tau_s'],tau_at_search_edge=model['tau_at_search_edge'])
                    if 'regime' in fold:
                        row.update(regime=fold['regime'],change_after_n=fold['change_start'],
                                   change_score=fold['change_score'])
                    groups[name,quantity,step if windows is not None else None].append(row)
    metrics = [summarize(group,step) for (_,_,step),group in groups.items()]
    forecasts = [row for group in groups.values() for row in group]
    if windows is None:
        for metric in metrics:
            model = report['models'][metric['model']]
            metric.update(tau_s=model['tau_s'],tau_at_search_edge=model['tau_at_search_edge'])
        summary = dict(train_n=cutoff,test_n=len(steps),train_span_s=origin['time_s']-first_time,
                       first_horizon_s=forecasts[0]['horizon_s'],last_horizon_s=forecasts[len(steps)-1]['horizon_s'])
    else:
        summary = dict(min_train_n=windows[1],max_train_n=cutoff,origins=cutoff-windows[1]+1)
        if 'regime' in fold:
            summary.update(regime=fold['regime'],change_after_n=fold['change_start'],change_score=fold['change_score'])
    return dict(summary,metrics=metrics,forecasts=forecasts)


def summarize(rows,step):
    observed,predicted,low,high = np.array([
        [r[key] for r in rows] for key in ('observed','prediction','lower_95','upper_95')
    ])
    error = observed-predicted
    hits = sum(r['inside_95'] for r in rows)
    n = len(rows)
    result = dict(model=rows[0]['model'],quantity=rows[0]['quantity'],test_n=n,
                  rmse=float(np.sqrt(np.mean(error**2))),mae=float(np.mean(abs(error))),
                  inside_95=hits,coverage_95=hits/n,mean_width_95=float(np.mean(high-low)),
                  interval_score_95=float(np.mean(interval_score(observed,low,high))))
    if step is not None:
        seconds = [r['horizon_s'] for r in rows]
        result.update(horizon_repeats=step,min_horizon_s=min(seconds),max_horizon_s=max(seconds),
                      mean_horizon_s=float(np.mean(seconds)))
    return result


def write_csv(path,rows,fields=None):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source_paths(paths):
    sources = []
    for path in paths:
        files = sorted(path.glob('*.csv')) if path.is_dir() else [path]
        if not files:
            raise ValueError(f'В папке {path} нет CSV.')
        sources.extend(file.resolve() for file in files)
    return sources


def collect(cohorts,scheduler,pivot,windows):
    results,metrics,records = [],[],defaultdict(list)
    seen = set()
    single_origin = len(cohorts)>1
    for role,paths in cohorts.items():
        for source in paths:
            try:
                row = run_series(source,scheduler,pivot,windows,single_origin)
                if single_origin and row['source_sha256'] in seen:
                    raise ValueError('Содержимое серии повторяется среди входных файлов.')
            except (ValueError,OSError) as exc:
                raise ValueError(f'{source.name} — {exc}') from exc
            seen.add(row['source_sha256'])
            key = dict(series=len(results)+1,file=source.name)
            series_metrics = row.pop('metrics')
            if not single_origin:
                metrics.extend(dict(key,**m) for m in series_metrics)
            records[role].extend(dict(key,**p) for p in row.pop('forecasts'))
            if single_origin:
                row['role'] = role
            results.append(dict(key,**row))
    return results,metrics,records


def calibrate_alarm(paths,scheduler,pivot,windows,seen,percent,two_stage=False,multiscale=False,adaptive_windows=False):
    examples = []
    for path in paths:
        rows,raw = load(path)
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen:
            raise ValueError(f'{path.name} — повтор серии для настройки порога.')
        seen.add(digest)
        options = dict(lines=rows,pivot=pivot)
        _,ticket = scheduler.check(estimate('spectral-standard',options,len(raw)),True)
        try:
            mode = ('null_adaptive_windows' if adaptive_windows else 'null_multiscale' if multiscale
                    else 'null_weak' if two_stage else 'null')
            fitted = analyze(options,windows=windows,monitor=mode)['calibration']['decomposition']
        finally:
            scheduler.release(ticket)
        examples.append(dict(file=path.name,source_sha256=digest,**fitted))
    lengths = {row['repeats'] for row in examples}
    if len(lengths)!=1 or next(iter(lengths))<windows[1]+max(windows[0]):
        raise ValueError('Стабильные серии должны иметь одинаковое число повторов и доступные цели.')
    result = dict(target_percent=percent,repeats=lengths.pop(),series=examples)
    if not multiscale:
        threshold,rank = threshold_quantile([row['peak'] for row in examples],percent)
        result.update(threshold=threshold,rank=rank,calibration_with_alarm=sum(row['peak']>threshold for row in examples))
    if two_stage and not adaptive_windows:
        weak_threshold,rank = threshold_quantile([row['weak_peak'] for row in examples],percent,minimum=0.)
        result.update(two_stage_threshold=weak_threshold,rank=rank,
                      two_stage_calibration_with_alarm=sum(row['weak_peak']>weak_threshold for row in examples))
    if multiscale:
        threshold,rank = threshold_quantile([row['multiscale_peak'] for row in examples],percent,minimum=0.)
        result.update(multiscale_threshold=threshold,rank=rank,multiscale_windows=MULTISCALE_WINDOWS,
                      multiscale_calibration_with_alarm=sum(row['multiscale_peak']>threshold for row in examples))
    if adaptive_windows:
        threshold,_ = threshold_quantile([row['adaptive_peak'] for row in examples],percent,minimum=0.)
        result.update(adaptive_threshold=threshold,transition_repeats=TRANSITION_REPEATS,
                      adaptive_calibration_with_alarm=sum(row['adaptive_peak']>threshold for row in examples))
    return result


def merge_online_metrics(parts):
    template = parts[0]
    count = sum(p['test_n'] for p in parts)
    hits = sum(p['inside_95'] for p in parts)
    mean_fields = ('mae','mean_width_95','interval_score_95','mean_horizon_s')
    return dict(template,test_n=count,inside_95=hits,coverage_95=hits/count,
                rmse=float(np.sqrt(sum(p['test_n']*p['rmse']**2 for p in parts)/count)),
                min_horizon_s=min(p['min_horizon_s'] for p in parts),
                max_horizon_s=max(p['max_horizon_s'] for p in parts),
                **{field:sum(p['test_n']*p[field] for p in parts)/count for field in mean_fields})


def transition_samples(paths,scheduler,pivot,windows,tuning,initial,seen,plan='candidates'):
    examples,records = [],[]
    fields = ('model','quantity','horizon_repeats','alarm_age','alarm_ratio','alarm_kind','observed','lower_95','upper_95')
    candidate_prefix = None
    if plan!='candidates':
        candidate_prefix = 'strength_candidate_' if plan.get('noise_strength_grid') else 'switch_candidate_'
        fields += ('alarm_index',)
    if candidate_prefix=='strength_candidate_':
        fields += ('chosen_duration','alarm_noise_ratio')
    for index,path in enumerate(paths,1):
        rows,raw = load(path)
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen:
            raise ValueError(f'{path.name} — повтор серии для настройки перехода.')
        seen.add(digest)
        options = dict(lines=rows,pivot=pivot)
        _,ticket = scheduler.check(estimate('spectral-standard',options,len(raw)),True)
        try:
            fit = analyze(options,windows=windows,monitor=True,multiscale_threshold=tuning['multiscale_threshold'],
                          adaptive_threshold=tuning['adaptive_threshold'],transition_plan=plan
                          )['calibration']['decomposition']
            if len(fit['repeats'])!=tuning['repeats']:
                raise ValueError(f'{path.name} — длина серии отличается от настройки порога.')
            count = 0
            for forecasts,events in intervals(fit['repeats'],fit['windows'],initial):
                count += len(events)
                for row in forecasts:
                    if (row['model'].endswith('_online') and row['alarm_age'] is not None
                            and row['alarm_age']<POST_ALARM_REPEATS
                            and (candidate_prefix is None or row['model'].startswith(candidate_prefix))):
                        records.append(dict(series=index,**{key:row[key] for key in fields}))
            examples.append(dict(file=path.name,source_sha256=digest,alarms=count))
        finally:
            scheduler.release(ticket)
    return records,examples


def online_report(cohorts,scheduler,pivot,windows,truth_path,percent,forecast_stream,two_stage=False,multiscale=False,
                  adaptive_windows=False,typed_transitions=False,hybrid_transitions=False,noise_adaptive_switch=False,
                  step_noise_switch=False,noise_strength_bands=False):
    seen = set()
    initial_rows = []
    calibration_series = []
    for path in cohorts['calibration']:
        calibrated = run_series(path,scheduler,pivot,windows,single_origin=True)
        digest = calibrated['source_sha256']
        if digest in seen:
            raise ValueError(f'{path.name} — повтор калибровочной серии.')
        seen.add(digest)
        calibration_series.append(dict(file=path.name,source_sha256=digest))
        initial_rows.extend(row for row in calibrated['forecasts'] if row['model']=='linear_time')
    initial = {(h,q):policy.conformal_scale(rows) for (h,_,q),rows in policy.groups(initial_rows).items()}
    tuning = None
    names = ('single','multiple')
    if 'threshold' in cohorts:
        tuning = calibrate_alarm(cohorts['threshold'],scheduler,pivot,windows,seen,percent,two_stage,multiscale,
                                 adaptive_windows)
        names += ('multiple_tuned',)
    if two_stage:
        names += ('two_stage',)
    if multiscale:
        names = ('two_stage','multiscale')
    if adaptive_windows:
        names = ('multiscale','adaptive_windows')
    transition_plan = None
    if 'transition_tune' in cohorts:
        records,examples = transition_samples(cohorts['transition_tune'],scheduler,pivot,windows,tuning,initial,seen)
        transition_plan = fit_transition_policy(records,windows[0],by_kind=typed_transitions)
        del records
        if hybrid_transitions:
            transition_plan['hybrid_switch'] = dict(kind='slope',min_ratio=CONFIDENCE_EDGES[-1])
        tuning.update(transition_policy=transition_plan,transition_series=examples)
        if 'switch_tune' in cohorts:
            samples,examples = transition_samples(cohorts['switch_tune'],scheduler,pivot,windows,tuning,initial,
                                                   seen,dict(transition_plan,switch_grid=True))
            transition_plan['switch_policy'] = fit_switch_policy(samples,windows[0])
            if noise_adaptive_switch:
                transition_plan['noise_switch'] = dict(NOISE_SWITCH)
            if step_noise_switch:
                transition_plan['step_noise_switch'] = True
            tuning['switch_series'] = examples
            del samples
        if 'noise_strength_tune' in cohorts:
            samples,examples = transition_samples(cohorts['noise_strength_tune'],scheduler,pivot,windows,tuning,initial,
                                                   seen,dict(transition_plan,noise_strength_grid=True))
            transition_plan['noise_strength_policy'] = (
                fit_banded_noise_strength(samples,windows[0]) if noise_strength_bands else
                fit_switch_policy(samples,windows[0],noise_strength=True))
            tuning['noise_strength_series'] = examples
            del samples
    truth = None
    truth_kinds = {}
    if truth_path is not None:
        with truth_path.open(encoding='utf-8-sig',newline='') as stream:
            truth = {}
            try:
                for row in csv.DictReader(stream):
                    if row['role']=='test':
                        if row['file'] in truth:
                            raise ValueError(f'Дублируется разметка {row["file"]}.')
                        truth[row['file']] = [int(value) for value in row['changes_after_n'].split()]
                        if row.get('change_kinds'):
                            kinds = row['change_kinds'].split()
                            if len(kinds)!=len(truth[row['file']]) or any(kind not in ALARM_KINDS for kind in kinds):
                                raise ValueError(f'Некорректные типы смен: {row["file"]}.')
                            truth_kinds[row['file']] = dict(zip(truth[row['file']],kinds))
            except (KeyError,AttributeError) as exc:
                raise ValueError('В разметке нужны столбцы role, file и changes_after_n.') from exc
    parts,alarms,series = defaultdict(list),[],[]
    writer = None
    cases = [(role,path) for role in ('test','stable_audit') for path in cohorts.get(role,[])]
    for index,(role,path) in enumerate(cases,1):
        data,raw = load(path)
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen:
            raise ValueError(f'{path.name} — содержимое серии повторяется.')
        seen.add(digest)
        options = dict(lines=data,pivot=pivot)
        _,ticket = scheduler.check(estimate('spectral-standard',options,len(raw)),True)
        key = dict(series=index,file=path.name)
        try:
            threshold = None if tuning is None else tuning.get('threshold')
            weak_threshold = tuning.get('two_stage_threshold') if two_stage else None
            multiscale_threshold = tuning['multiscale_threshold'] if multiscale else None
            adaptive_threshold = tuning['adaptive_threshold'] if adaptive_windows else None
            audit = role=='stable_audit'
            fitted = analyze(options,windows=windows,monitor='audit' if audit else True,alarm_threshold=threshold,
                             weak_threshold=weak_threshold,multiscale_threshold=multiscale_threshold,
                             adaptive_threshold=adaptive_threshold,transition_plan=transition_plan
                             )['calibration']['decomposition']
            repeats = fitted['repeats']
            if tuning is not None and len(repeats)!=tuning['repeats']:
                raise ValueError(f'{path.name} — длина контрольной серии отличается от настройки порога.')
            events = {name:[] for name in names}
            records = []
            stream = (([],fold['events']) for fold in fitted['windows']) if audit else intervals(
                repeats,fitted['windows'],initial)
            for rows,new_alarms in stream:
                records.extend(dict(key,**row) for row in rows)
                for name,event in new_alarms.items():
                    events[name].append(event)
            if records:
                if writer is None:
                    writer = csv.DictWriter(forecast_stream,fieldnames=list(records[0]))
                    writer.writeheader()
                writer.writerows(records)
                for group_key,group in policy.groups(records).items():
                    summary = summarize(group,group_key[0])
                    if adaptive_windows:
                        summary['scope'] = 'all'
                    parts[group_key].append(summary)
                if adaptive_windows:
                    if transition_plan is None:
                        transitioning = {row['origin_n'] for row in records if row['transition_weight']<1.}
                        scope = 'transition'
                    else:
                        transitioning = {row['origin_n'] for row in records if row['alarm_age'] is not None
                                         and row['alarm_age']<POST_ALARM_REPEATS}
                        scope = 'post_alarm'
                    for group_key,group in policy.groups(row for row in records if row['origin_n'] in transitioning).items():
                        parts[(*group_key,scope)].append(dict(summarize(group,group_key[0]),scope=scope))
                    if typed_transitions:
                        for kind in ALARM_KINDS:
                            selected = [row for row in records if row['origin_n'] in transitioning and row['alarm_kind']==kind]
                            groups = [(kind,selected),(f'high_{kind}',[
                                row for row in selected if confidence_band(row['alarm_ratio'])=='high'])]
                            if noise_strength_bands and kind=='step':
                                groups.extend((f'step_noise_{band}',[row for row in selected if row['alarm_noise_band']==band])
                                              for band in NOISE_BANDS)
                            for suffix,sample in groups:
                                scope = f'post_alarm_{suffix}'
                                for group_key,group in policy.groups(sample).items():
                                    parts[(*group_key,scope)].append(dict(summarize(group,group_key[0]),scope=scope))
            changes = [] if audit else None if truth is None else truth.get(path.name)
            clock = [repeat['time_s'] for repeat in repeats]
            if truth is not None and (changes is None or changes!=sorted(set(changes))
                                      or any(not windows[1]<=cut<len(clock) for cut in changes)):
                raise ValueError(f'Некорректная разметка смен или имя серии: {path.name}.')
            for name,events_for_model in events.items():
                scored = match_events(events_for_model,changes,clock) if truth is not None else events_for_model
                for row in scored:
                    if typed_transitions:
                        row['truth_kind'] = truth_kinds.get(path.name,{}).get(row.get('truth_after_n'))
                    alarms.append(dict(key,detector=name,**row))
            series.append(dict(key,source_sha256=digest,monitored_repeats=len(clock)-windows[1]+1,
                               changes_after_n=changes))
            if multiscale:
                series[-1]['role'] = role
        finally:
            scheduler.release(ticket)
    stats = [merge_online_metrics(group) for group in parts.values()]
    detection = {}
    for name in names:
        selected = [a for a in alarms if a['detector']==name]
        detection[name] = dict(alarms=len(selected))
        if multiscale:
            stable_audit = {s['series'] for s in series if s['role']=='stable_audit'}
            audit_alarms = [a for a in selected if a['series'] in stable_audit]
            detection[name].update(audit_false_alarms=len(audit_alarms),
                                   audit_with_alarms=len({a['series'] for a in audit_alarms}),
                                   audit_series=len(stable_audit))
        if truth is not None:
            matches = [a for a in selected if a['truth_after_n'] is not None]
            total = sum(len(s['changes_after_n']) for s in series)
            false = len(selected)-len(matches)
            exposure = sum(s['monitored_repeats'] for s in series)
            stable = {s['series'] for s in series if not s['changes_after_n']}
            first = {s['series']:s['changes_after_n'][0] for s in series if s['changes_after_n']}
            first_matches = [a for a in matches if a['truth_after_n']==first[a['series']]]
            detection[name].update(matched=len(matches),missed=total-len(matches),false_alarms=false,
                                   false_per_1000_repeats=1000*false/exposure,
                                   stable_with_alarms=len({a['series'] for a in selected}&stable),
                                   stable_series=len(stable),first_matched=len(first_matches),first_changes=len(first),
                                   first_median_delay_s=float(np.median([a['delay_s'] for a in first_matches])) if first_matches else None,
                                   median_delay_repeats=float(np.median([a['delay_repeats'] for a in matches])) if matches else None,
                                   median_delay_s=float(np.median([a['delay_s'] for a in matches])) if matches else None)
    if multiscale and truth is not None:
        matched = {name:{(a['series'],a['truth_after_n']):a['delay_s'] for a in alarms
                         if a['detector']==name and a['truth_after_n'] is not None} for name in names}
        prior,new = (matched[name] for name in names)
        shared = prior.keys() & new.keys()
        key = 'paired_adaptive' if adaptive_windows else 'paired_multiscale'
        tuning[key] = dict(shared_matches=len(shared),
            median_extra_delay_s=float(np.median([new[key]-prior[key] for key in shared])) if shared else None)
    if typed_transitions:
        actual = [a for a in alarms if a['detector']=='adaptive_windows' and a.get('truth_kind')]
        tuning['matched_kinds'] = {kind:{estimate:sum(a['truth_kind']==kind and a.get('change_kind')==estimate
                           for a in actual) for estimate in ALARM_KINDS} for kind in ALARM_KINDS}
    elif tuning is not None and truth is not None:
        matched = {name:{(a['series'],a['truth_after_n']):a for a in alarms
                         if a['detector']==name and a['truth_after_n'] is not None}
                   for name in ('multiple','multiple_tuned')}
        fixed,tuned = matched['multiple'],matched['multiple_tuned']
        shared = fixed.keys() & tuned.keys()
        tuning['paired_detection'] = dict(shared_matches=len(shared),
            median_extra_delay_s=float(np.median([tuned[key]['delay_s']-fixed[key]['delay_s'] for key in shared]))
            if shared else None)
        if two_stage:
            weak = {(a['series'],a['truth_after_n']):a for a in alarms
                    if a['detector']=='two_stage' and a['truth_after_n'] is not None}
            shared = tuned.keys() & weak.keys()
            tuning['paired_two_stage'] = dict(shared_matches=len(shared),median_extra_delay_s=float(
                np.median([weak[key]['delay_s']-tuned[key]['delay_s'] for key in shared])) if shared else None)
    scales = {str(h):{q:initial[h,q] for q in policy.QUANTITIES} for h in windows[0]}
    return series,stats,alarms,detection,scales,calibration_series,tuning


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path,nargs='+')
    parser.add_argument('--out',type=Path,required=True,help='directory for the report')
    parser.add_argument('--pivot',type=float,help='common reference wavenumber in cm^-1')
    parser.add_argument('--kind',choices=('laboratory','synthetic','unspecified'),default='unspecified')
    parser.add_argument('--rolling',action='store_true',help='refit at successive forecast origins')
    parser.add_argument('--horizons',type=int,nargs='+',help='lead times in repeats (default: 1 4 8 16)')
    parser.add_argument('--min-train',type=int,help='initial count of training repeats (default: 32)')
    parser.add_argument('--select',type=Path,nargs='+',help='independent model-selection CSV files or directories')
    parser.add_argument('--calibrate',type=Path,nargs='+',help='independent interval-calibration CSV files or directories')
    parser.add_argument('--adaptive',action='store_true',help='detect a change and calibrate by the detected regime')
    parser.add_argument('--online',action='store_true',help='replay multiple changes and delayed interval feedback')
    parser.add_argument('--truth',type=Path,help='synthetic multiple-change manifest for detection scoring')
    parser.add_argument('--alarm-calibrate',type=Path,nargs='+',help='independent stable series for automatic alarm thresholds')
    parser.add_argument('--false-alarm-percent',type=int,default=10,help='target probability per stable series (default 10)')
    parser.add_argument('--two-stage',action='store_true',help='screen and confirm weak changes at the same false alarm target')
    parser.add_argument('--multiscale',action='store_true',help='compare one-window and multiwindow weak detectors')
    parser.add_argument('--adaptive-windows',action='store_true',help='compare adaptive window weights and smooth switching')
    parser.add_argument('--transition-tune',type=Path,nargs='+',help='independent series for selecting transition duration')
    parser.add_argument('--typed-transitions',action='store_true',help='select duration separately for steps and slope breaks')
    parser.add_argument('--hybrid-transitions',action='store_true',
                        help='switch immediately after strong slope breaks and smooth the other transitions')
    parser.add_argument('--switch-tune',type=Path,nargs='+',help='independent series for the immediate-switch thresholds')
    parser.add_argument('--noise-adaptive-switch',action='store_true',help='compare online noise adaptation with tuned thresholds')
    parser.add_argument('--step-noise-switch',action='store_true',
                        help='compare both noise policies, including adaptation only after step alarms')
    parser.add_argument('--noise-strength-tune',type=Path,nargs='+',
                        help='independent noisy series for tuning step-noise strength by horizon')
    parser.add_argument('--noise-strength-bands',action='store_true',
                        help='tune step-noise strength by local noise band as well as horizon')
    parser.add_argument('--stable-audit',type=Path,nargs='+',help='independent stable series for an alarm-only audit')
    args = parser.parse_args()
    if args.noise_strength_bands and not args.noise_strength_tune:
        parser.error('--noise-strength-bands requires --noise-strength-tune.')
    if args.noise_strength_tune:
        args.step_noise_switch = True
    if args.step_noise_switch:
        args.noise_adaptive_switch = True
    if args.noise_adaptive_switch and not args.switch_tune:
        parser.error('--noise-adaptive-switch requires --switch-tune.')
    if args.switch_tune:
        args.hybrid_transitions = True
    if args.hybrid_transitions:
        args.typed_transitions = True
    if args.typed_transitions and not args.transition_tune:
        parser.error('--typed-transitions requires --transition-tune.')
    if args.transition_tune:
        args.adaptive_windows = True
    if args.adaptive_windows:
        args.multiscale = True
    if args.multiscale:
        args.two_stage = True
    if args.stable_audit and not args.multiscale:
        parser.error('--stable-audit requires --multiscale.')
    if not args.rolling and (args.horizons is not None or args.min_train is not None):
        parser.error('--horizons and --min-train require --rolling.')
    automatic = not args.online and (args.select is not None or args.calibrate is not None)
    if args.online and (not args.rolling or not args.calibrate or args.pivot is None or args.select or args.adaptive):
        parser.error('--online requires --rolling, --calibrate and --pivot.')
    if args.truth is not None and (not args.online or args.kind!='synthetic'):
        parser.error('--truth requires --online and --kind synthetic.')
    if args.alarm_calibrate and (not args.online or not 1<=args.false_alarm_percent<100):
        parser.error('--alarm-calibrate requires --online and a false alarm target of 1–99 percent.')
    if args.two_stage and not args.alarm_calibrate:
        parser.error('--two-stage requires --alarm-calibrate.')
    if automatic and not (args.rolling and args.select and args.calibrate and args.pivot is not None):
        parser.error('Для автоматического режима нужны --rolling, --select, --calibrate и общий --pivot.')
    if args.adaptive and not automatic:
        parser.error('--adaptive requires the independent selection and calibration cohorts.')
    windows = None
    if args.rolling:
        horizons = args.horizons or [1,4,8,16]
        min_train = (24 if args.online else 32) if args.min_train is None else args.min_train
        if not (20 if args.online else 9)<=min_train<128 or len(horizons)>16 or len(set(horizons))!=len(horizons) or any(
                not 1<=step<=128-min_train for step in horizons):
            parser.error('Укажите минимум 20 начальных повторов в онлайн-режиме или 9 в обычном '
                         'и до 16 разных положительных горизонтов в пределах 128 повторов.')
        windows = sorted(horizons),min_train,args.adaptive
    try:
        cohorts = {'test':source_paths(args.csv)}
        if automatic:
            cohorts = dict(selection=source_paths(args.select),calibration=source_paths(args.calibrate),**cohorts)
        if args.online:
            cohorts['calibration'] = source_paths(args.calibrate)
        if args.alarm_calibrate:
            cohorts['threshold'] = source_paths(args.alarm_calibrate)
        if args.stable_audit:
            cohorts['stable_audit'] = source_paths(args.stable_audit)
        if args.transition_tune:
            cohorts['transition_tune'] = source_paths(args.transition_tune)
        if args.switch_tune:
            cohorts['switch_tune'] = source_paths(args.switch_tune)
        if args.noise_strength_tune:
            cohorts['noise_strength_tune'] = source_paths(args.noise_strength_tune)
    except ValueError as exc:
        parser.error(str(exc))
    sources = [file for files in cohorts.values() for file in files]
    if len(set(sources))!=len(sources):
        parser.error('Одна и та же серия указана несколько раз.')
    if (automatic or args.online) and len(cohorts['calibration'])<19:
        parser.error('Для конечного 95% интервала нужны не менее 19 калибровочных серий.')
    targets = [args.out/name for name in ('report.json','metrics.csv','forecasts.csv')]
    if args.online:
        targets.append(args.out/'alarms.csv')
    protected = set(sources)
    if args.truth:
        protected.add(args.truth.resolve())
    if any(p.resolve() in protected for p in targets):
        parser.error('Папка отчёта должна сохранять исходные CSV.')
    args.out.mkdir(parents=True,exist_ok=True)
    scheduler = Scheduler(args.out)
    # Bound accumulated report records as well as each fit's workspace.
    fields = len(windows[0]) if windows is not None else 1
    records_per_horizon = 24 if args.adaptive else 12
    records_per_origin = (40 if args.noise_strength_tune else 36 if args.step_noise_switch else 32 if args.noise_adaptive_switch else
                          28 if args.switch_tune else 24 if args.hybrid_transitions else
                          20 if args.typed_transitions else 16 if args.transition_tune else
                          12 if args.adaptive_windows else 8 if args.multiscale else
                          14 if args.two_stage else 10 if args.alarm_calibrate else 6)
    if args.online:
        origins = sum(129-windows[1]-step for step in windows[0])
        rows = len(cohorts['test'])*records_per_origin*origins
        # Forecasts are staged on disk one series at a time; only summaries accumulate.
        ram = records_per_origin*(origins+len(cohorts['test'])*fields)*2048
        if args.transition_tune:
            training_ram = len(cohorts['transition_tune'])*origins*2*len(DURATIONS)*512
            if args.switch_tune:
                switch_ram = len(cohorts['switch_tune'])*POST_ALARM_REPEATS*fields*2*len(SWITCH_THRESHOLDS)*512
                training_ram = max(training_ram,switch_ram)
            if args.noise_strength_tune:
                strength_ram = len(cohorts['noise_strength_tune'])*POST_ALARM_REPEATS*fields*2*len(NOISE_STRENGTHS)*512
                training_ram = max(training_ram,strength_ram)
            # Candidate records are discarded before accumulating control summaries.
            ram = max(ram,training_ram)
    else:
        rows = len(sources)*(records_per_horizon if automatic else 128*8)*fields
        ram = rows*4096
    try:
        _,batch_ticket = scheduler.check(dict(kind='spectral-standard',ram=ram,
                                             disk=rows*1024,
                                             vram=0,limits=[]),True)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        if args.online:
            with TemporaryDirectory(dir=args.out) as folder:
                staged = Path(folder)/'forecasts.csv'
                with staged.open('w',encoding='utf-8-sig',newline='') as stream:
                    series,metrics,alarms,detection,initial,calibration_series,tuning = online_report(
                        cohorts,scheduler,args.pivot,windows,args.truth,args.false_alarm_percent,stream,
                        args.two_stage,args.multiscale,args.adaptive_windows,args.typed_transitions,args.hybrid_transitions,
                        args.noise_adaptive_switch,args.step_noise_switch,args.noise_strength_bands)
                staged.replace(targets[2])
            metadata = dict(data_kind=args.kind,validation='online_replay',nominal_coverage=.95,
                            min_train_n=windows[1],horizons_repeats=windows[0],pivot_cm=args.pivot,
                            calibration_n=len(calibration_series),calibration_series=calibration_series,
                            series=series,detection=detection,initial_scale=initial)
            if tuning is not None:
                metadata['alarm_calibration'] = tuning
            targets[0].write_text(json.dumps(metadata,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
            write_csv(targets[1],metrics)
            fields = ('series','file','detector','change_kind','change_after_n','alarm_at_n','change_time_s',
                      'alarm_time_s','score','truth_after_n','delay_repeats','delay_s')
            if args.typed_transitions:
                fields += ('truth_kind',)
            write_csv(targets[3],alarms,fields)
            print(f'{len(cohorts["test"])} online test series · {len(cohorts.get("stable_audit",[]))} stable audit · {args.out}')
            return
        results,metrics,records = collect(cohorts,scheduler,args.pivot,windows)
        forecasts = records['test']
        metadata = dict(data_kind=args.kind,nominal_coverage=.95,series=results)
        if windows is not None:
            metadata.update(validation='rolling_origin',horizons_repeats=windows[0],min_train_n=windows[1])
        if automatic:
            horizons = windows[0]
            fitted = policy.fit(records['selection'],records['calibration'],horizons)
            forecasts = [dict(row,source_model=row['model']) for row in forecasts if row['model'] in policy.MODELS]
            forecasts.extend(policy.apply(fitted,records['test']))
            metrics = [summarize(group,step) for (step,_,_),group in policy.groups(forecasts).items()]
            metadata.update(validation='independent_series',policy=fitted,
                            series_counts={role:len(files) for role,files in cohorts.items()})
            if args.adaptive:
                adaptive = policy.fit_adaptive(records['selection'],records['calibration'],horizons,fitted)
                forecasts.extend(policy.apply(adaptive,records['test'],adaptive=True))
                metrics = [dict(summarize(group,step),regime=regime)
                           for regime in ('all',*policy.REGIMES)
                           for (step,_,_),group in policy.groups(
                               row for row in forecasts if regime=='all' or row['regime']==regime).items()]
                metadata.update(validation='adaptive_regime',adaptive_policy=adaptive)
        targets[0].write_text(json.dumps(metadata,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        write_csv(targets[1],metrics)
        write_csv(targets[2],forecasts)
    except (ValueError,OSError) as exc:
        parser.error(str(exc))
    finally:
        scheduler.release(batch_ticket)
    print(f'{len(results)} series · {args.kind} · {args.out}')


if __name__=='__main__':
    main()
