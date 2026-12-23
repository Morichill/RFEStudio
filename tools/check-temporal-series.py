"""Validate calibration drift forecasts independently on dated standard CSV files."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from capacity import Scheduler,estimate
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


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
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
    args = parser.parse_args()
    if not args.rolling and (args.horizons is not None or args.min_train is not None):
        parser.error('--horizons and --min-train require --rolling.')
    automatic = args.select is not None or args.calibrate is not None
    if automatic and not (args.rolling and args.select and args.calibrate and args.pivot is not None):
        parser.error('Для автоматического режима нужны --rolling, --select, --calibrate и общий --pivot.')
    if args.adaptive and not automatic:
        parser.error('--adaptive requires the independent selection and calibration cohorts.')
    windows = None
    if args.rolling:
        horizons = args.horizons or [1,4,8,16]
        min_train = 32 if args.min_train is None else args.min_train
        if not 9<=min_train<128 or len(horizons)>16 or len(set(horizons))!=len(horizons) or any(
                not 1<=step<=128-min_train for step in horizons):
            parser.error('Укажите 9–127 обучающих повторов и до 16 разных положительных горизонтов в пределах 128 повторов.')
        windows = sorted(horizons),min_train,args.adaptive
    try:
        cohorts = {'test':source_paths(args.csv)}
        if automatic:
            cohorts = dict(selection=source_paths(args.select),calibration=source_paths(args.calibrate),**cohorts)
    except ValueError as exc:
        parser.error(str(exc))
    sources = [file for files in cohorts.values() for file in files]
    if len(set(sources))!=len(sources):
        parser.error('Одна и та же серия указана несколько раз.')
    if automatic and len(cohorts['calibration'])<19:
        parser.error('Для конечного 95% интервала нужны не менее 19 калибровочных серий.')
    targets = [args.out/name for name in ('report.json','metrics.csv','forecasts.csv')]
    if any(p.resolve() in sources for p in targets):
        parser.error('Папка отчёта должна сохранять исходные CSV.')
    args.out.mkdir(parents=True,exist_ok=True)
    scheduler = Scheduler(args.out)
    # Bound accumulated report records as well as each fit's workspace.
    fields = len(windows[0]) if windows is not None else 1
    records_per_horizon = 24 if args.adaptive else 12
    rows = len(sources)*(records_per_horizon if automatic else 128*8)*fields
    try:
        _,batch_ticket = scheduler.check(dict(kind='spectral-standard',ram=rows*4096,disk=rows*1024,
                                             vram=0,limits=[]),True)
    except ValueError as exc:
        parser.error(str(exc))
    try:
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
