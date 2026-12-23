"""Validate calibration drift forecasts independently on dated standard CSV files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from capacity import Scheduler,estimate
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


def run_series(path,scheduler,pivot=None):
    rows,raw = load(path)
    options = dict(lines=rows,pivot=pivot)
    _,ticket = scheduler.check(estimate('spectral-standard',options,len(raw)),True)
    try:
        result = analyze(options)['calibration']['decomposition']
    finally:
        scheduler.release(ticket)
    report = result['temporal']
    if not report or 'error' in report:
        raise ValueError(report['error'] if report else 'Для прогноза нужны минимум 12 повторов.')
    cutoff = report['train_count']
    test = result['repeats'][cutoff:]
    time = np.array([r['time_s'] for r in test])
    actual = np.array([[r['zero_cm'],r['slope_ppm']] for r in test])
    last_train = result['repeats'][cutoff-1]['time_s']
    first_train = result['repeats'][0]['time_s']
    models,forecasts = [],[]
    for name,model in report['models'].items():
        predicted = np.asarray(model['prediction'])
        radius = 1.959963984540054*np.asarray(model['standard_uncertainty'])
        lower,upper = predicted-radius,predicted+radius
        inside = (actual>=lower)&(actual<=upper)
        for k,quantity in enumerate(('zero_cm','slope_ppm')):
            err = actual[:,k]-predicted[:,k]
            n = len(err)
            hit = int(inside[:,k].sum())
            models.append(dict(model=name,quantity=quantity,test_n=n,rmse=float(np.sqrt(np.mean(err**2))),
                               mae=float(np.mean(abs(err))),inside_95=hit,coverage_95=hit/n,
                               mean_width_95=float(np.mean(upper[:,k]-lower[:,k])),
                               interval_score_95=float(np.mean(interval_score(actual[:,k],lower[:,k],upper[:,k]))),
                               tau_s=model['tau_s'],tau_at_search_edge=model['tau_at_search_edge']))
            forecasts.extend(dict(model=name,quantity=quantity,repeat=r['repeat'],
                                  time_s=float(time[i]-first_train),horizon_s=float(time[i]-last_train),
                                  observed=float(actual[i,k]),prediction=float(predicted[i,k]),
                                  lower_95=float(lower[i,k]),upper_95=float(upper[i,k]),inside_95=bool(inside[i,k]))
                             for i,r in enumerate(test))
    return dict(source_sha256=hashlib.sha256(raw).hexdigest(),pivot_cm=result['pivot_cm'],train_n=cutoff,test_n=len(test),
                span_s=result['duration_s'],train_span_s=last_train-first_train,
                first_horizon_s=float(time[0]-last_train),last_horizon_s=float(time[-1]-last_train),
                metrics=models,forecasts=forecasts)


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path,nargs='+')
    parser.add_argument('--out',type=Path,required=True,help='directory for the report')
    parser.add_argument('--pivot',type=float,help='common reference wavenumber in cm^-1')
    parser.add_argument('--kind',choices=('laboratory','synthetic','unspecified'),default='unspecified')
    args = parser.parse_args()
    sources = [path.resolve() for path in args.csv]
    if len(set(sources))!=len(sources):
        parser.error('Одна и та же серия указана несколько раз.')
    targets = [args.out/name for name in ('report.json','metrics.csv','forecasts.csv')]
    if any(p.resolve() in sources for p in targets):
        parser.error('Папка отчёта должна сохранять исходные CSV.')
    scheduler = Scheduler(tempfile.gettempdir())
    results,metrics,forecasts = [],[],[]
    for j,source in enumerate(sources,1):
        try:
            row = run_series(source,scheduler,args.pivot)
        except (ValueError,OSError) as exc:
            parser.error(f'{source.name} — {exc}')
        key = dict(series=j,file=source.name)
        metrics.extend(dict(key,**m) for m in row.pop('metrics'))
        forecasts.extend(dict(key,**p) for p in row.pop('forecasts'))
        results.append(dict(key,**row))
    args.out.mkdir(parents=True,exist_ok=True)
    metadata = dict(data_kind=args.kind, nominal_coverage=.95, series=results)
    targets[0].write_text(json.dumps(metadata,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    write_csv(targets[1],metrics)
    write_csv(targets[2],forecasts)
    print(f'{len(results)} series · {args.kind} · {args.out}')


if __name__=='__main__':
    main()
