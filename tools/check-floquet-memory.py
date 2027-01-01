"""Compare separate Meep processes with and without volume field capture."""
import argparse
import gc
import json
from pathlib import Path
import runpy
import sys


HERE=Path(__file__).resolve().parent
BENCH=runpy.run_path(str(HERE/'check-yee-refinement.py'))
PEAK=runpy.run_path(str(HERE/'check-rcwa-analytic.py'))['peak_rss_bytes']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('maps','ports'),required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--wait',type=int,default=0,help='Seconds to wait for the calculation reservation')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    path=args.out/f'{args.mode}.json'
    if path.exists():
        parser.error('Choose an output directory without this earlier measurement.')
    config=BENCH['fixture']()
    solid,=config['objects']
    solid.update(a=56_000,b=32_000,h=12_000,z=18_000)
    config.update(px=84_000,py=64_000,depth=32_000,dx=2000,r=8000,t=8000,pad=6000,pml=12_000,
                  lo=72_000,hi=72_000,decay=18,lab=dict(kind='floquet',I=1000,yee_smoothing=True,
                                                      floquet_spectra_only=args.mode=='ports'))
    import meep
    meep.verbosity(0)
    gc.collect()
    start_peak=PEAK()
    scheduler=BENCH['Scheduler'](args.out)
    seconds,point,budget,analysis=BENCH['ADMIT'](lambda:BENCH['solve'](config,scheduler),args.wait)
    solve_peak=PEAK()
    encoded=json.dumps(analysis,ensure_ascii=False,allow_nan=False,default=lambda value:value.tolist())
    encoded_bytes=len(encoded.encode('utf-8'))
    del encoded
    peak=PEAK()
    result=dict(mode=args.mode,meep=meep.__version__,
                precision='FP32' if meep.is_single_precision() else 'FP64',
                config=config,point=point,solver_seconds=seconds,estimate=budget,
                baseline_peak_bytes=start_peak,solution_peak_bytes=solve_peak,
                serialization_peak_bytes=peak,analysis_json_bytes=encoded_bytes)
    BENCH['studies'].write(path,result)
    for metric in ('baseline_peak_bytes','solution_peak_bytes','serialization_peak_bytes','analysis_json_bytes'):
        print(args.mode,metric,result[metric],flush=True)


if __name__=='__main__':
    main()
