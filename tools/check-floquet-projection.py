"""Replay port projection on the same 448 by 448 planes as the fine Meep case."""
import argparse
import gc
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time
import tracemalloc

import numpy as np


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
from capacity import Scheduler
import floquet

BASELINE='ce6740816dbc01120de161a5f59b3d33bca1ab3d'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    scheduler=Scheduler(args.out)
    _,ticket=scheduler.check(dict(kind='volume',ram=160*2**20,disk=16*2**20,vram=0,limits=[]),True)
    try:
        source=subprocess.check_output(['git','show',f'{BASELINE}:app/floquet.py'],cwd=ROOT,text=True,
                                       encoding='utf-8')
        baseline={}
        exec(compile(source,'baseline/floquet.py','exec'),baseline)
        grid=448
        period=84.
        frequency=1/72
        x=y=(np.arange(grid)+.5)*period/grid-period/2
        theta,phi=map(math.radians,(22,36))
        direction=dict(kx=frequency*math.sin(theta)*math.cos(phi),
                       ky=frequency*math.sin(theta)*math.sin(phi),phi=36.)
        carrier=np.array([.74,.54,-math.sin(theta)],complex)
        carriers=(carrier,carrier*np.exp(.7j))
        phase=np.exp(2j*np.pi*(x[:,None]*direction['kx']+y*direction['ky']))
        grating=np.exp(-2j*np.pi*x[:,None]/period)
        reflected=(carriers[0][:,None,None]+np.array([.02,.08j,.01])[:,None,None]*grating)*phase
        transmitted=(carriers[1][:,None,None]*(.77+.11j)+np.array([.03j,.02,.02])[:,None,None]*grating)*phase
        sample=[reflected,transmitted]
        common=(x,y,period,period,frequency,direction,'p')

        def before():
            return baseline['amplitudes'](*common,[v[:,None,None]*phase for v in carriers],sample)

        def after():
            return floquet.amplitudes(*common,None,sample,reference_carrier=carriers)

        previous,old_norm=before()
        updated,new_norm=after()
        delta=float(np.max(np.abs(np.asarray(previous)-updated)))
        if delta>2e-13 or abs(new_norm-old_norm)>2e-13:
            raise ArithmeticError(f'The port projections disagree: {delta:g}')
        measurements={}
        for name,run in (('fft',before),('selected',after)):
            gc.collect()
            tracemalloc.start()
            try:
                run()
                peak=tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            measurements[name]=dict(peak_allocation_bytes=peak,seconds=[])
        for name,run in (('fft',before),('selected',after),('selected',after),('fft',before))*3:
            started=time.perf_counter()
            run()
            measurements[name]['seconds'].append(time.perf_counter()-started)
        for group in measurements.values():
            group['median_seconds']=statistics.median(group['seconds'])
        result=dict(grid=[grid,grid],orders=len(updated),baseline=BASELINE,
                    max_delta=delta,normalization_delta=abs(new_norm-old_norm),measurements=measurements)
        (args.out/'projection.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',
                                               encoding='utf-8',newline='\n')
        print(json.dumps(result))
    finally:
        scheduler.release(ticket)


if __name__=='__main__':
    main()
