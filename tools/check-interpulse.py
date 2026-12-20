"""Time-step study for a fixed delay. Prints SI-derived observables as CSV."""
from pathlib import Path
import argparse
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import capacity
import processing
from tests.test_pulsefilm import train,ignore


def check(fixed=False):
    spec,opt = train()
    if fixed:
        opt['coupled']['volume']['spatial']['angular']['parents'] = 0
    options = opt['coupled']['series']
    options.update(continue_plume=True,feedback=True,gap_ns=.05)
    scheduler = capacity.Scheduler(tempfile.gettempdir())
    need = capacity.estimate('processing',dict(project=spec,options=opt))
    _,token = scheduler.check(need,hold=True)
    try:
        print('step_ns,gas_pg,dust_pg,peak_Te_K,second_gas_abs_uJ,second_target_abs_uJ')
        for dt in (.01,.005,.0025,.00125,.000625):
            options['gap_step_ns'] = dt
            result = processing.solve(spec,opt,ignore)
            a,b = result['series']['records']
            print(dt,b['in_gas_pg'],b['in_dust_pg'],a['gap'][-1][-1],
                  b['gas_abs_uJ'],result['absorbed_uJ'],sep=',',flush=True)
    finally:
        scheduler.release(token)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixed',action='store_true',help='Disable octree refinement')
    check(parser.parse_args().fixed)
