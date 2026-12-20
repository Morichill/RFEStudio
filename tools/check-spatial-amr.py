"""Fixed geometry, pulse, pause and time step. Compare octree refinement budgets."""
from pathlib import Path
import argparse,sys,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import capacity,processing
from tests.test_pulsefilm import train,ignore


def check(wall=False,separate=False,fitted=False):
    scheduler = capacity.Scheduler(tempfile.gettempdir())
    print('depth,budget,min_um,max_leaves,gas_pg,dust_pg,peak_Te_K,second_gas_abs_uJ,second_target_abs_uJ,film_pg')
    for depth,budget in ((0,0),(1,6),(2,24),(3,96)):
        spec,opt = train()
        c = opt['coupled']
        c['series'].update(continue_plume=True,feedback=True,gap_ns=.05,gap_step_ns=.00125)
        c['volume']['spatial']['angular'].update(depth=max(1,depth),parents=budget)
        if wall or separate or fitted:
            c['series'].update(separate=True,wall_diffusion=wall or fitted,wall_fitted=fitted)
        need = capacity.estimate('processing',dict(project=spec,options=opt))
        _,token = scheduler.check(need,hold=True)
        try:
            r = processing.solve(spec,opt,ignore)
            a,b = r['series']['records']
            grid = r['plasma']['volume']['grid']
            print(depth,budget,min([2.]+[x[1] for x in grid['history']]),
                  max([125]+[x[-1] for x in grid['history']]),b['in_gas_pg'],b['in_dust_pg'],
                  a['gap'][-1][-1],b['gas_abs_uJ'],r['absorbed_uJ'],r['series']['rows'][-1][3],sep=',',flush=True)
        finally:
            scheduler.release(token)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--wall',action='store_true')
    parser.add_argument('--separate',action='store_true')
    parser.add_argument('--fitted',action='store_true')
    args = parser.parse_args()
    check(args.wall,args.separate,args.fitted)
