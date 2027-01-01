"""Compare s/p convergence from one RCWA solve per harmonic basis."""
import argparse
import json
from pathlib import Path
import runpy
import sys
import time

import numpy as np


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
from capacity import Scheduler,estimate
from studies import write
import rcwa

COMMON=runpy.run_path(str(ROOT/'tools/check-yee-xy.py'))
ADMIT=runpy.run_path(str(ROOT/'tools/check-film-meep.py'))['admit']


def polarized(sample,source):
    matrices=np.asarray(sample['jones'],float)
    values=(matrices[:,2::2]+1j*matrices[:,3::2]).reshape(-1,2,2,2)
    chosen=values[:,:,:,source].reshape(-1,4)
    power=(abs(chosen)**2).reshape(-1,2,2).sum(axis=2)
    orders=[]
    for previous,modes,powers in zip(sample['orders'],chosen,power,strict=True):
        order=[*previous[:4],*map(float,powers)]
        order.extend(float(component) for mode in modes for component in (mode.real,mode.imag))
        orders.append(order)
    r,t=map(float,power.sum(axis=0))
    return dict(row=dict(sample['row'],R=r,T=t,A=1-r-t),orders=orders,
                planes_nm=sample['planes_nm'])


def solve(fixture,order,scheduler,wait,projector,*,pol='s',jones=True,gpu=None):
    config=dict(fixture,pol=pol,lab=dict(kind='rcwa',harmonics_x=order,harmonics_y=order,
                                      rcwa_factorization='analytic',rcwa_geometry='analytic',
                                      rcwa_projector_refinement=projector,rcwa_gpu=gpu,rcwa_jones=jones))
    spec=dict(wavelengths=[config['lo']])
    budget=estimate('volume',dict(project=spec,options=config))
    _,ticket=ADMIT(lambda:scheduler.check(budget,True),wait)
    try:
        start=time.perf_counter()
        result=rcwa.solve(spec,config,lambda *_:None)['analysis']
        seconds=time.perf_counter()-start
    finally:
        scheduler.release(ticket)
    point,=result['spectra']
    return point,seconds,result['coefficient_device']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orders',type=int,nargs='+',default=[7,10,12])
    parser.add_argument('--projector',type=int,choices=(1,2,4,8),default=4)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--wait',type=int,default=0,help='Seconds to wait for each reserved calculation')
    parser.add_argument('--gpu',type=int,help='OpenCL FP64 device for material and projector coefficients')
    parser.add_argument('--independent',type=int,help='Also time two separate incident-polarization runs at this order')
    args=parser.parse_args()
    if any(not 2<=i<=21 for i in args.orders) or args.independent is not None and args.independent not in args.orders:
        parser.error('Choose half-orders 2 to 21, including the independent control if requested.')
    args.out.mkdir(exist_ok=True,parents=True)
    target=args.out/'jones-bases.json'
    if target.exists():
        parser.error('Choose an output directory without a previous jones-bases.json.')
    archived=json.loads((ROOT/'docs/validation/meep-tail88-01875.json').read_text('utf-8'))
    fixture=dict(archived['fixture'],axes=[],dx=1500,r=36000,t=36000)
    references=archived['rcwa']
    scheduler=Scheduler(args.out)
    report=dict(fixture=fixture,projector=args.projector,projector_step_nm=fixture['dx']/args.projector,
                references=references,runs=[],complete=False)
    for order in sorted(set(args.orders)):
        sample,seconds,device=solve(fixture,order,scheduler,args.wait,args.projector,gpu=args.gpu)
        by_pol={pol:polarized(sample,index) for index,pol in enumerate('sp')}
        for pol,point in by_pol.items():
            if point['planes_nm']!=references[pol]['planes_nm']:
                raise ValueError('The reference planes differ from the archived solutions.')
        scores={pol:COMMON['scores'](point,references[pol],pol) for pol,point in by_pol.items()}
        order_error={}
        for pol,point in by_pol.items():
            row=next(o for o in point['orders'] if o[:2]==[-1,0])
            expected=next(o for o in references[pol]['orders'] if o[:2]==[-1,0])
            order_error[pol]=max(abs(complex(*row[i:i+2])-complex(*expected[i:i+2]))
                                 for i in (6,8,10,12))
        run=dict(harmonics=(2*order+1)**2,points=by_pol,seconds=seconds,device=device,
                 scores=scores,minus_one_zero_error=order_error)
        if args.independent==order:
            independent={}
            for pol in 'sp':
                ref,t,_=solve(fixture,order,scheduler,args.wait,args.projector,pol=pol,jones=False,gpu=args.gpu)
                np.testing.assert_allclose(ref['orders'],by_pol[pol]['orders'],atol=5.e-13,rtol=0.)
                independent[pol]=t
            run['separate_times']=independent
            run['time_ratio']=sum(independent.values())/seconds
        report['runs'].append(run)
        write(target,report)
        for pol,score in scores.items():
            print(f"{run['harmonics']} harmonics {pol}: ΔA {100*score['delta_A']:+.7f} pp, "
                  f"max |ΔS| {score['complex_error']:.6g}, (-1,0) {order_error[pol]:.6g}",flush=True)
        print(f"Both polarizations in {seconds:.3f} s, {device}",run.get('separate_times',''),flush=True)
    report['complete']=True
    write(target,report)


if __name__=='__main__':
    main()
