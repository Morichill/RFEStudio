"""Verify fixed CAD, finer Yee cells and one vacuum reference per series."""
import argparse
import copy
import math
from pathlib import Path
import runpy
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
import numpy as np
from capacity import Scheduler, estimate
import solver
import studies
import volume

ADMIT=runpy.run_path(str(Path(__file__).with_name('check-film-meep.py')))['admit']


def fixture():
    return dict(px=8000,py=8000,depth=4000,dx=2000,r=4000,t=4000,pad=4000,pml=8000,
                decay=14,lo=12000,hi=12000,pol='s',fixed=False,kx=0,ky=0,theta=17,phi=21,
                axes=[],objects=[dict(enabled=True,shape='box',op='add',name='Film',
                                      x=0,y=0,z=2000,a=8000,b=8000,h=4000,
                                      rx=0,ry=0,rz=0,wall=1,n=1.5,k=.02)])


def solve(config, scheduler, *, reuse_reference=True):
    spec=dict(wavelengths=[config['lo']])
    limits=estimate('volume',dict(project=spec,options=config))
    _, ticket=scheduler.check(limits,True)
    try:
        start=time.perf_counter()
        result=volume.solve(spec,config,lambda *_:None,reuse_origin_reference=reuse_reference)
        elapsed=time.perf_counter()-start
    finally:
        scheduler.release(ticket)
    point,=result['analysis']['spectra']
    return elapsed,point,limits,result['analysis']


def score(point,target):
    return max(abs(complex(*order[i:i+2])-complex(*ref[i:i+2]))
               for order,ref in zip(point['orders'],target['orders'],strict=True)
               for i in (6,8,10,12))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--gpu',type=int,help='Optional OpenCL FP64 device for the loss map')
    parser.add_argument('--wait',type=int,default=0,help='Seconds to wait for each resource reservation')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    scheduler=Scheduler(args.out)
    def run(config,**kwargs):
        return ADMIT(lambda:solve(config,scheduler,**kwargs),args.wait)
    config=fixture()
    opts=dict(kind='floquet',I=1000,yee_smoothing=True,floquet_spectra_only=True)
    runs={}
    study={}
    for refinement in (1,2,4):
        study[refinement]=dict(config,lab=dict(opts,yee_refinement=refinement))
        runs[f'yee_{refinement}']=run(study[refinement])
    equivalent=run(dict(config,dx=500,lab=opts))
    original=runs['yee_4'][1]
    np.testing.assert_allclose(original['orders'],equivalent[1]['orders'],atol=5.e-13,rtol=0.)
    np.testing.assert_allclose([original['row'][k] for k in ('R','T','A')],
                               [equivalent[1]['row'][k] for k in ('R','T','A')],atol=5.e-13,rtol=0.)

    import rcwa
    rcwa_case=dict(config,lab=dict(kind='rcwa',harmonics_x=0,harmonics_y=0,rcwa_geometry='analytic',
                                  rcwa_gpu=args.gpu))
    spec=dict(wavelengths=[config['lo']])
    _, ticket=ADMIT(lambda:scheduler.check(estimate('volume',dict(project=spec,options=rcwa_case)),True),args.wait)
    try:
        exact,=rcwa.solve(spec,rcwa_case,lambda *_:None)['analysis']['spectra']
    finally:
        scheduler.release(ticket)
    series={key:dict(meep=record[1],ram_bytes=record[2]['ram'],shape=record[2]['shape'],
                     seconds=record[0],max_complex=score(record[1],exact),
                     a_error=record[1]['row']['A']-exact['row']['A'])
            for key,record in runs.items()}
    if not series['yee_4']['max_complex'] < series['yee_2']['max_complex'] < series['yee_1']['max_complex']:
        raise ArithmeticError('No decrease in complex residual as the Yee lattice is refined')

    registration=copy.deepcopy(study[2])
    registration['lab']['yee_origin_axis']='z'
    timed={}
    for name,reuse in (('cold',False),('reuse',True),('reuse',True),('cold',False)):
        elapsed,point,_,analysis=run(registration,reuse_reference=reuse)
        timed.setdefault(name,[]).append(elapsed)
        sample=point.get('origin_sensitivity')
        if name=='cold':baseline=sample
        else:
            for changed,expected in zip(sample['variants'],baseline['variants'],strict=True):
                np.testing.assert_allclose(changed['power'],expected['power'],atol=5.e-13,rtol=0.)
                np.testing.assert_allclose(changed['delta'],expected['delta'],atol=5.e-13,rtol=0.)
    clock={k:float(np.median(v)) for k,v in timed.items()}
    report=dict(config=config,rcwa=exact,runs=series,time_samples_s=timed,median_time_s=clock,
                reference_speedup=clock['cold']/clock['reuse'],origin=baseline,
                fixed_cad_max_complex=score(original,equivalent[1]))
    if args.gpu is not None:
        gpu=dict(opts,floquet_spectra_only=False,yee_refinement=2,loss_gpu=args.gpu)
        _,point,_,mapped=run(dict(config,lab=gpu))
        report['gpu']=dict(device=mapped['loss_device'],volume_A=mapped['volumeA'],
                           max_complex=score(point,runs['yee_2'][1]))
        if report['gpu']['max_complex']>5.e-13 or not math.isfinite(mapped['volumeA']):
            raise ArithmeticError('Enabling the OpenCL loss map changed the Floquet coefficients')
    studies.write(args.out/'yee-refinement.json',report)
    for label,record in series.items():
        print(label,'cells',record['shape'],'max |ΔS|',record['max_complex'],'ΔA (pp)',100*record['a_error'])
    print('Same FDTD lattice, independent CAD lattice |ΔS|',report['fixed_cad_max_complex'])
    print('Three registrations',clock,'speedup',report['reference_speedup'])
    if 'gpu' in report:print(report['gpu'])


if __name__=='__main__':
    main()
