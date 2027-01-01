"""Generate independent Meep and RCWA solutions at two vacuum monitor spacings."""
import argparse
from pathlib import Path
import runpy


HERE=Path(__file__).resolve().parent
BENCH=runpy.run_path(str(HERE/'check-yee-refinement.py'))
RCWA=runpy.run_path(str(HERE/'check-yee-xy.py'))['rcwa']
ADMIT=BENCH['ADMIT']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--wait',type=int,default=0,help='Seconds to wait for each resource reservation')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    path=args.out/'phase-planes.json'
    if path.exists():
        parser.error('Choose an output directory without a previous phase-planes.json.')
    scheduler=BENCH['Scheduler'](args.out)
    fixture=BENCH['fixture']()
    fixture.update(px=16000,r=6000,t=6000,pml=12000,decay=18)
    options=dict(kind='floquet',I=1000,floquet_spectra_only=True,yee_smoothing=True,yee_refinement=2)
    result=[]
    for pol in ('s','p'):
        left=dict(fixture,pol=pol)
        right=dict(left,r=10000,t=10000)
        for kind in ('RCWA','Meep'):
            points=[]
            for scene in (left,right):
                if kind=='RCWA':
                    point=ADMIT(lambda:RCWA(scene,scene['lo'],4,scheduler,geometry='analytic'),args.wait)
                    analysis=dict(harmonics=81)
                else:
                    case=dict(scene,lab=options)
                    elapsed,point,_,analysis=ADMIT(lambda:BENCH['solve'](case,scheduler),args.wait)
                    analysis=dict(yee=analysis['yee'])
                    print(kind,pol,scene['r'],'nm',f'{elapsed:.2f} s',flush=True)
                points.append(dict(analysis=dict(analysis,spectra=[point]),config=scene))
            result.append(dict(solver=kind,pol=pol,first=points[0],second=points[1]))
            BENCH['studies'].write(path,dict(samples=result))


if __name__=='__main__':
    main()
