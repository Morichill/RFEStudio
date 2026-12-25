"""Compare complex Floquet orders of RCWA and Meep on a periodic absorber."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
from capacity import Scheduler,estimate
import rcwa
import volume

HARMONICS=(1,3,7,15,31)
STEPS=(12000,8000,6000)


def fixture():
    demo=json.loads((ROOT/'examples'/'RFE_Floquet_Absorber.optics.json').read_text('utf-8'))
    config=demo['settings']['volume']['config']
    return dict(wavelengths=[config['lo']]),config


def run(scheduler,project,config):
    _,ticket=scheduler.check(estimate('volume',dict(project=project,options=config)),True)
    try:
        result=volume.solve(project,config,lambda *_:None)
    finally:
        scheduler.release(ticket)
    a=result['analysis']
    return dict(spectra=a['spectra'],volumeA=a.get('volumeA'),warnings=result['warnings'],
                device=a.get('coefficient_device'))


def amplitudes(record):
    return {tuple(order[:2]):np.array(order[6::2])+1j*np.array(order[7::2]) for order in record['orders']}


def compare(model,reference):
    for lhs,rhs in zip(model['spectra'],reference['spectra'],strict=True):
        a,b=lhs['row'],rhs['row']
        assert all(a[key]==b[key] for key in ('theta','phi','wavelength'))
        left,right=amplitudes(lhs),amplitudes(rhs)
        assert left.keys()==right.keys()
        errors=max(np.max(abs(left[key]-right[key])) for key in left)
        yield dict(theta_deg=a['theta'],wavelength_nm=a['wavelength'],R=a['R'],T=a['T'],A=a['A'],
                   reference_A=b['A'],delta_A=a['A']-b['A'],complex_error=float(errors))


def run_rcwa(scheduler,project,config,m,gpu=None):
    return run(scheduler,project,dict(config,lab=dict(kind='rcwa',harmonics_x=m,harmonics_y=0,rcwa_gpu=gpu)))


def report(scheduler,project,config,meep,gpu):
    converged={m:run_rcwa(scheduler,project,config,m) for m in HARMONICS}
    reference=converged[HARMONICS[-1]]
    harmonic_rows=[dict(sweep='harmonics',value=2*m+1,**row)
                   for m,v in converged.items() for row in compare(v,reference)]
    mesh_rows=[dict(sweep='meep_dx_nm',value=step,**row)
               for step,v in meep.items() for row in compare(v,reference)]
    assert max(r['complex_error'] for r in harmonic_rows if r['value']==31)<.001
    finest=[r for r in mesh_rows if r['value']==min(meep)]
    coarse=[r for r in mesh_rows if r['value']==max(meep)]
    assert max(r['complex_error'] for r in finest)<max(r['complex_error'] for r in coarse)
    assert max(abs(r['delta_A']) for r in finest)<.02
    # Confirm that this particular geometry is exactly represented on all three grids.
    for step in meep:
        same_geometry=run_rcwa(scheduler,project,dict(config,dx=step),HARMONICS[-1])
        assert max(r['complex_error'] for r in compare(same_geometry,reference))<1.e-10
    gpu_report=None
    if gpu is not None:
        accelerated=run_rcwa(scheduler,project,config,15,gpu)
        differences=list(compare(accelerated,converged[15]))
        assert max(r['complex_error'] for r in differences)<1.e-10
        gpu_report=dict(device=accelerated['device'],rows=differences)
    return harmonic_rows+mesh_rows,dict(rcwa=converged,meep=meep,gpu=gpu_report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    scheduler=Scheduler(args.out)
    project,config=fixture()
    meep={}
    for step in STEPS:
        meep[step]=run(scheduler,project,dict(config,dx=step,lab=dict(kind='floquet',I=1000)))
        print(f'Meep · dx={step} nm',flush=True)
    rows,data=report(scheduler,project,config,meep,args.gpu)
    with (args.out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out/'report.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    for row in rows:
        print(f'{row["sweep"]}={row["value"]} theta={row["theta_deg"]:g}° '
              f'A={row["A"]:.8f} dA={row["delta_A"]:+.6g} complex={row["complex_error"]:.6g}')
    if data['gpu']:
        print(data['gpu']['device'],max(r['complex_error'] for r in data['gpu']['rows']))


if __name__=='__main__':
    main()
