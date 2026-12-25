"""Compare direct and boundary-normal RCWA with independent 3D Meep spectra."""
import argparse
import csv
import json
from pathlib import Path
import runpy


ROOT=Path(__file__).resolve().parents[1]
ANGLES=(0,16,28)
POLARIZATIONS=('s','p')
METHODS=('direct','normal')
ORDERS=(2,3,4,5)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--gpu',type=int)
    parser.add_argument('--fine',action='store_true',help='check both polarizations at 16° on the 3 µm mesh')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    common=runpy.run_path(str(ROOT/'tools'/'check-yee-xy.py'))
    scheduler=common['Scheduler'](args.out)
    save=common['solver']._save
    score=common['scores']
    config=json.loads((ROOT/'examples'/'RFE_Floquet_Absorber_XY.optics.json')
                      .read_text('utf-8'))['settings']['volume']['config']
    wavelength=config['lo']
    path=args.out/'meep.json'
    saved=json.loads(path.read_text('utf-8')) if path.exists() else {}
    if saved.get('fixture',config)!=config:
        parser.error('The saved Meep spectra use a different fixture.')
    saved['fixture']=config
    bricks=common['volume'].prepare(config,[wavelength],[],{})['bricks']
    results=dict(fixture=config,rcwa={},meep={},gpu={})
    metrics=[]
    step_pairs=[(step,theta) for theta in ANGLES for step in (6000,4000)]
    if args.fine:
        step_pairs.append((3000,16))
    for theta in ANGLES:
        for pol in POLARIZATIONS:
            key=f'{theta}/{pol}'
            c=dict(config,theta=theta,pol=pol)
            runs={method:{(2*m+1)**2:common['rcwa'](c,wavelength,m,scheduler,method=method)
                          for m in ORDERS} for method in METHODS}
            results['rcwa'][key]=runs
            if args.gpu is not None:
                accelerated=common['rcwa'](c,wavelength,ORDERS[-1],scheduler,args.gpu,method='normal')
                details=score(accelerated,runs['normal'][121],pol)
                assert details['complex_error']<1.e-10 and abs(details['delta_A'])<1.e-10
                results['gpu'][key]=dict(device=accelerated['device'],**details)
            for step,angle in step_pairs:
                if angle!=theta:
                    continue
                mesh_key=f'{step}/{theta}/{pol}'
                if mesh_key not in saved:
                    saved[mesh_key]=common['meep'](dict(c,dx=step),wavelength,(0.,0.,0.),True,scheduler)
                    save(path,saved)
                sample=saved[mesh_key]
                if sample['bricks']!=bricks:
                    raise ValueError('The CAD geometry changed with the Meep mesh.')
                results['meep'][mesh_key]=sample
            finest=min(step for step,angle in step_pairs if angle==theta)
            meep_reference=results['meep'][f'{finest}/{theta}/{pol}']
            for method,runs_by_count in runs.items():
                for count,record in runs_by_count.items():
                    metrics.append(dict(theta_deg=theta,pol=pol,method=method,harmonics=count,
                                        meep_step_nm=finest,**score(record,meep_reference,pol),
                                        to_121=score(record,runs_by_count[121],pol)['complex_error'],
                                        delta_A_to_121=record['row']['A']-runs_by_count[121]['row']['A']))
            for step,angle in step_pairs:
                if angle==theta:
                    record=results['meep'][f'{step}/{theta}/{pol}']
                    metrics.append(dict(theta_deg=theta,pol=pol,method='Meep',harmonics='',
                                        meep_step_nm=step,**score(record,meep_reference,pol),
                                        to_121='',delta_A_to_121=''))
            save(args.out/'report.json',results)
            print(f'{theta}° {pol} · Meep {finest/1000:g} μm · A={meep_reference["row"]["A"]:.7f}',flush=True)
    with (args.out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)


if __name__=='__main__':
    main()
