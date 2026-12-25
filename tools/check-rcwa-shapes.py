"""Compare exact material Fourier integrals with voxel RCWA and native-contour Meep."""
import argparse
import csv
import json
from pathlib import Path
import runpy


ROOT=Path(__file__).resolve().parents[1]
STEPS=(3000,2400,2000)
POLARIZATIONS=('s','p')


def extended(c,w,scheduler,common):
    """CPU diagnostic above the interactive harmonic limit."""
    import numpy as np
    import rcwa
    import rcwa_shapes

    layers,reason=rcwa_shapes.stack(c)
    if reason:
        raise ValueError(reason)
    need=common['estimate']('volume',dict(project={'wavelengths':[w]},options=c))
    need['ram']+=320*((2*361)**2-(2*121)**2)
    _,ticket=scheduler.check(need,True)
    try:
        epsilon=np.ones(len(c['objects'])+1,dtype=complex)
        used=range(len(c['objects']))
        for i,series in common['volume'].material_data(c,used,[w],[],{}).items():
            epsilon[i+1]=complex(*series[0])**2
        out={}
        for order in (7,9):
            row,orders=rcwa.point(c,w,layers,epsilon,order,order)
            out[(2*order+1)**2]=dict(row=row,orders=orders)
        return out
    finally:
        scheduler.release(ticket)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--meep-cache',type=Path,help='reuse checked native Meep spectra')
    parser.add_argument('--gpu',type=int)
    parser.add_argument('--extended',action='store_true',help='check 225 and 361 harmonics on the 2 µm case')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    common=runpy.run_path(str(ROOT/'tools'/'check-yee-xy.py'))
    native_outline=runpy.run_path(str(ROOT/'tools'/'check-rcwa-analytic.py'))['native_outline']
    config=json.loads((ROOT/'examples'/'RFE_Floquet_Analytic_Normals.optics.json')
                      .read_text('utf-8'))['settings']['volume']['config']
    w=config['lo']
    local_cache=args.out/'meep.json'
    source=args.meep_cache or local_cache
    meep=json.loads(source.read_text('utf-8')) if source.exists() else {'fixture':config}
    if meep.get('fixture')!=config:
        parser.error('The cached Meep data use a different geometry.')
    scheduler=common['Scheduler'](args.out)
    save=common['solver']._save
    score=common['scores']
    for step in STEPS:
        for pol in POLARIZATIONS:
            key=f'{step}/{pol}/outline'
            if key not in meep:
                meep[key]=native_outline(dict(config,dx=step,pol=pol),w,scheduler,common)
                save(local_cache,meep)
    results=dict(meep={k:v for k,v in meep.items() if not k.endswith('/voxel')},rcwa={},gpu={})
    rows=[]
    for step in STEPS:
        for pol in POLARIZATIONS:
            c=dict(config,dx=step,pol=pol)
            reference=meep[f'{min(STEPS)}/{pol}/outline']
            m=meep[f'{step}/{pol}/outline']
            rows.append(dict(step_nm=step,pol=pol,geometry='Meep outline',factorization='',harmonics='',
                             **score(m,reference,pol),to_121='',delta_A_to_121=''))
            for geometry in ('voxel','analytic'):
                for method in ('direct','analytic'):
                    runs={count:common['rcwa'](c,w,order,scheduler,method=method,geometry=geometry)
                          for count,order in ((25,2),(49,3),(81,4),(121,5))}
                    target=runs[121]
                    for count,record in runs.items():
                        assert record['geometry']==geometry
                        key=f'{step}/{pol}/{geometry}/{method}/{count}'
                        results['rcwa'][key]=record
                        internal=score(record,target,pol)
                        rows.append(dict(step_nm=step,pol=pol,geometry=geometry,factorization=method,
                                         harmonics=count,**score(record,reference,pol),
                                         to_121=internal['complex_error'],delta_A_to_121=internal['delta_A']))
                    if args.gpu is not None and geometry=='analytic' and step==min(STEPS):
                        device=common['rcwa'](c,w,5,scheduler,args.gpu,method=method,geometry=geometry)
                        parity=score(device,target,pol)
                        assert parity['complex_error']<1.e-10 and abs(parity['delta_A'])<1.e-10
                        results['gpu'][f'{pol}/{method}']=dict(device=device['device'],**parity)
                    if args.extended and geometry=='analytic' and step==min(STEPS):
                        options=dict(c,lab=dict(kind='rcwa',rcwa_factorization=method,
                                                rcwa_geometry=geometry,harmonics_x=5,harmonics_y=5))
                        for count,record in extended(options,w,scheduler,common).items():
                            results['rcwa'][f'{step}/{pol}/{geometry}/{method}/{count}']=record
                            increment=score(record,target,pol)
                            rows.append(dict(step_nm=step,pol=pol,geometry=geometry,factorization=method,
                                             harmonics=count,**score(record,reference,pol),
                                             to_121=increment['complex_error'],
                                             delta_A_to_121=increment['delta_A']))
            print(f'{step} nm {pol} · Meep outline A={m["row"]["A"]:.8f}',flush=True)
    save(args.out/'report.json',results)
    with (args.out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
