"""Compare separate modal and Yee mesh refinements of the lossy XY absorber."""
import argparse
import csv
import json
from pathlib import Path
import runpy


ROOT=Path(__file__).resolve().parents[1]
POLARIZATIONS=('s','p')
METHODS=('direct','analytic')
ORDERS=(5,9,11,13)
STEPS=(3000,2400,2000,1500)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--meep-cache',type=Path,help='reuse previously checked outline spectra')
    parser.add_argument('--gpu',type=int)
    parser.add_argument('--extended',action='store_true',help='also solve the 841- and 961-harmonic bases')
    parser.add_argument('--orders',type=int,nargs='+',choices=range(5,18),
                        help='solve only these square half-orders in RCWA-only mode')
    stage=parser.add_mutually_exclusive_group()
    stage.add_argument('--rcwa-only',action='store_true')
    stage.add_argument('--meep-only',action='store_true')
    args=parser.parse_args()
    if args.orders and (not args.rcwa_only or args.extended):
        parser.error('--orders requires --rcwa-only without --extended.')
    orders=tuple(sorted(set(args.orders))) if args.orders else (*ORDERS,14,15) if args.extended else ORDERS
    args.out.mkdir(parents=True,exist_ok=True)
    common=runpy.run_path(str(ROOT/'tools'/'check-yee-xy.py'))
    native=runpy.run_path(str(ROOT/'tools'/'check-rcwa-analytic.py'))['native_outline']
    config=json.loads((ROOT/'examples'/'RFE_Floquet_Analytic_Normals.optics.json')
                      .read_text('utf-8'))['settings']['volume']['config']
    scheduler=common['Scheduler'](args.out)
    w=config['lo']
    save=common['solver']._save
    score=common['scores']

    def cached(path):
        state=json.loads(path.read_text('utf-8')) if path.exists() else {'fixture':config}
        if state.get('fixture')!=config:
            parser.error(f'The cached fixture differs in {path}.')
        return state

    meep_path=args.out/'meep.json'
    rcwa_path=args.out/'rcwa.json'
    rcwa=cached(rcwa_path)
    gpu=rcwa.setdefault('gpu',{})
    if not args.meep_only:
        for order in orders:
            modes=(2*order+1)**2
            for pol in POLARIZATIONS:
                c=dict(config,pol=pol,dx=min(STEPS))
                for method in METHODS:
                    key=f'{pol}/{method}/{modes}'
                    if key not in rcwa:
                        rcwa[key]=common['rcwa'](c,w,order,scheduler,method=method,geometry='analytic')
                        assert rcwa[key]['geometry']=='analytic'
                        save(rcwa_path,rcwa)
                    print('RCWA',key,f'A={rcwa[key]["row"]["A"]:.8f}',flush=True)
        if args.gpu is not None:
            order=orders[-1]
            for pol in POLARIZATIONS:
                c=dict(config,pol=pol,dx=min(STEPS))
                for method in METHODS:
                    key=f'{pol}/{method}/{(2*order+1)**2}'
                    if gpu.get(key,{}).get('adapter')!=args.gpu:
                        accelerated=common['rcwa'](c,w,order,scheduler,args.gpu,
                                                   method=method,geometry='analytic')
                        parity=score(accelerated,rcwa[key],pol)
                        assert parity['complex_error']<1.e-10 and abs(parity['delta_A'])<1.e-10
                        gpu[key]=dict(device=accelerated['device'],adapter=args.gpu,**parity)
                        save(rcwa_path,rcwa)
    if args.rcwa_only:
        return

    if args.meep_cache and not args.meep_cache.is_file():
        parser.error('The supplied Meep cache does not exist.')
    meep=cached(args.meep_cache) if args.meep_cache else {'fixture':config}
    meep.update(cached(meep_path))
    for step in STEPS:
        for pol in POLARIZATIONS:
            key=f'{step}/{pol}/outline'
            if key not in meep:
                previous=None

                def progress(_,phase,fraction):
                    nonlocal previous
                    current=phase,int(fraction*4)
                    if current!=previous:
                        print('Meep',key,('reference','sample')[phase],f'{25*current[1]}%',flush=True)
                        previous=current

                meep[key]=native(dict(config,dx=step,pol=pol),w,scheduler,common,progress)
                save(meep_path,meep)
            print('Meep',key,f'A={meep[key]["row"]["A"]:.8f}',flush=True)
    save(meep_path,meep)
    if args.meep_only:
        return

    rows=[]
    limits={}
    previous_step,last_step=STEPS[-2:]
    last_modes=(2*orders[-1]+1)**2
    previous_modes=(2*orders[-2]+1)**2
    for pol in POLARIZATIONS:
        reference=meep[f'{last_step}/{pol}/outline']
        mesh_change=score(meep[f'{previous_step}/{pol}/outline'],reference,pol)
        for step in STEPS:
            m=meep[f'{step}/{pol}/outline']
            rows.append(dict(pol=pol,solver='Meep outline',step_nm=step,harmonics='',
                             **score(m,reference,pol),to_highest_modes='',delta_A_to_highest_modes=''))
        for method in METHODS:
            modal_reference=rcwa[f'{pol}/{method}/{last_modes}']
            modal_change=score(rcwa[f'{pol}/{method}/{previous_modes}'],modal_reference,pol)
            gap=score(modal_reference,reference,pol)
            # Last-step changes give a comparison scale, not error bounds.
            limits[f'{pol}/{method}']=dict(meep_step_change=mesh_change,rcwa_order_change=modal_change,gap=gap)
            for order in orders:
                modes=(2*order+1)**2
                record=rcwa[f'{pol}/{method}/{modes}']
                change=score(record,modal_reference,pol)
                rows.append(dict(pol=pol,solver=f'RCWA {method}',step_nm=last_step,harmonics=modes,
                                 **score(record,reference,pol),to_highest_modes=change['complex_error'],
                                 delta_A_to_highest_modes=change['delta_A']))
    save(args.out/'report.json',dict(meep=meep,rcwa=rcwa,limits=limits))
    with (args.out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
