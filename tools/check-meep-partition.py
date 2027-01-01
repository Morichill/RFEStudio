"""Compare two complete Floquet runs without changing their physical setup."""
import argparse
import json
from pathlib import Path
import runpy


ROOT=Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def compare(pol,point,reference):
    by_order=lambda sample: {tuple(order[:2]):order for order in sample['orders']}
    orders,ref_orders=by_order(point),by_order(reference)
    if orders.keys()!=ref_orders.keys():
        raise ValueError(f'Open Floquet orders differ for {pol}.')
    if point['planes_nm']!=reference['planes_nm']:
        raise ValueError(f'Phase reference planes differ for {pol}.')
    fields={}
    for channel,j in zip(('Rs','Rp','Ts','Tp'),range(6,14,2),strict=True):
        ours=orders[(-1,0)][j:j+2]
        ref=ref_orders[(-1,0)][j:j+2]
        delta=complex(*ours)-complex(*ref)
        fields[channel]=dict(meep=ours,reference=ref,abs_delta=abs(delta))
    scorer=runpy.run_path(str(ROOT/'tools/check-yee-xy.py'))['scores']
    return dict(pol=pol,absorption_meep_pct=100*point['row']['A'],
                absorption_reference_pct=100*reference['row']['A'],
                delta_A_pp=100*(point['row']['A']-reference['row']['A']),
                max_complex_delta=scorer(point,reference,pol)['complex_error'],
                minus_one_zero=fields,
                max_minus_one_zero=max(value['abs_delta'] for value in fields.values()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pol',choices=('s','p'),required=True)
    parser.add_argument('--meep',type=Path,required=True)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--other-meep',type=Path)
    group.add_argument('--rcwa',type=Path)
    parser.add_argument('--baseline-memory',type=Path)
    parser.add_argument('--interface-memory',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    run=load(args.meep)
    point=run[args.pol]
    archive_path=args.other_meep or args.rcwa
    data=load(archive_path)
    if args.other_meep:
        if any(run[key]!=data[key] for key in ('fixture','step_nm','lossless_control')):
            raise ValueError('The two Meep runs must share the same CAD and Yee spacing.')
        reference=data[args.pol]
        names=('axial_nm','measured_planes_nm','courant','precision','decay_periods',
               'ellipse_vertices','yee_smoothing','z_offset_cells','conductivity_averaging')
        if any(point[name]!=reference[name] for name in names):
            raise ValueError('The two Meep runs must share physical settings.')
    else:
        reference=data['rcwa'][args.pol]
    result=compare(args.pol,point,reference)
    result.update(step_nm=run['step_nm'],meep_peak_rss_bytes=point['sum_rank_peak_rss_bytes'],
                  meep_elapsed_seconds=point['elapsed_seconds'],partition=point['partition'])
    if args.other_meep:
        result['reference_peak_rss_bytes']=reference['sum_rank_peak_rss_bytes']
        result['reference_elapsed_seconds']=reference['elapsed_seconds']
        if result['max_complex_delta']>2e-6 or abs(result['delta_A_pp'])>2e-4:
            raise ArithmeticError(f'The chunk layouts disagree: {result}')
    if args.baseline_memory and args.interface_memory:
        baseline,bands=map(load,(args.baseline_memory,args.interface_memory))
        if baseline['grid']!=bands['grid'] or baseline['row']!=bands['row']:
            raise ValueError('Memory probes must share the lattice and the number of steps.')
        original=baseline['sum_rank_peak_rss_bytes']
        reduced=bands['sum_rank_peak_rss_bytes']
        result['memory_probe']=dict(baseline=baseline,interface=bands,saving_bytes=original-reduced,
                                    saving_pct=100*(original-reduced)/original)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    main()
