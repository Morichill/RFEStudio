"""Compare 88-period Meep spectra at fixed geometry against matched archives."""
from argparse import ArgumentParser
import json
import math
from pathlib import Path
import runpy


ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--pol',choices=('s','p'),required=True)
    parser.add_argument('--meep',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    common=runpy.run_path(str(ROOT/'tools/check-meep-partition.py'))
    load,compare=common['load'],common['compare']
    thin=load(ROOT/'docs/validation/meep-thin-pml-01875.json')
    wide=load(ROOT/'docs/validation/meep-tail88-01875.json')
    run=load(args.meep)
    pol=args.pol
    if run['fixture']!=thin['fixture'] or run['fixture']!=wide['fixture']:
        raise ValueError('The archives must describe the same CAD and incident direction.')
    if run['step_nm']!=187.5 or run.get('lossless_control'):
        raise ValueError('The fine comparison requires the lossy 187.5 nm run.')
    current=run[pol]
    same_pml=thin['results'][pol]['pml_6_um']
    same_window=wide['meep_88'][pol]
    if current['decay_periods']!=88 or current['axial_nm']!=same_pml['axial_nm']:
        raise ValueError('Expected the 88-period time window, 6 µm PML and matched ports.')
    settings=('measured_planes_nm','planes_nm','courant','precision','partition','ranks',
              'reference','ellipse_vertices')
    if any(current[key]!=prior[key] for prior in (same_pml,same_window) for key in settings):
        raise ValueError('The port planes, Yee settings and shape approximation must match.')
    if any(current[key]!=same_pml[key] for key in ('z_offset_cells','yee_smoothing','conductivity_averaging')):
        raise ValueError('The two 6 µm PML runs must share material sampling settings.')
    if any(current['axial_nm'][key]!=same_window['axial_nm'][key] for key in ('r','t','pad')):
        raise ValueError('The two 88-period runs must share the same ports and vacuum margin.')
    reference=wide['rcwa'][pol]
    history=[*current.get('checkpoint',{}).get('segments',()),current]
    balance={key:math.fsum(row[index] for row in current['orders'])-current['row'][key]
             for index,key in ((4,'R'),(5,'T'))}
    result=dict(pol=pol,step_nm=run['step_nm'],axial_nm=current['axial_nm'],
                reference_harmonics=1849,reference_projector_step_nm=93.75,
                decay_periods=current['decay_periods'],
                source_decay_periods=current.get('source_decay_periods'),
                peak_rss_bytes=max(item['sum_rank_peak_rss_bytes'] for item in history),
                meep_seconds=math.fsum(item['elapsed_seconds'] for item in history),
                order_minus_flux=balance,meep_vs_rcwa=compare(pol,current,reference),
                meep_88_vs_22_same_pml=compare(pol,current,same_pml),
                meep_pml_6_vs_9_same_88=compare(pol,current,same_window))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    main()
