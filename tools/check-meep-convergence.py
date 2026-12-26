"""Compare a paired Meep precision run and separate Yee/RCWA refinements."""
import argparse
import csv
import json
import math
from pathlib import Path
import runpy


ROOT=Path(__file__).resolve().parents[1]
POLARIZATIONS=('s','p')
METHODS=('direct','analytic')
STEPS=(1500,1000,750)
PML=36000
PAD=12000
BASIS=(529,729)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def points(paths,step,precision,fixture):
    result={}
    for folder in paths:
        path=folder/f'meep-{step}-{PML}-{PAD}.json'
        state=load(path)
        if state['fixture']!=fixture:
            raise ValueError(f'Fixture mismatch in {path}.')
        for pol in POLARIZATIONS:
            if pol in state:
                if pol in result or state[pol].get('precision')!=precision:
                    raise ValueError(f'Duplicate polarization or unexpected precision in {path}.')
                result[pol]=state[pol]
    return result


def compare(name,pol,method,current,reference,left,right,score):
    return dict(series=name,pol=pol,method=method,current=current,reference=reference,**score(left,right,pol))


def refinement_scale(gap,yee,harmonic):
    result={}
    for key in ('complex_error','delta_A'):
        scale=abs(yee[key])+abs(harmonic[key])
        residual=abs(gap[key])
        result[key]=dict(residual=residual,scale=scale,within_scale=residual<=scale)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--baseline',type=Path)
    parser.add_argument('--rcwa-cache',required=True,type=Path)
    parser.add_argument('--fine',type=Path,action='append',default=[],help='FP32 Meep 750 nm run directory')
    parser.add_argument('--double',type=Path,action='append',default=[],help='FP64 Meep 1000 nm run directory')
    parser.add_argument('--finer',type=Path,action='append',default=[],help='FP32 Meep 500 nm run directory')
    parser.add_argument('--extended',action='store_true',help='use the published 750 nm baseline and 961 harmonics')
    parser.add_argument('--partial',action='store_true',help='allow missing new points for a status report')
    args=parser.parse_args()
    common=runpy.run_path(str(ROOT/'tools/check-yee-xy.py'))
    score=common['scores']
    baseline_path=args.baseline or ROOT/'docs/validation'/('meep-075.json' if args.extended else 'meep-1um.json')
    baseline=load(baseline_path)
    cache=load(args.rcwa_cache)
    fixture=baseline['fixture'] if args.extended else baseline['rcwa']['fixture']
    if cache['fixture']!=fixture:
        parser.error('RCWA cache and Meep baseline must use the same fixture.')
    if args.extended and (args.fine or args.double):
        parser.error('The extended baseline already includes 750 nm FP32 and 1000 nm FP64.')
    if args.finer and not args.extended:
        parser.error('--finer requires --extended.')
    try:
        if args.extended:
            fine=points(args.finer,500,'single',fixture)
            double={pol:baseline['meep'][f'1000/double/{pol}'] for pol in POLARIZATIONS}
        else:
            fine=points(args.fine,750,'single',fixture)
            double=points(args.double,1000,'double',fixture)
    except (OSError,ValueError) as error:
        parser.error(str(error))
    smallest=500 if args.extended else 750
    steps=(*STEPS,500) if args.extended else STEPS
    counts=(729,841,961) if args.extended else BASIS
    missing=[f'{name}/{pol}' for name,available in ((f'{smallest} FP32',fine),('1000 FP64',double))
             for pol in POLARIZATIONS if pol not in available]
    if missing and not args.partial:
        parser.error('Missing results: '+', '.join(missing))

    rows=[]
    diagnostic=[]
    meep={}
    rcwa={}
    for pol in POLARIZATIONS:
        if args.extended:
            grid={step:baseline['meep'][f'{step}/single/{pol}'] for step in STEPS}
        else:
            grid={step:baseline['meep'][f'{step}/{PML}/{PAD}/{pol}'] for step in (1500,1000)}
        if any(point.get('precision')!='single' for point in grid.values()):
            parser.error('The baseline must contain paired FP32 Meep 1500/1000 nm points.')
        if pol in fine:
            grid[smallest]=fine[pol]
        for step,record in grid.items():
            meep[f'{step}/single/{pol}']=record
        if pol in double:
            meep[f'1000/double/{pol}']=double[pol]

        basis={f'{pol}/{method}/{count}':cache[f'{pol}/{method}/{count}']
               for method in METHODS for count in counts}
        rcwa.update(basis)
        expected=(-fixture['r'],fixture['depth']+fixture['t'])
        selected=[*grid.values(),*basis.values()]
        if pol in double:
            selected.append(double[pol])
        for point in selected:
            power=[point['row'][key] for key in ('R','T','A')]
            if (point['row']['wavelength']!=fixture['lo'] or len(point['planes_nm'])!=2
                    or not all(math.isclose(a,b,abs_tol=1.e-6,rel_tol=0.) for a,b in zip(point['planes_nm'],expected))
                    or not math.isclose(sum(power),1.,abs_tol=1.e-10,rel_tol=0.)
                    or len(point['orders'])!=4 or not all(len(order)==14 and all(map(math.isfinite,order))
                                                         for order in point['orders'])):
                parser.error(f'Incompatible wavelength, reference planes, power or orders for {pol}.')

        yee=[]
        valid=[step for step in steps if step in grid]
        for coarse,step in zip(valid,valid[1:]):
            row=compare('Meep Yee spacing',pol,'',f'{step}/single',f'{coarse}/single',grid[step],grid[coarse],score)
            yee.append(row)
            rows.append(row)
        if pol in double:
            rows.append(compare('Meep FP32 to FP64',pol,'','1000/single','1000/double',grid[1000],double[pol],score))
        for method in METHODS:
            for low_count,high_count in zip(counts,counts[1:]):
                low,high=(basis[f'{pol}/{method}/{count}'] for count in (low_count,high_count))
                harmonic=compare('RCWA basis',pol,method,str(high_count),str(low_count),high,low,score)
                rows.append(harmonic)
            for step in valid:
                gap=compare('RCWA to Meep',pol,method,str(counts[-1]),f'{step}/single',high,grid[step],score)
                rows.append(gap)
                if step==smallest:
                    diagnostic.append(dict(pol=pol,method=method,**refinement_scale(gap,yee[-1],harmonic)))

    gpu=cache.get('gpu') or (baseline['gpu'] if args.extended else baseline['rcwa']['gpu'])
    args.out.mkdir(parents=True,exist_ok=True)
    common['solver']._save(args.out/'report.json',dict(fixture=fixture,pml_nm=PML,pad_nm=PAD,missing=missing,
        meep=meep,rcwa=rcwa,gpu=gpu,comparisons=rows,diagnostic=diagnostic))
    with (args.out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
