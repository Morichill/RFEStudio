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
    parser.add_argument('--finest',type=Path,action='append',default=[],help='FP32 Meep 375 nm run directory')
    parser.add_argument('--extended',action='store_true',help='use the published 750 nm baseline and 961 harmonics')
    parser.add_argument('--375nm',dest='step375',action='store_true',
                        help='use the published 500 nm baseline and extend to 1225 harmonics')
    parser.add_argument('--250nm',dest='step250',action='store_true',
                        help='use the published 375 nm baseline and extend to 1521 harmonics')
    parser.add_argument('--partial',action='store_true',help='allow missing new points for a status report')
    args=parser.parse_args()
    common=runpy.run_path(str(ROOT/'tools/check-yee-xy.py'))
    score=common['scores']
    if sum((args.extended,args.step375,args.step250))>1:
        parser.error('Choose one convergence series.')
    crossed=args.step375 or args.step250
    if crossed and (args.finer or args.fine or args.double):
        parser.error('Use --finest for the new Meep points in this series.')
    if args.finest and not crossed:
        parser.error('--finest requires --375nm or --250nm.')
    extended=args.extended or crossed
    baseline_name='meep-0375.json' if args.step250 else 'meep-050.json' if args.step375 else (
        'meep-075.json' if extended else 'meep-1um.json')
    baseline_path=args.baseline or ROOT/'docs/validation'/baseline_name
    baseline=load(baseline_path)
    cache=load(args.rcwa_cache)
    fixture=baseline['fixture'] if extended else baseline['rcwa']['fixture']
    if cache['fixture']!=fixture:
        parser.error('RCWA cache and Meep baseline must use the same fixture.')
    if args.extended and (args.fine or args.double):
        parser.error('The extended baseline already includes 750 nm FP32 and 1000 nm FP64.')
    if args.finer and not extended:
        parser.error('--finer requires --extended.')
    smallest=250 if args.step250 else 375 if args.step375 else 500 if extended else 750
    try:
        if extended:
            fine=points(args.finest if crossed else args.finer,smallest,'single',fixture)
            double={pol:baseline['meep'][f'1000/double/{pol}'] for pol in POLARIZATIONS}
        else:
            fine=points(args.fine,750,'single',fixture)
            double=points(args.double,1000,'double',fixture)
    except (OSError,ValueError) as error:
        parser.error(str(error))
    old_steps=(*STEPS,500,375) if args.step250 else (*STEPS,500) if args.step375 else STEPS
    steps=(*old_steps,smallest) if extended else STEPS
    counts=(1225,1369,1521) if args.step250 else (961,1089,1225) if args.step375 else (
        (729,841,961) if extended else BASIS)
    source={**baseline['rcwa'],**cache} if crossed else cache
    missing_basis=[f'{pol}/{method}/{count}' for pol in POLARIZATIONS for method in METHODS
                   for count in counts if f'{pol}/{method}/{count}' not in source]
    if missing_basis:
        parser.error('Missing RCWA results: '+', '.join(missing_basis))
    missing=[f'{name}/{pol}' for name,available in ((f'{smallest} FP32',fine),('1000 FP64',double))
             for pol in POLARIZATIONS if pol not in available]
    if missing and not args.partial:
        parser.error('Missing results: '+', '.join(missing))

    rows=[]
    diagnostic=[]
    meep={}
    rcwa={}
    for pol in POLARIZATIONS:
        if extended:
            grid={step:baseline['meep'][f'{step}/single/{pol}'] for step in old_steps}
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

        basis={f'{pol}/{method}/{count}':source[f'{pol}/{method}/{count}']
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
                # The crossed comparison separates changes in Yee spacing from changes in basis.
                compared_counts=counts if crossed and step in (old_steps[-1],smallest) else counts[-1:]
                for count in compared_counts:
                    gap=compare('RCWA to Meep',pol,method,str(count),f'{step}/single',
                                basis[f'{pol}/{method}/{count}'],grid[step],score)
                    rows.append(gap)
                    if step==smallest and count==counts[-1]:
                        diagnostic.append(dict(pol=pol,method=method,**refinement_scale(gap,yee[-1],harmonic)))

    gpu=cache.get('gpu',{}) if args.step250 else (
        cache.get('gpu') or (baseline['gpu'] if extended else baseline['rcwa']['gpu']))
    args.out.mkdir(parents=True,exist_ok=True)
    common['solver']._save(args.out/'report.json',dict(fixture=fixture,pml_nm=PML,pad_nm=PAD,missing=missing,
        meep=meep,rcwa=rcwa,gpu=gpu,comparisons=rows,diagnostic=diagnostic))
    with (args.out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
