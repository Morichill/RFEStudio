"""Separate Yee spacing, PML thickness and normal-projector sampling."""
import argparse
from contextlib import contextmanager, nullcontext
import csv
import json
from pathlib import Path
import runpy
import sys


ROOT=Path(__file__).resolve().parents[1]
POLARIZATIONS=('s','p')
STEPS=(3000,2400,2000,1500,1000,750,500,375,250)
COMPACT_STEPS=(3000,1500,1000,750,500,375,250)
STANDARD_PML=72000
THICK_PML=144000
COMPACT_PAD=12000
COMPACT_PMLS=(36000,72000)


@contextmanager
def bounded_case_lock(path,mp):
    stream=None
    error=None
    if mp.am_master():
        try:
            stream=path.with_suffix('.lock').open('a+b')
            if sys.platform=='win32':
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(stream,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as failure:
            error=failure
    try:
        if not mp.broadcast(0,error is None):
            if error is not None:
                raise OSError(f'Could not lock the bounded Meep case in {path.parent}: {error}') from error
            raise SystemExit(1)
        yield
    finally:
        if stream is not None:
            stream.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--meep-cache',type=Path)
    parser.add_argument('--read-meep-dir',type=Path,action='append',default=[],
                        help='read points produced by independent runs, without copying files')
    parser.add_argument('--rcwa-cache',type=Path,help='reuse the previous ×2 projector spectra at 729 harmonics')
    parser.add_argument('--order',type=int,default=13,choices=(7,9,11,13,14,15,16,17,18,19))
    parser.add_argument('--gpu',type=int)
    parser.add_argument('--stage',choices=('all','pml','grid','projector','report'),default='all')
    parser.add_argument('--projector-refinement',type=int,choices=(1,2,4),
                        help='run one projector refinement and use it for the optional OpenCL check')
    parser.add_argument('--pml-step-nm',type=int,choices=STEPS,default=3000,
                        help='Yee spacing for the isolated PML doubling test')
    parser.add_argument('--only-step-nm',type=int,choices=STEPS,help='run just this Yee spacing in grid stage')
    parser.add_argument('--polarization',choices=POLARIZATIONS,help='restrict a run to one incident polarization')
    parser.add_argument('--compact',action='store_true',help='include the cell with 12 µm padding and compact PML')
    parser.add_argument('--compact-pml-nm',type=int,choices=COMPACT_PMLS,default=COMPACT_PMLS[0],
                        help='PML thickness to run in the compact cell')
    parser.add_argument('--memory-budget-mib',type=int,help='hard Windows commit or Linux address-space budget across ranks')
    parser.add_argument('--fold-reference',action='store_true',help='use a four-cell vacuum Bloch reference in X and Y')
    parser.add_argument('--axial-chunks',action='store_true',
                        help='isolate the material in axial bands over two or four MPI ranks')
    checkpoints=parser.add_mutually_exclusive_group()
    checkpoints.add_argument('--write-checkpoint',type=Path,help='save the sample fields and DFT at 60%% of its runtime')
    checkpoints.add_argument('--resume-checkpoint',type=Path,help='continue an identical saved benchmark')
    args=parser.parse_args()
    checkpoint=args.write_checkpoint or args.resume_checkpoint
    if checkpoint is not None and (sys.platform!='linux' or not args.fold_reference or not args.axial_chunks
                                   or args.memory_budget_mib is None):
        parser.error('Checkpoints require bounded Linux MPI runs with HDF5, folded reference and axial chunks.')
    if args.memory_budget_mib is not None and (args.memory_budget_mib<=0 or args.stage!='grid'
            or args.only_step_nm is None or args.polarization is None or sys.platform not in ('win32','linux')):
        parser.error('A hard memory budget requires Windows or Linux, a positive size and a single grid and polarization.')
    memory_budget=args.memory_budget_mib*2**20 if args.memory_budget_mib else None
    master=True
    if args.stage in ('grid','pml','all'):
        import meep as mp

        master=mp.am_master()
        if mp.count_processors()>1 and (args.stage!='grid' or args.only_step_nm is None):
            parser.error('Run one Meep grid spacing per MPI invocation.')
    if args.axial_chunks and (args.stage!='grid' or args.only_step_nm is None or
                              mp.count_processors() not in (2,4)):
        parser.error('Axial chunks require one grid spacing and two or four MPI ranks.')
    args.out.mkdir(parents=True,exist_ok=True)
    common=runpy.run_path(str(ROOT/'tools'/'check-yee-xy.py'))
    native=runpy.run_path(str(ROOT/'tools'/'check-rcwa-analytic.py'))['native_outline']
    config=json.loads((ROOT/'examples'/'RFE_Floquet_Analytic_Normals.optics.json')
                      .read_text('utf-8'))['settings']['volume']['config']
    scheduler=common['Scheduler'](args.out)
    score=common['scores']
    save=common['solver']._save
    w=config['lo']
    polarizations=(args.polarization,) if args.polarization else POLARIZATIONS

    def cached(path):
        state=json.loads(path.read_text('utf-8')) if path.exists() else {'fixture':config}
        if state.get('fixture')!=config:
            parser.error(f'The cached fixture differs in {path}.')
        return state

    for path in (args.meep_cache,args.rcwa_cache):
        if path is not None and not path.is_file():
            parser.error(f'The supplied cache does not exist: {path}')
    for path in args.read_meep_dir:
        if not path.is_dir():
            parser.error(f'The supplied results directory does not exist: {path}')
    previous=cached(args.meep_cache) if args.meep_cache else {}
    old_rcwa=cached(args.rcwa_cache) if args.rcwa_cache else {}
    meep={}

    def outline(step,thickness,padding,run):
        suffix=f'-{padding}' if padding!=config['pad'] else ''
        path=args.out/f'meep-{step}-{thickness}{suffix}.json'
        state=cached(path)
        imported_points=[(source,cached(source/path.name)) for source in args.read_meep_dir]
        for pol in polarizations:
            key=f'{step}/{pol}/outline'
            for source,imported in imported_points:
                if pol in imported:
                    if pol in state and imported[pol]!=state[pol]:
                        parser.error(f'Conflicting {pol} data for {path.name} in {source}.')
                    state[pol]=imported[pol]
            if thickness==STANDARD_PML and padding==config['pad'] and key in previous:
                state.setdefault(pol,previous[key])
            if run and pol in state and args.fold_reference!=(state[pol].get('reference')=='folded'):
                parser.error(f'Reference protocol differs in {path}. Use a separate output directory.')
            if run and pol in state and args.axial_chunks!=(state[pol].get('partition')=='axial bands'):
                parser.error(f'Chunk layout differs in {path}. Use a separate output directory.')
            if pol not in state and run:
                import meep as mp

                precision='single' if mp.is_single_precision() else 'double'
                if any(other in state and state[other].get('precision','double')!=precision for other in POLARIZATIONS):
                    parser.error(f'Meep precision differs from existing points in {path}. Use a new output directory.')
                last=None

                def progress(_,phase,fraction):
                    nonlocal last
                    percent=max(p for p in (0,1,5,25,50,75,100) if p<=fraction*100)
                    current=phase,percent
                    if master and current!=last:
                        print('Meep',step,thickness,padding,pol,('reference','sample')[phase],
                              f'{percent}%',flush=True)
                        last=current

                c=dict(config,dx=step,pml=thickness,pad=padding,pol=pol)
                lock=bounded_case_lock(path,mp) if memory_budget is not None else nullcontext()
                with lock:
                    if memory_budget is not None:
                        state.update(cached(path))
                    if pol not in state:
                        result=native(c,w,scheduler,common,progress,memory_budget=memory_budget,
                                      fold_reference=args.fold_reference,axial_chunks=args.axial_chunks,
                                      checkpoint=checkpoint,resume=args.resume_checkpoint is not None)
                        if result is None:
                            return
                        state[pol]=result
                        if master:
                            save(path,state)
                        mp.all_wait()
            if pol in state:
                meep[f'{step}/{thickness}/{padding}/{pol}']=state[pol]

    def run_grid(step):
        selected=args.only_step_nm==step or (args.only_step_nm is None and step>=1000)
        return args.stage in ('all','grid') and selected

    for step in STEPS:
        run_standard=not args.compact or (args.only_step_nm is None and step>1000)
        standard_grid=run_grid(step) and run_standard
        run_pml=args.stage in ('all','pml') and step==args.pml_step_nm
        outline(step,STANDARD_PML,config['pad'],standard_grid or run_pml)
    for step in STEPS:
        run=args.stage in ('all','pml') and step==args.pml_step_nm
        outline(step,THICK_PML,config['pad'],run)
    if args.compact:
        for thickness in COMPACT_PMLS:
            for step in COMPACT_STEPS:
                run=thickness==args.compact_pml_nm and (run_grid(step) or (args.stage=='pml' and step==3000))
                outline(step,thickness,COMPACT_PAD,run)

    if not master:
        return

    path=args.out/'projectors.json'
    rcwa=cached(path)
    parity=rcwa.setdefault('gpu',{})
    count=(2*args.order+1)**2
    for ratio in (1,2,4):
        for pol in polarizations:
            c=dict(config,dx=1500,pol=pol)
            key=f'{count}/{ratio}/{pol}'
            previous_key=f'{pol}/analytic/729'
            if ratio==2 and count==729 and previous_key in old_rcwa:
                rcwa.setdefault(key,old_rcwa[previous_key])
            if args.stage in ('all','projector') and args.projector_refinement in (None,ratio):
                if key not in rcwa:
                    rcwa[key]=common['rcwa'](c,w,args.order,scheduler,method='analytic',
                                              geometry='analytic',refinement=ratio)
                    assert rcwa[key]['projector_refinement']==ratio
                    save(path,rcwa)
                print('RCWA',key,f'A={rcwa[key]["row"]["A"]:.8f}',flush=True)
                if (ratio==(args.projector_refinement or 4) and args.gpu is not None
                        and parity.get(key,{}).get('adapter')!=args.gpu):
                    device=common['rcwa'](c,w,args.order,scheduler,args.gpu,method='analytic',
                                          geometry='analytic',refinement=ratio)
                    delta=score(device,rcwa[key],pol)
                    assert delta['complex_error']<1.e-10 and abs(delta['delta_A'])<1.e-10
                    parity[key]=dict(device=device['device'],adapter=args.gpu,**delta)
                    save(path,rcwa)

    rows=[]

    def compare(series,current,reference,pol,left,right):
        if (series!='RCWA to Meep' and left.get('precision','double')!=right.get('precision','double')):
            return
        rows.append(dict(series=series,pol=pol,current=current,reference=reference,**score(left,right,pol)))

    for pol in polarizations:
        for step in STEPS:
            standard=f'{step}/{STANDARD_PML}/{config["pad"]}/{pol}'
            thick=f'{step}/{THICK_PML}/{config["pad"]}/{pol}'
            compact=f'{step}/{COMPACT_PMLS[0]}/{COMPACT_PAD}/{pol}'
            compact_thick=f'{step}/{COMPACT_PMLS[1]}/{COMPACT_PAD}/{pol}'
            for name,key in (('PML doubling',thick),('Compact cell',compact)):
                if key in meep and standard in meep:
                    compare(name,key,standard,pol,meep[key],meep[standard])
            if compact_thick in meep and compact in meep:
                compare('Compact PML doubling',compact_thick,compact,pol,meep[compact_thick],meep[compact])
        available=[key for key in (f'{count}/{r}/{pol}' for r in (1,2,4)) if key in rcwa]
        for coarse,fine in zip(available,available[1:]):
            compare('Projector spacing',fine,coarse,pol,rcwa[fine],rcwa[coarse])
        cells=[(STANDARD_PML,config['pad'])]
        if args.compact:
            cells.extend((thickness,COMPACT_PAD) for thickness in COMPACT_PMLS)
        for thickness,padding in cells:
            latest=[key for key in (f'{h}/{thickness}/{padding}/{pol}' for h in STEPS) if key in meep]
            for coarse,fine in zip(latest,latest[1:]):
                compare('Yee spacing',fine,coarse,pol,meep[fine],meep[coarse])
            if latest:
                for key in available:
                    compare('RCWA to Meep',key,latest[-1],pol,rcwa[key],meep[latest[-1]])
    save(args.out/'report.json',dict(meep=meep,rcwa=rcwa,comparisons=rows))
    if rows:
        with (args.out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__=='__main__':
    main()
