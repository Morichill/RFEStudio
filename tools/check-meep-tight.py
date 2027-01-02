"""Compare a shortened axial Meep cell with the archived port convention."""
import argparse
import json
import math
import os
from pathlib import Path
import runpy


ROOT=Path(__file__).resolve().parents[1]
FULL_PORT=36000
FULL_PAD=12000


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--step-nm',type=float,required=True,choices=(1500,750,500,375,250,187.5))
    parser.add_argument('--polarization',required=True,choices=('s','p'))
    parser.add_argument('--pml-nm',type=int,choices=(6000,7500,9000,12000,18000,21000,24000),default=18000)
    parser.add_argument('--stretch',type=float,choices=(1.,2.,3.,3.5,4.,5.25,7.,8.4,10.5),default=3.5)
    parser.add_argument('--short-vacuum',action='store_true',help='use 9 µm ports and a 1.5 µm source/gap margin')
    parser.add_argument('--ellipse-vertices',type=int,choices=(96,192),default=96)
    parser.add_argument('--lossless-control',action='store_true',
                        help='remove losses while preserving the instantaneous permittivity')
    parser.add_argument('--decay-periods',type=int,choices=(22,44,66,88))
    parser.add_argument('--memory-budget-mib',type=int,required=True)
    partition=parser.add_mutually_exclusive_group()
    partition.add_argument('--axial-chunks',action='store_true')
    partition.add_argument('--interface-chunks',action='store_true',
                           help='isolate Yee material interfaces in thin storage bands')
    parser.add_argument('--memory-probe',action='store_true',
                        help='measure sample allocation after eight steps without reporting a spectrum')
    parser.add_argument('--write-checkpoint',type=Path)
    parser.add_argument('--resume-checkpoint',type=Path)
    parser.add_argument('--extend-window',action='store_true',
                        help='allow resuming from the same setup with a shorter decay window')
    parser.add_argument('--checkpoint-fraction',type=float,default=.5)
    parser.add_argument('--z-offset-cells',type=float,choices=(-.25,0.,.25),default=0.)
    parser.add_argument('--substrate-flux',action='store_true',help='measure internal flux at depths 15, 24 and 33 µm')
    parser.add_argument('--no-yee-smoothing',action='store_true')
    parser.add_argument('--average-conductivity',action='store_true',
                        help='requires the patched Meep 1.36 benchmark build')
    args=parser.parse_args()
    if args.memory_budget_mib<=0:
        parser.error('A positive memory budget is required.')
    if not 0 < args.checkpoint_fraction < .9:
        parser.error('The checkpoint fraction must be between zero and 0.9.')
    if args.extend_window and not args.resume_checkpoint:
        parser.error('--extend-window requires --resume-checkpoint.')
    if args.average_conductivity:
        os.environ['RFE_MEEP_SIGMA_WIDTH_UM'] = str(args.step_nm/1000)
    else:
        os.environ.pop('RFE_MEEP_SIGMA_WIDTH_UM', None)
    port,pad=(9000,1500) if args.short_vacuum else (12000,3000)
    if pad<2*args.step_nm:
        parser.error('The vacuum margin must span at least two Yee cells.')

    import meep as mp

    args.out.mkdir(parents=True,exist_ok=True)
    common=runpy.run_path(str(ROOT/'tools/check-yee-xy.py'))
    native=runpy.run_path(str(ROOT/'tools/check-rcwa-analytic.py'))['native_outline']
    case_lock=runpy.run_path(str(ROOT/'tools/check-rcwa-pml.py'))['bounded_case_lock']
    fixture=json.loads((ROOT/'examples/RFE_Floquet_Analytic_Normals.optics.json')
                       .read_text('utf-8'))['settings']['volume']['config']
    case=dict(fixture,dx=args.step_nm,pol=args.polarization,r=port,t=port,pad=pad,pml=args.pml_nm)
    if args.decay_periods is not None:
        case['decay']=args.decay_periods
    if args.lossless_control:
        case['objects']=[dict(obj,n=math.sqrt((complex(obj['n'],obj['k'])**2).real),k=0.)
                         for obj in fixture['objects']]
    wavelength=case['lo']
    phase_bins=(0,1,5,25,50,75,100)
    previous=None

    def progress(_,phase,fraction):
        nonlocal previous
        percent=max(p for p in phase_bins if p<=fraction*100)
        if mp.am_master() and previous!=(phase,percent):
            print('Meep',args.step_nm,args.polarization,('reference','sample')[phase],f'{percent}%',flush=True)
            previous=(phase,percent)

    suffix='-short' if args.short_vacuum else ''
    if args.ellipse_vertices!=96:
        suffix+=f'-v{args.ellipse_vertices}'
    if args.lossless_control:
        suffix+='-lossless'
    if args.decay_periods is not None:
        suffix+=f'-decay{args.decay_periods}'
    if args.z_offset_cells:
        suffix+=f'-z{args.z_offset_cells:+g}'
    if args.substrate_flux:
        suffix+='-flux'
    if args.no_yee_smoothing:
        suffix+='-eps0'
    if args.average_conductivity:
        suffix+='-sigma1'
    if args.interface_chunks:
        suffix+='-interfaces'
    if args.memory_probe:
        suffix+='-memory'
    path=args.out/f'meep-{args.step_nm:g}-{args.pml_nm}-{args.stretch:g}{suffix}-{args.polarization}.json'
    with case_lock(path,mp):
        point=native(case,wavelength,common['Scheduler'](args.out),common,progress,
                     memory_budget=args.memory_budget_mib*2**20,fold_reference=True,
                     axial_chunks=args.axial_chunks,interface_chunks=args.interface_chunks,
                     memory_probe=args.memory_probe,pml_stretch=args.stretch,
                     extra_traversal_nm=3*(FULL_PAD-case['pad'])+2*FULL_PORT-case['r']-case['t'],
                     ellipse_vertices=args.ellipse_vertices,
                     write_checkpoint=args.write_checkpoint,resume_checkpoint=args.resume_checkpoint,
                     extend_window=args.extend_window,
                     checkpoint_fraction=args.checkpoint_fraction,z_offset_cells=args.z_offset_cells,
                     flux_planes_nm=(15000,24000,33000) if args.substrate_flux else (),
                     yee_smoothing=not args.no_yee_smoothing,average_conductivity=args.average_conductivity)
        if point is None:
            return
        if args.memory_probe:
            if mp.am_master():
                common['solver']._save(path,point)
            mp.all_wait()
            return
        from floquet import shift_vacuum_ports

        measured=point['planes_nm']
        canonical=[-FULL_PORT,case['depth']+FULL_PORT]
        offset_nm = args.z_offset_cells*case['dx']
        point['orders']=shift_vacuum_ports(point['orders'],common['volume'].direction(case,wavelength),
            case['px'],case['py'],wavelength,case['dx'],point['courant'],
            measured[0]-canonical[0]-offset_nm,canonical[1]-measured[1]+offset_nm)
        point.update(planes_nm=canonical,measured_planes_nm=measured,
                     ellipse_vertices=args.ellipse_vertices,decay_periods=case['decay'],
                     z_offset_cells=args.z_offset_cells,
                     yee_smoothing=not args.no_yee_smoothing,conductivity_averaging=args.average_conductivity,
                     axial_nm=dict(r=case['r'],t=case['t'],pad=case['pad'],pml=case['pml'],stretch=args.stretch))
        if mp.am_master():
            common['solver']._save(path,dict(fixture=fixture,step_nm=args.step_nm,
                                           lossless_control=args.lossless_control,**{args.polarization:point}))
        mp.all_wait()


if __name__=='__main__':
    main()
