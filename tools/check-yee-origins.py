"""Reproduce the Floquet grid-registration diagnostic against RCWA."""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import runpy
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'app'))
from capacity import Scheduler
import floquet
import studies
import volume

COMMON = runpy.run_path(str(ROOT/'tools/check-yee-xy.py'))
ADMIT = runpy.run_path(str(ROOT/'tools/check-film-meep.py'))['admit']
FILM = ROOT/'docs/validation/meep-01875-film-control.json'
GRATING = ROOT/'examples/RFE_Floquet_Analytic_Normals.optics.json'


def load_fixture(name):
    if name == 'film':
        return json.loads(FILM.read_text('utf-8'))['fixture']
    original = json.loads(GRATING.read_text('utf-8'))['settings']['volume']['config']
    # Keep one physical frequency and one angle. The shorter vacuum is part
    # of this coarse benchmark, with the same planes used by the RCWA reference.
    return dict(original, axes=[], r=12000, t=12000, pad=6000, pml=24000)


def compare(config, scheduler, reference, axis, loss_device, quiet, reuse, wait):
    w = config['lo']
    opts = dict(kind='floquet', I=1000, yee_smoothing=True, yee_origin_axis=axis)
    if loss_device is not None:
        opts['loss_gpu'] = loss_device
    else:
        opts['floquet_spectra_only'] = True
    config = dict(config, lab=opts)
    previous = None

    def progress(pct, label, *_):
        nonlocal previous
        step = int(pct/10)
        if not quiet and step != previous:
            print(f'  {pct:.1f}% {label}', flush=True)
            previous = step

    @contextmanager
    def reserved():
        from capacity import estimate
        spec=dict(wavelengths=[w])
        need=estimate('volume',dict(project=spec,options=config))
        _,ticket=ADMIT(lambda:scheduler.check(need,True),wait)
        try:
            yield spec
        finally:
            scheduler.release(ticket)
    with reserved() as spec:
        start = time.perf_counter()
        result = volume.solve(spec,config,progress,reuse_origin_reference=reuse)
        elapsed = time.perf_counter()-start
    point, = result['analysis']['spectra']
    if not all(abs(x-y)<1e-8 for x,y in zip(reference['planes_nm'],point['planes_nm'],strict=True)):
        raise ValueError('Meep and RCWA do not use the same phase planes.')
    scores = COMMON['scores'](point, reference, config['pol'])
    data = point['origin_sensitivity']
    offset_values = result['analysis']['yee_origins']['offsets']
    ref_a = reference['row']['A']
    absorption = [point['row']['A'],*(v['power'][2] for v in data['variants'])]
    if not all(math.isfinite(x) for x in absorption):
        raise ArithmeticError('Non-finite flux in a shifted run.')
    print(f"{config['pol']} {config['dx']:g} nm · Meep−RCWA A {100*scores['delta_A']:+.6g} pp · "
          f"registration span {100*data['a_span']:.6g} pp · max |ΔS| {data['max_delta']:.6g} · "
          f"{elapsed:.2f} s", flush=True)
    return dict(step_nm=config['dx'], pol=config['pol'], reference_A=ref_a,
                offsets=offset_values, A=absorption, errors_A=[x-ref_a for x in absorption],
                scores=scores, point=point, elapsed_seconds=elapsed, warnings=result['warnings'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', choices=('film','grating'), default='film')
    parser.add_argument('--steps', nargs='+', type=float)
    parser.add_argument('--pol', nargs='+', choices=('s','p'), default=['s','p'])
    parser.add_argument('--axis', choices=('x','y','z'), default='z')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gpu', type=int, help='OpenCL FP64 adapter for RCWA coefficients')
    parser.add_argument('--loss-device', type=int, help='Also calculate the first volume loss map on this adapter')
    parser.add_argument('--wait', type=int, default=0, help='Seconds to wait for each resource reservation')
    parser.add_argument('--quiet', action='store_true')
    parser.add_argument('--cold-reference', action='store_true', help='recompute the empty cell for every shift')
    args = parser.parse_args()
    if args.steps is None:
        args.steps = [375.,187.5,93.75] if args.fixture=='film' else [3000.,1500.]
    args.out.mkdir(exist_ok=True, parents=True)
    scheduler = Scheduler(args.out)
    fixture = load_fixture(args.fixture)
    import meep
    report = dict(fixture=fixture, axis=args.axis, meep=meep.__version__,
                  precision='FP32' if meep.is_single_precision() else 'FP64',
                  gpu_adapter=args.gpu, loss_device=args.loss_device, reuse_reference=not args.cold_reference,
                  complete=False, references={}, runs=[])
    output = args.out/'registrations.json'
    if output.exists():
        parser.error('Choose an output directory without a previous registrations.json.')
    for pol in args.pol:
        base = dict(fixture, dx=args.steps[0], pol=pol)
        if args.fixture=='film':
            # Use two lateral cells pairs per direction. Incident tangential k
            # remains the same. Physical periods shrink in the homogeneous control.
            span = 1500.
            source, = fixture['objects']
            base.update(px=span, py=span, objects=[dict(source,a=span,b=span)])
        ref = ADMIT(lambda: COMMON['rcwa'](base,base['lo'],0 if args.fixture=='film' else 7,
                    scheduler,args.gpu,method='direct' if args.fixture=='film' else 'analytic',
                    geometry='analytic'),args.wait)
        report['references'][pol] = ref
        for dx in args.steps:
            step = dict(base, dx=dx)
            report['runs'].append(compare(step,scheduler,ref,args.axis,args.loss_device,args.quiet,
                                          not args.cold_reference,args.wait))
            studies.write(output,report)
    report['complete'] = True
    studies.write(output,report)


if __name__ == '__main__':
    main()
