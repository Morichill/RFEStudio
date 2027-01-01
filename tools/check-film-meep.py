"""Check complex Meep diffraction orders against the two-port film spectrum."""
import argparse
import json
import math
from pathlib import Path
import runpy
import time

TOOLS = Path(__file__).resolve().parent
STANDARD = runpy.run_path(str(TOOLS / 'check-film-standard.py'))
MEEP = runpy.run_path(str(TOOLS / 'check-yee-xy.py'))['meep']
from capacity import Blocked, Scheduler
import studies

STEPS = (2000, 1000, 500, 250)
WAVES = (60_000, 80_000, 96_000, 120_000)
METRICS = ('error_S11', 'error_S21', 'error_A')


def references(scheduler, gpu):
    fixture = STANDARD['FIXTURE']
    options = dict(filename=fixture.name, text=fixture.read_text(encoding='ascii'), gpu=gpu)
    with STANDARD['reserve'](scheduler, 'rf_network', options=options):
        rf = studies.run('rf_network', {}, options, lambda *_: None)
    reference = {}
    for row in rf['rows']:
        sample = dict(zip(rf['columns'], row, strict=True))
        wavelength = STANDARD['C_NM_S'] / sample['frequency_Hz']
        if round(wavelength) in WAVES:
            if abs(wavelength - round(wavelength)) > 1e-8:
                raise ValueError(f'Off-grid Touchstone frequency for {wavelength} nm')
            reference[round(wavelength)] = sample
    if set(reference) != set(WAVES):
        raise ValueError('Missing Touchstone frequencies for the film check')
    return reference


def calculate(scheduler, config, dx, wavelength, reference, gpu, full=False):
    # A homogeneous slab under normal incidence has constant transverse fields.
    # Retain enough cells to use the exact same 3D Bloch solver and monitors.
    film, = config['objects']
    if (film['shape'] != 'box' or config['px'] != config['py'] or
            (film['a'], film['b']) != (config['px'], config['py']) or
            any(film[k] for k in ('x', 'y', 'rx', 'ry', 'rz')) or
            config['theta'] or config['fixed'] or config['pol'] != 's'):
        raise ValueError('Lateral reduction requires a homogeneous film at normal incidence')
    width = config['px'] if full else 4*dx
    case = dict(config, dx=dx, px=width, py=width, objects=[dict(film, a=width, b=width)])
    point = MEEP(case, wavelength, (0., 0., 0.), True, scheduler, gpu)
    order, = point['orders']
    planes = [-STANDARD['GAP'], STANDARD['DEPTH'] + STANDARD['GAP']]
    if tuple(order[:2]) != (0, 0) or any(
            abs(pos - plane) > 1e-7 for pos, plane in zip(point['planes_nm'], planes, strict=True)):
        raise ValueError('Unexpected order or port positions')
    r, t = STANDARD['instrument'](order, wavelength)
    target_r = complex(reference['S11_re'], reference['S11_im'])
    target_t = complex(reference['S21_re'], reference['S21_im'])
    point.update(step_nm=dx, width_nm=width, wavelength_nm=wavelength,
                 S11=[r.real, r.imag], S21=[t.real, t.imag],
                 error_S11=abs(r-target_r), error_S21=abs(t-target_t),
                 error_A=abs(point['row']['A']-reference['unobserved_power']))
    return point


def admit(run, timeout):
    deadline = time.monotonic() + timeout
    status = 0.
    while True:
        try:
            return run()
        except Blocked as exc:
            if time.monotonic() >= deadline or exc.report['need']['limits']:
                raise
            if time.monotonic() >= status:
                print(exc, flush=True)
                status = time.monotonic() + 30
            time.sleep(min(5., max(0., deadline-time.monotonic())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=STANDARD['ROOT'] / 'out/film-standard/meep')
    parser.add_argument('--gpu', type=int, help='OpenCL FP64 device for RF powers and Meep loss maps')
    parser.add_argument('--wait', type=int, default=0, help='Seconds to wait for RAM/disk per point')
    parser.add_argument('--resume', action='store_true', help='Reuse compatible points from --out')
    parser.add_argument('--finest', type=int, choices=STEPS[1:], default=500,
                        help='Finest Yee step in nm')
    parser.add_argument('--wavelength-nm', nargs='+', type=int, choices=WAVES, default=WAVES,
                        help='Subset of the four check wavelengths in nm')
    args = parser.parse_args()
    waves = sorted(set(args.wavelength_nm))
    args.out.mkdir(parents=True, exist_ok=True)
    scheduler = Scheduler(args.out)
    config = json.loads(STANDARD['MODEL'].read_text(encoding='utf-8'))['settings']['volume']['config']
    reference = admit(lambda: references(scheduler, args.gpu), args.wait)
    import meep as mp
    settings = dict(meep=mp.__version__, precision='FP32' if mp.is_single_precision() else 'FP64',
                    gpu=args.gpu, wavelengths_nm=waves, config=config,
                    reference=[reference[w] for w in WAVES])
    summary = dict(**settings, steps=[], points=[], complete=False)
    output = args.out / 'convergence.json'
    saved = {}
    full = None
    if args.resume and output.exists():
        previous = json.loads(output.read_text(encoding='utf-8'))
        if any(previous.get(k) != v for k, v in settings.items()):
            parser.error('Saved Meep series uses a different model, instrument, device or precision')
        summary['points'] = previous['points']
        saved = {(p['step_nm'], p['wavelength_nm']): p for p in summary['points']}
        if any(dx < args.finest for dx, _ in saved):
            parser.error('Use the saved finest grid or a finer grid with --resume')
        full = previous.get('full_cell')
    for dx in STEPS:
        if dx < args.finest:
            break
        points = []
        for wavelength in waves:
            start = time.perf_counter()
            point = saved.get((dx, wavelength))
            if point is None:
                point = admit(lambda: calculate(scheduler, config, dx, wavelength,
                                                reference[wavelength], args.gpu), args.wait)
                summary['points'].append(point)
                studies.write(output, summary)
            points.append(point)
            print(f"{dx:4} nm, {wavelength:6} nm, |ΔS11| {point['error_S11']:.6g}, "
                  f"|ΔS21| {point['error_S21']:.6g}, |ΔA| {point['error_A']:.6g}, "
                  f"{time.perf_counter()-start:.1f} s", flush=True)
        if dx == STEPS[0]:
            if full is None:
                full = admit(lambda: calculate(scheduler, config, dx, waves[0], reference[waves[0]],
                                               args.gpu, full=True), args.wait)
            summary['full_cell'] = full
            error = max(abs(complex(*points[0][name])-complex(*full[name])) for name in ('S11', 'S21'))
            summary['reduction_error'] = max(error, abs(points[0]['row']['A']-full['row']['A']))
            if summary['reduction_error'] > (1e-5 if mp.is_single_precision() else 1e-10):
                raise AssertionError('The reduced lateral cell changed the solution')
        errors = {key: max(p[key] for p in points) for key in METRICS}
        summary['steps'].append(dict(step_nm=dx, **errors))
        studies.write(output, summary)
    for coarse, fine in zip(summary['steps'], summary['steps'][1:]):
        for key in METRICS:
            if not (math.isfinite(fine[key]) and fine[key] < coarse[key]):
                raise AssertionError(f'No convergence for {key} at {fine["step_nm"]} nm')
    summary['complete'] = True
    studies.write(output, summary)
    print(json.dumps(summary['steps'], indent=2))


if __name__ == '__main__':
    main()
