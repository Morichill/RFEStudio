"""Compare independent permittivity and conductivity averaging for p incidence."""
import argparse
import json
import math
import os
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[1]
MODES = {'raw': (False, False), 'epsilon': (True, False),
         'sigma': (False, True), 'both': (True, True)}


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def film(args, common):
    archive = load(ROOT/'docs/validation/meep-01875-film-control.json')
    fixture = archive['fixture']
    config = dict(fixture, dx=187.5, pol='p')
    epsilon, sigma = MODES[args.mode]
    if sigma:
        os.environ['RFE_MEEP_SIGMA_WIDTH_UM'] = '0.1875'
    else:
        os.environ.pop('RFE_MEEP_SIGMA_WIDTH_UM', None)
    scheduler = common['Scheduler'](args.out)
    native = runpy.run_path(str(ROOT/'tools/check-rcwa-analytic.py'))['native_outline']
    reference = common['rcwa'](config, config['lo'], 0, scheduler, geometry='analytic')
    options = dict(memory_budget=args.memory_mib*2**20, fold_reference=True,
                   yee_smoothing=epsilon, average_conductivity=sigma)
    cases = {}
    for offset in (-.25, 0., .25):
        point = native(config, config['lo'], scheduler, common, z_offset_cells=offset, **options)
        cases[str(offset)] = dict(meep=point, excess_A=point['row']['A']-reference['row']['A'])
        print(args.mode, offset, cases[str(offset)]['excess_A']*100, flush=True)
    slab, = config['objects']
    real_eps = (complex(slab['n'],slab['k'])**2).real
    clear = dict(config, objects=[dict(slab, n=math.sqrt(real_eps), k=0.)])
    lossless = native(clear, clear['lo'], scheduler, common, **options)
    if abs(lossless['row']['A']) >= 1.e-4:
        raise ValueError(f'The lossless film failed power conservation in {args.mode}.')
    common['solver']._save(args.out/f'film-{args.mode}.json', dict(fixture=fixture, mode=args.mode,
                           step_nm=187.5, cases=cases, rcwa=reference, lossless=lossless))


def report(args, common):
    prior = load(ROOT/'docs/validation/meep-tail66-01875.json')
    fixture = prior['fixture']
    baseline = prior['meep_66']['p']
    reference = prior['rcwa']['p']
    points = {'epsilon': baseline}
    for path in args.fine:
        state = load(path)
        point = state['p']
        bits = point['yee_smoothing'], point['conductivity_averaging']
        mode, = (name for name, value in MODES.items() if bits == value)
        keys = ('axial_nm','planes_nm','measured_planes_nm','courant','partition','precision','reference','ranks')
        if (state['fixture'] != fixture or state['step_nm'] != 187.5 or mode in points
                or point['decay_periods'] != 66 or point['ellipse_vertices'] != 96 or point['z_offset_cells'] != 0
                or len(point['checkpoint']['segments']) != 2 or any(point[key] != baseline[key] for key in keys)):
            raise ValueError(f'Incompatible fine-grid result in {path}.')
        points[mode] = point
    if set(points) != set(MODES):
        raise ValueError('The comparison requires all four averaging combinations.')
    scans = {}
    for path in args.film:
        item = load(path)
        if item['step_nm'] != 187.5 or item['mode'] in scans or len(item['cases']) != 3:
            raise ValueError(f'Incompatible film control in {path}.')
        scans[item['mode']] = item
    if set(scans) != set(MODES):
        raise ValueError('The film control requires all four averaging combinations.')
    score = common['scores']
    control = {}
    for path in args.control:
        point = load(path)['p']
        mode, = (name for name, value in MODES.items()
                 if value == (point['yee_smoothing'], point['conductivity_averaging']))
        stage = 'split' if 'checkpoint' in point else 'uninterrupted'
        if stage in control.setdefault(mode, {}):
            raise ValueError(f'Duplicate {stage} control for {mode}.')
        control[mode][stage] = point
    if set(control) != set(MODES)-{'epsilon'}:
        raise ValueError('Missing a checkpoint-control pair.')
    for mode, pair in control.items():
        parity = score(pair['split'], pair['uninterrupted'], 'p')
        if parity['complex_error'] >= 1.e-7 or abs(parity['delta_A']) >= 1.e-7:
            raise ValueError(f'Checkpoint continuity tolerance exceeded for {mode}.')
        pair['difference'] = parity
    gpu = load(args.gpu)
    if gpu['fixture'] != fixture or gpu['geometry_nm'] != 750 or gpu['bases']['1849']['projector_x8_gpu_error'] >= 1.e-10:
        raise ValueError('The OpenCL check must cover RCWA at CAD 750 nm, ×8 and 1849 harmonics.')
    metrics = {mode: score(point, reference, 'p') for mode,point in points.items()}
    a = {mode: item['A'] for mode,item in metrics.items()}
    effects = dict(epsilon_without_sigma=a['epsilon']-a['raw'], epsilon_with_sigma=a['both']-a['sigma'],
                   sigma_without_epsilon=a['sigma']-a['raw'], sigma_with_epsilon=a['both']-a['epsilon'],
                   interaction=(a['both']-a['sigma'])-(a['epsilon']-a['raw']))
    for mode,item in metrics.items():
        print(mode, f'A={100*item["A"]:.8f}%; Meep minus RCWA={100*item["delta_A"]:+.8f} pp')
    for name,value in effects.items():
        print(name, f'{100*value:+.8f} pp')
    archive = dict(fixture=fixture, step_nm=187.5, decay_periods=66, meep=points,
                   rcwa=reference, metrics=metrics, absorption_effects=effects,
                   film=scans, restart_control=control,
                   opencl={key: val for key,val in gpu.items() if key != 'fixture'})
    with (args.out/'report.json').open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(archive, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    slab = commands.add_parser('film')
    slab.add_argument('--out', type=Path, required=True)
    slab.add_argument('--memory-mib', type=int, required=True)
    slab.add_argument('--mode', choices=MODES, required=True)
    combined = commands.add_parser('report')
    combined.add_argument('--out', type=Path, required=True)
    combined.add_argument('--fine', type=Path, nargs=3, required=True)
    combined.add_argument('--film', type=Path, nargs=4, required=True)
    combined.add_argument('--control', type=Path, nargs=6, required=True)
    combined.add_argument('--gpu', type=Path, required=True)
    args = parser.parse_args()
    if args.stage=='film' and args.memory_mib<=0:
        parser.error('A positive memory budget is required.')
    args.out.mkdir(parents=True, exist_ok=True)
    common = runpy.run_path(str(ROOT/'tools/check-yee-xy.py'))
    (film if args.stage=='film' else report)(args, common)


if __name__ == '__main__':
    main()
