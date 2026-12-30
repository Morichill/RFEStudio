"""Localize the p-polarized absorption difference by flux and Yee registration."""
import argparse
import json
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/'docs/validation/meep-tail66-01875.json'
PLANES_NM = (15000, 24000, 33000)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rcwa_reference(args, common):
    fixture = load(ARCHIVE)['fixture']
    config = dict(fixture, dx=750, pol='p')
    point = common['rcwa'](config, config['lo'], args.half_order, common['Scheduler'](args.out),
                           method='analytic', geometry='analytic', refinement=8, internal_flux_nm=PLANES_NM)
    common['solver']._save(args.out/f'rcwa-p-{args.half_order}.json',
                           dict(fixture=fixture, half_order=args.half_order, p=point))


def film(args, common):
    fixture = load(ROOT/'docs/validation/meep-01875-film-control.json')['fixture']
    config = dict(fixture, pol='p')
    scheduler = common['Scheduler'](args.out)
    scorer = common['scores']
    native = runpy.run_path(str(ROOT/'tools/check-rcwa-analytic.py'))['native_outline']
    reference = common['rcwa'](config, config['lo'], 0, scheduler, geometry='analytic')
    path = args.out/'film-registration.json'
    state = load(path) if path.is_file() else dict(fixture=fixture, rcwa=reference, cases={})
    for step in (187.5, 93.75):
        for offset in (-.25,0.,.25):
            key = f'{step:g}/{offset:+g}'
            if key not in state['cases']:
                point = native(dict(config, dx=step), config['lo'], scheduler, common,
                               memory_budget=args.memory_mib*2**20, fold_reference=True,
                               z_offset_cells=offset, flux_planes_nm=(6000,12000,18000))
                state['cases'][key] = dict(meep=point, delta_A=scorer(point, reference, 'p')['delta_A'])
                common['solver']._save(path, state)
            print(key, state['cases'][key]['delta_A'], flush=True)


def vacuum(args, common):
    fixture = load(ARCHIVE)['fixture']
    native = runpy.run_path(str(ROOT/'tools/check-rcwa-analytic.py'))['native_outline']
    scheduler = common['Scheduler'](args.out)
    state = dict(fixture=fixture, step_nm=187.5, cases={})
    for pol in ('s','p'):
        for periods in (66,88):
            config = dict(fixture, dx=187.5, pol=pol, decay=periods, r=9000, t=9000, pad=1500, pml=9000)
            point = native(config, config['lo'], scheduler, common, memory_budget=args.memory_mib*2**20,
                           fold_reference=True, pml_stretch=7., extra_traversal_nm=85500, reference_only=True)
            state['cases'][f'{pol}/{periods}'] = point
    common['solver']._save(args.out/'vacuum-flux.json', state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    rcwa = commands.add_parser('rcwa')
    rcwa.add_argument('--out', type=Path, required=True)
    rcwa.add_argument('--half-order', type=int, choices=(19,20,21), default=21)
    for name in ('film','vacuum'):
        control = commands.add_parser(name)
        control.add_argument('--out', type=Path, required=True)
        control.add_argument('--memory-mib', type=int, required=True)
    args = parser.parse_args()
    if args.stage in ('film','vacuum') and args.memory_mib<=0:
        parser.error('A positive memory budget is required.')
    args.out.mkdir(parents=True, exist_ok=True)
    common = runpy.run_path(str(ROOT/'tools/check-yee-xy.py'))
    action = {'rcwa':rcwa_reference,'film':film,'vacuum':vacuum}[args.stage]
    action(args, common)


if __name__ == '__main__':
    main()
