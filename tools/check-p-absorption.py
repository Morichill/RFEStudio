"""Localize the p-polarized absorption difference by flux and Yee registration."""
import argparse
import json
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/'docs/validation/meep-tail66-01875.json'
PLANES_NM = (15000, 24000, 33000)
REGIONS = ('front_to_15', '15_to_24', '24_to_33', '33_to_exit')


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


def power_regions(row, internal):
    if tuple(z for z,_ in internal) != PLANES_NM:
        raise ValueError('The power split requires planes at 15, 24 and 33 µm.')
    flux = [1-row['R'], *(value for _,value in internal), row['T']]
    return dict(zip(REGIONS, (a-b for a,b in zip(flux,flux[1:]))))


def diagnose(args, common):
    archive = load(ARCHIVE)
    fixture = archive['fixture']
    rcwa = {}
    for path in args.rcwa:
        state = load(path)
        if state['fixture'] != fixture or state['half_order'] in rcwa:
            raise ValueError(f'Incompatible or duplicate RCWA point in {path}.')
        point = state['p']
        rcwa[state['half_order']] = dict(point=point, losses=power_regions(point['row'],point['row']['internal_flux']))
    if set(rcwa) != {19,20,21}:
        raise ValueError('All three harmonic bases are required.')
    gold = rcwa[21]
    score = common['scores'](gold['point'],archive['rcwa']['p'],'p')
    if score['complex_error'] > 1.e-9 or abs(score['delta_A']) > 1.e-9:
        raise ValueError('The layer diagnostic changed the 1849-harmonic scattering solution.')

    alignments = {}
    for path in args.meep:
        state = load(path)
        point = state['p']
        offset = point['z_offset_cells']
        if (state['fixture'] != fixture or state['step_nm'] != 250 or point['decay_periods'] != 66
                or offset in alignments or point['axial_nm'] != archive['meep_66']['p']['axial_nm']):
            raise ValueError(f'Incompatible p alignment point in {path}.')
        losses = power_regions(point['row'],point['internal_flux'])
        difference = {name: losses[name]-gold['losses'][name] for name in REGIONS}
        alignments[offset] = dict(point=point, losses=losses, excess_by_region=difference,
                                  excess_A=point['row']['A']-gold['point']['row']['A'])
        print(offset, f'Meep excess A = {100*alignments[offset]["excess_A"]:+.6f} pp',
              {name: 100*value for name,value in difference.items()}, flush=True)
    if set(alignments) != {-.25,0.,.25}:
        raise ValueError('All three Yee registrations are required.')
    film_data, vacuum_data = load(args.film), load(args.vacuum)
    if (len(film_data['cases']) != 6 or vacuum_data['fixture'] != fixture or vacuum_data['step_nm'] != 187.5
            or set(vacuum_data['cases']) != {'s/66','s/88','p/66','p/88'}):
        raise ValueError('Unexpected slab or vacuum cases.')
    report = dict(fixture=fixture, flux_planes_nm=PLANES_NM, rcwa=rcwa, alignment=alignments,
                  film=film_data, vacuum=vacuum_data)
    common['solver']._save(args.out/'p-absorption.json', report)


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
    report = commands.add_parser('report')
    report.add_argument('--out', type=Path, required=True)
    report.add_argument('--rcwa',type=Path,nargs=3,required=True)
    report.add_argument('--meep',type=Path,nargs=3,required=True)
    report.add_argument('--film',type=Path,required=True)
    report.add_argument('--vacuum',type=Path,required=True)
    args = parser.parse_args()
    if args.stage in ('film','vacuum') and args.memory_mib<=0:
        parser.error('A positive memory budget is required.')
    args.out.mkdir(parents=True, exist_ok=True)
    common = runpy.run_path(str(ROOT/'tools/check-yee-xy.py'))
    action = {'rcwa':rcwa_reference,'film':film,'vacuum':vacuum,'report':diagnose}[args.stage]
    action(args, common)


if __name__ == '__main__':
    main()
