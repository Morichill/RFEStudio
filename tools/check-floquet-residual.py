"""Separate boundary, projector and contour errors in order (-1, 0)."""
import argparse
import cmath
import json
import math
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'docs/validation/meep-01875.json'
POLARIZATIONS = ('s', 'p')
ORDER = (-1, 0)
CHANNELS = ('Rs', 'Rp', 'Ts', 'Tp')
WORST_CHANNEL = {'s': 'Tp', 'p': 'Rp'}


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def order_amplitudes(point, order=ORDER):
    row, = (row for row in point['orders'] if tuple(row[:2]) == order)
    return dict(zip(CHANNELS, (complex(*row[i:i+2]) for i in range(6, 14, 2))))


def channel_change(value, reference):
    phase = cmath.phase(value * reference.conjugate())
    radius = abs(value) - abs(reference)
    return dict(value=[value.real, value.imag], reference=[reference.real, reference.imag],
                delta=[(value-reference).real, (value-reference).imag],
                absolute=abs(value-reference), delta_modulus=radius,
                delta_phase_deg=math.degrees(phase) if value and reference else None,
                radial=abs(radius * math.cos(phase/2)),
                angular=(abs(value)+abs(reference))*abs(math.sin(phase/2)))


def comparison(current, reference, pol, score):
    a, b = order_amplitudes(current), order_amplitudes(reference)
    return dict(**score(current, reference, pol),
                order={key: channel_change(a[key], b[key]) for key in CHANNELS})


def solve(args, common, archive):
    fixture = archive['fixture']
    config = dict(fixture, dx=args.cad_nm)
    if args.lossless_control:
        config['objects'] = [dict(obj, n=math.sqrt((complex(obj['n'], obj['k'])**2).real), k=0.)
                             for obj in fixture['objects']]
    args.out.mkdir(parents=True, exist_ok=True)
    save = common['solver']._save
    scheduler = common['Scheduler'](args.out)
    suffix = '-lossless' if args.lossless_control else ''
    path = args.out / f'rcwa-{args.cad_nm}-x{args.refinement}-o{args.half_order}{suffix}.json'
    metadata = dict(fixture=fixture, cad_nm=args.cad_nm, refinement=args.refinement,
                    half_order=args.half_order)
    state = load(path) if path.is_file() else dict(metadata)
    if any(state[key] != value for key, value in metadata.items()):
        raise ValueError(f'Incompatible cached point in {path}.')
    if args.lossless_control:
        state['lossless_control'] = True
    for pol in POLARIZATIONS:
        if pol not in state:
            point = common['rcwa'](dict(config, pol=pol), config['lo'], args.half_order, scheduler,
                                   method='analytic', geometry='analytic', refinement=args.refinement)
            if point['geometry'] != 'analytic' or point['projector_refinement'] != args.refinement:
                raise ValueError('The analytical RCWA refinement was not used.')
            state[pol] = point
            save(path, state)
        print(f'RCWA {args.cad_nm} nm ×{args.refinement}, {pol}: A={state[pol]["row"]["A"]:.9f}', flush=True)


def film_control(args, common):
    fixture = load(ROOT / 'docs/validation/meep-01875-film-control.json')['fixture']
    native = runpy.run_path(str(ROOT / 'tools/check-rcwa-analytic.py'))['native_outline']
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / 'film.json'
    save = common['solver']._save
    scheduler = common['Scheduler'](args.out)
    state = load(path) if path.is_file() else dict(fixture=fixture, cases={})
    if state['fixture'] != fixture:
        raise ValueError(f'Incompatible cached film in {path}.')
    slab, = fixture['objects']
    epsilon_real = (complex(slab['n'], slab['k'])**2).real
    for material, obj in (('lossy', slab), ('lossless', dict(slab, n=math.sqrt(epsilon_real), k=0.))):
        for pol in POLARIZATIONS:
            config = dict(fixture, objects=[obj], pol=pol)
            w = config['lo']
            reference = common['rcwa'](config, w, 0, scheduler, geometry='analytic')
            for smooth in (True, False):
                key = f'{material}/{pol}/{int(smooth)}'
                if key not in state['cases']:
                    point = native(config, w, scheduler, common, memory_budget=args.memory_mib*2**20,
                                   fold_reference=True, yee_smoothing=smooth)
                    order = (0, 0)
                    a, b = order_amplitudes(point, order), order_amplitudes(reference, order)
                    state['cases'][key] = dict(meep=point, rcwa=reference, **common['scores'](point, reference, pol),
                                               order={channel: channel_change(a[channel], b[channel])
                                                      for channel in CHANNELS})
                    save(path, state)
                print(key, state['cases'][key]['complex_error'], flush=True)


def meep_pair(paths, fixture, step, *, lossless=False):
    pair = {}
    for path in paths:
        state = load(path)
        if (state['fixture'] != fixture or state['step_nm'] != step
                or bool(state.get('lossless_control', False)) != lossless):
            raise ValueError(f'Incompatible Meep case in {path}.')
        pol, = (pol for pol in POLARIZATIONS if pol in state)
        if pol in pair:
            raise ValueError(f'Duplicate Meep case for {pol}.')
        pair[pol] = state[pol]
    if set(pair) != set(POLARIZATIONS):
        raise ValueError('Both polarizations are required for each Meep control.')
    return pair


def assemble(args, common, archive):
    score = common['scores']
    fixture = archive['fixture']
    counts = ('1500/x4/21', '1500/x8/21', '750/x4/21', '750/x8/21')
    rcwa = {}
    for path in args.rcwa:
        state = load(path)
        key = f'{state["cad_nm"]}/x{state["refinement"]}/{state["half_order"]}'
        if state['fixture'] != fixture or state.get('lossless_control') or key in rcwa:
            raise ValueError(f'Duplicate RCWA case or incompatible fixture in {path}.')
        rcwa[key] = {pol: state[pol] for pol in POLARIZATIONS}
    if set(rcwa) != set(counts):
        raise ValueError(f'Expected the four RCWA cases {counts}.')
    baseline = {pol: archive['rcwa'][f'{pol}/analytic/1849'] for pol in POLARIZATIONS}
    rcwa['1500/x2/21'] = baseline
    pml = meep_pair(args.meep, fixture, 187.5)
    original = {pol: archive['meep'][f'187.5/single/{pol}'] for pol in POLARIZATIONS}
    ellipses = meep_pair(args.ellipse, fixture, 250)
    tails = meep_pair(args.tail, fixture, 250)
    lossless_meep = meep_pair(args.lossless_meep, fixture, 250, lossless=True)
    lossless_state = load(args.lossless_rcwa)
    if (lossless_state['fixture'] != fixture or not lossless_state.get('lossless_control')
            or (lossless_state['cad_nm'], lossless_state['refinement'], lossless_state['half_order']) != (750, 8, 21)):
        raise ValueError('Incompatible lossless RCWA reference.')
    lossless_rcwa = {pol: lossless_state[pol] for pol in POLARIZATIONS}
    changes = {}
    lossless_checks = {}
    for pol in POLARIZATIONS:
        old, new = original[pol], pml[pol]
        if (new['precision'] != old['precision'] or new['courant'] != old['courant']
                or new['measured_planes_nm'] != old['measured_planes_nm']
                or new['planes_nm'] != old['planes_nm']
                or new['axial_nm'] != dict(old['axial_nm'], pml=12000, stretch=5.25)):
            raise ValueError(f'Incompatible Meep PML parameters for {pol}.')
        coarse = archive['axial_controls']['points'][f'250/9000/7/{pol}']
        ellipse = ellipses[pol]
        for control, vertices in ((ellipse, 192), (lossless_meep[pol], 96)):
            if (control['ellipse_vertices'] != vertices or control['axial_nm'] != coarse['axial_nm']
                    or control['planes_nm'] != coarse['planes_nm'] or control['courant'] != coarse['courant']
                    or control['precision'] != coarse['precision']):
                raise ValueError(f'Incompatible Meep shape or lossless parameters for {pol}.')
        tail = tails[pol]
        if (tail['decay_periods'] != 66 or tail['ellipse_vertices'] != 96
                or any(tail[key] != coarse[key] for key in ('axial_nm', 'planes_nm', 'measured_planes_nm',
                                                            'courant', 'precision'))):
            raise ValueError(f'Incompatible Meep time window for {pol}.')
        comparisons = {
            'PML 9 to 12 µm': comparison(new, old, pol, score),
            'projector 375 nm': comparison(rcwa['1500/x4/21'][pol], baseline[pol], pol, score),
            'projector 187.5 nm': comparison(rcwa['1500/x8/21'][pol], rcwa['1500/x4/21'][pol], pol, score),
            'contour 1500 to 750 nm': comparison(rcwa['750/x4/21'][pol], rcwa['1500/x8/21'][pol], pol, score),
            'projector 93.75 nm': comparison(rcwa['750/x8/21'][pol], rcwa['750/x4/21'][pol], pol, score),
            'basis 1681 to 1849': comparison(baseline[pol], archive['rcwa'][f'{pol}/analytic/1681'], pol, score),
            'Yee 250 to 187.5 nm': comparison(old, coarse, pol, score),
            'ellipse 96 to 192 vertices on 250 nm': comparison(ellipse, coarse, pol, score),
            'decay 22 to 66 periods on 250 nm': comparison(tail, coarse, pol, score),
            'previous gap': comparison(baseline[pol], old, pol, score),
            'new gap': comparison(rcwa['750/x8/21'][pol], new, pol, score),
            'lossy gap on 250 nm': comparison(rcwa['750/x8/21'][pol], coarse, pol, score),
            'long-window gap on 250 nm': comparison(rcwa['750/x8/21'][pol], tail, pol, score),
        }
        lossless_checks[pol] = dict(absorption_residual=lossless_meep[pol]['row']['A'],
                                    within_power_tolerance=abs(lossless_meep[pol]['row']['A']) <= .001,
                                    measured=comparison(lossless_rcwa[pol], lossless_meep[pol], pol, score))
        changes[pol] = comparisons
        for label, item in comparisons.items():
            channel = item['order'][WORST_CHANNEL[pol]]
            print(pol, label, f'A: {100*item["delta_A"]:+.6f} pp, D_S: {item["complex_error"]:.6g}', channel)
    gpu = {}
    for path in args.gpu:
        state = load(path)
        key = str(state['geometry_nm'])
        if state['fixture'] != fixture or key in gpu:
            raise ValueError(f'Incompatible OpenCL fixture or duplicate spacing in {path}.')
        gpu[key] = {field: value for field, value in state.items() if field != 'fixture'}
    if set(gpu) != {'750', '1500'} or any('projector_x8_gpu_error' not in state['bases']['1849']
                                        for state in gpu.values()):
        raise ValueError('Both ×8 OpenCL projector checks are required.')
    film = load(args.film)
    if len(film['cases']) != 8:
        raise ValueError('All eight film controls are required.')
    report = dict(fixture=fixture, order=ORDER, worst_channel=WORST_CHANNEL, meep=pml, ellipse_control=ellipses,
                  rcwa=rcwa, changes=changes, opencl=gpu, film_control=film, tail_control=tails,
                  lossless=dict(meep=lossless_meep, rcwa=lossless_rcwa, power_check=lossless_checks))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n',
                                         encoding='utf-8', newline='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    rcwa = commands.add_parser('rcwa')
    rcwa.add_argument('--out', type=Path, required=True)
    rcwa.add_argument('--cad-nm', type=int, required=True, choices=(750, 1500))
    rcwa.add_argument('--refinement', type=int, required=True, choices=(2, 4, 8))
    rcwa.add_argument('--half-order', type=int, default=21, choices=(9, 20, 21))
    rcwa.add_argument('--lossless-control', action='store_true')
    film = commands.add_parser('film')
    film.add_argument('--out', type=Path, required=True)
    film.add_argument('--memory-mib', type=int, required=True)
    report = commands.add_parser('report')
    report.add_argument('--out', type=Path, required=True)
    report.add_argument('--rcwa', type=Path, nargs=4, required=True)
    report.add_argument('--meep', type=Path, nargs=2, required=True)
    report.add_argument('--ellipse', type=Path, nargs=2, required=True)
    report.add_argument('--tail', type=Path, nargs=2, required=True)
    report.add_argument('--lossless-meep', type=Path, nargs=2, required=True)
    report.add_argument('--lossless-rcwa', type=Path, required=True)
    report.add_argument('--gpu', type=Path, nargs='+', required=True)
    report.add_argument('--film', type=Path, required=True)
    args = parser.parse_args()
    if args.stage == 'film' and args.memory_mib <= 0:
        parser.error('A positive memory budget is required.')
    common = runpy.run_path(str(ROOT/'tools/check-yee-xy.py'))
    if args.stage == 'film':
        film_control(args, common)
    else:
        action = solve if args.stage == 'rcwa' else assemble
        action(args, common, load(ARCHIVE))


if __name__ == '__main__':
    main()
