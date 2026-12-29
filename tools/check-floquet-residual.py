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
    args.out.mkdir(parents=True, exist_ok=True)
    save = common['solver']._save
    scheduler = common['Scheduler'](args.out)
    path = args.out / f'rcwa-{args.cad_nm}-x{args.refinement}-o{args.half_order}.json'
    metadata = dict(fixture=fixture, cad_nm=args.cad_nm, refinement=args.refinement,
                    half_order=args.half_order)
    state = load(path) if path.is_file() else dict(metadata)
    if any(state[key] != value for key, value in metadata.items()):
        raise ValueError(f'Incompatible cached point in {path}.')
    for pol in POLARIZATIONS:
        if pol not in state:
            point = common['rcwa'](dict(config, pol=pol), config['lo'], args.half_order, scheduler,
                                   method='analytic', geometry='analytic', refinement=args.refinement)
            if point['geometry'] != 'analytic' or point['projector_refinement'] != args.refinement:
                raise ValueError('The analytical RCWA refinement was not used.')
            state[pol] = point
            save(path, state)
        print(f'RCWA {args.cad_nm} nm ×{args.refinement}, {pol}: A={state[pol]["row"]["A"]:.9f}', flush=True)


def assemble(args, common, archive):
    score = common['scores']
    fixture = archive['fixture']
    counts = ('1500/x4/21', '1500/x8/21', '750/x4/21', '750/x8/21')
    rcwa = {}
    for path in args.rcwa:
        state = load(path)
        key = f'{state["cad_nm"]}/x{state["refinement"]}/{state["half_order"]}'
        if state['fixture'] != fixture or key in rcwa:
            raise ValueError(f'Duplicate RCWA case or incompatible fixture in {path}.')
        rcwa[key] = {pol: state[pol] for pol in POLARIZATIONS}
    if set(rcwa) != set(counts):
        raise ValueError(f'Expected the four RCWA cases {counts}.')
    baseline = {pol: archive['rcwa'][f'{pol}/analytic/1849'] for pol in POLARIZATIONS}
    rcwa['1500/x2/21'] = baseline
    pml = {}
    for path in args.meep:
        state = load(path)
        if state['fixture'] != fixture or state['step_nm'] != 187.5:
            raise ValueError(f'Incompatible Meep case in {path}.')
        pol, = (pol for pol in POLARIZATIONS if pol in state)
        if pol in pml:
            raise ValueError(f'Duplicate PML case for {pol}.')
        pml[pol] = state[pol]
    original = {pol: archive['meep'][f'187.5/single/{pol}'] for pol in POLARIZATIONS}
    if set(pml) != set(original):
        raise ValueError('Both polarizations are required for the PML comparison.')
    ellipses = {}
    for path in args.ellipse:
        state = load(path)
        if state['fixture'] != fixture or state['step_nm'] != 250:
            raise ValueError(f'Incompatible Meep ellipse case in {path}.')
        pol, = (pol for pol in POLARIZATIONS if pol in state)
        if pol in ellipses:
            raise ValueError(f'Duplicate ellipse case for {pol}.')
        ellipses[pol] = state[pol]
    if set(ellipses) != set(original):
        raise ValueError('Both polarizations are required for the ellipse comparison.')
    changes = {}
    for pol in POLARIZATIONS:
        old, new = original[pol], pml[pol]
        if (new['precision'] != old['precision'] or new['courant'] != old['courant']
                or new['measured_planes_nm'] != old['measured_planes_nm']
                or new['planes_nm'] != old['planes_nm']
                or new['axial_nm'] != dict(old['axial_nm'], pml=12000, stretch=5.25)):
            raise ValueError(f'Incompatible Meep PML parameters for {pol}.')
        coarse = archive['axial_controls']['points'][f'250/9000/7/{pol}']
        ellipse = ellipses[pol]
        if (ellipse['ellipse_vertices'] != 192 or ellipse['axial_nm'] != coarse['axial_nm']
                or ellipse['planes_nm'] != coarse['planes_nm'] or ellipse['courant'] != coarse['courant']):
            raise ValueError(f'Incompatible Meep ellipse parameters for {pol}.')
        comparisons = {
            'PML 9 to 12 µm': comparison(new, old, pol, score),
            'projector 375 nm': comparison(rcwa['1500/x4/21'][pol], baseline[pol], pol, score),
            'projector 187.5 nm': comparison(rcwa['1500/x8/21'][pol], rcwa['1500/x4/21'][pol], pol, score),
            'contour 1500 to 750 nm': comparison(rcwa['750/x4/21'][pol], rcwa['1500/x8/21'][pol], pol, score),
            'projector 93.75 nm': comparison(rcwa['750/x8/21'][pol], rcwa['750/x4/21'][pol], pol, score),
            'basis 1681 to 1849': comparison(baseline[pol], archive['rcwa'][f'{pol}/analytic/1681'], pol, score),
            'Yee 250 to 187.5 nm': comparison(old, coarse, pol, score),
            'ellipse 96 to 192 vertices on 250 nm': comparison(ellipse, coarse, pol, score),
            'previous gap': comparison(baseline[pol], old, pol, score),
            'new gap': comparison(rcwa['750/x8/21'][pol], new, pol, score),
        }
        changes[pol] = comparisons
        for label, item in comparisons.items():
            channel = item['order'][WORST_CHANNEL[pol]]
            print(pol, label, f'A: {100*item["delta_A"]:+.6f} pp, D_S: {item["complex_error"]:.6g}', channel)
    gpu = load(args.gpu)
    if gpu['fixture'] != fixture:
        raise ValueError('OpenCL fixture differs from the reference.')
    report = dict(fixture=fixture, order=ORDER, worst_channel=WORST_CHANNEL, meep=pml, ellipse_control=ellipses,
                  rcwa=rcwa, changes=changes, opencl={key: val for key, val in gpu.items() if key != 'fixture'})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n',
                                         encoding='utf-8', newline='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    rcwa = commands.add_parser('rcwa')
    rcwa.add_argument('--out', type=Path, required=True)
    rcwa.add_argument('--cad-nm', type=int, required=True, choices=(375, 750, 1500))
    rcwa.add_argument('--refinement', type=int, required=True, choices=(2, 4, 8))
    rcwa.add_argument('--half-order', type=int, default=21, choices=(9, 20, 21))
    report = commands.add_parser('report')
    report.add_argument('--out', type=Path, required=True)
    report.add_argument('--rcwa', type=Path, nargs=4, required=True)
    report.add_argument('--meep', type=Path, nargs=2, required=True)
    report.add_argument('--ellipse', type=Path, nargs=2, required=True)
    report.add_argument('--gpu', type=Path, required=True)
    args = parser.parse_args()
    common = runpy.run_path(str(ROOT/'tools/check-yee-xy.py'))
    archive = load(ARCHIVE)
    action = solve if args.stage == 'rcwa' else assemble
    action(args, common, archive)


if __name__ == '__main__':
    main()
