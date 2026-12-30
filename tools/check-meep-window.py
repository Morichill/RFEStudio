"""Compare 22 and 66 periods at the same Meep grid, PML, and port planes."""
import argparse
import json
import math
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--meep', type=Path, nargs=2, required=True)
    parser.add_argument('--control', type=Path, nargs=4, required=True)
    parser.add_argument('--gpu', type=Path, required=True)
    args = parser.parse_args()
    common = runpy.run_path(str(ROOT/'tools/check-yee-xy.py'))
    residual = runpy.run_path(str(ROOT/'tools/check-floquet-residual.py'))
    load = residual['load']
    score = common['scores']
    compare = residual['comparison']
    polarizations = residual['POLARIZATIONS']
    archive = load(ROOT/'docs/validation/meep-01875.json')
    rcwa_archive = load(ROOT/'docs/validation/floquet-residual-01875.json')
    fixture = archive['fixture']
    if rcwa_archive['fixture'] != fixture:
        raise ValueError('The RCWA and Meep archives describe different structures.')
    old = {pol: archive['meep'][f'187.5/single/{pol}'] for pol in polarizations}
    new = residual['meep_pair'](args.meep, fixture, 187.5)
    basis = rcwa_archive['rcwa']['750/x8/21']
    control = {}
    for path in args.control:
        state = load(path)
        if state['fixture'] != fixture or state['step_nm'] != 750 or state.get('lossless_control'):
            raise ValueError(f'Incompatible checkpoint control in {path}.')
        pol, = (pol for pol in polarizations if pol in state)
        point = state[pol]
        stage = 'split' if 'checkpoint' in point else 'uninterrupted'
        if stage in control.setdefault(pol, {}):
            raise ValueError(f'Duplicate {stage} control for {pol}.')
        control[pol][stage] = point

    def compatible(first, second):
        keys = ('axial_nm', 'planes_nm', 'measured_planes_nm', 'courant', 'partition', 'precision', 'reference')
        return all(first[key] == second[key] for key in keys)

    comparisons = {}
    for pol in polarizations:
        before, after = old[pol], new[pol]
        if (not compatible(before, after) or after['ranks'] != before['ranks'] or after['decay_periods'] != 66
                or after['ellipse_vertices'] != 96 or after['checkpoint']['elapsed_seconds'] <= 0):
            raise ValueError(f'The long window does not match the baseline geometry for {pol}.')
        first, second = (control[pol][stage] for stage in ('uninterrupted', 'split'))
        if not compatible(first, second) or first['decay_periods'] != 66 or second['decay_periods'] != 66:
            raise ValueError(f'Incompatible windows in the checkpoint control for {pol}.')
        parity = compare(second, first, pol, score)
        if parity['complex_error'] >= 1.e-7 or abs(parity['delta_A']) >= 1.e-7:
            raise ValueError(f'Checkpoint continuity tolerance exceeded for {pol}.')
        control[pol]['difference'] = parity
        rows = {
            'RCWA minus Meep 22': compare(basis[pol], before, pol, score),
            'RCWA minus Meep 66': compare(basis[pol], after, pol, score),
            'Meep 66 minus 22': compare(after, before, pol, score),
        }
        for label, item in rows.items():
            channel = item['order'][residual['WORST_CHANNEL'][pol]]
            if not math.isclose(math.hypot(channel['radial'], channel['angular']), channel['absolute'],
                                rel_tol=1.e-8, abs_tol=1.e-15):
                raise ValueError(f'Inconsistent phase and amplitude decomposition for {pol}.')
            print(f'{pol} {label}: ΔA={100*item["delta_A"]:+.8f} pp; '
                  f'|ΔS(-1,0)|={channel["absolute"]:.9g}; D_S={item["complex_error"]:.9g}')
        comparisons[pol] = rows

    gpu = load(args.gpu)
    if gpu['fixture'] != fixture or gpu['geometry_nm'] != 750 or gpu['bases']['1849']['projector_x8_gpu_error'] >= 1.e-10:
        raise ValueError('The OpenCL check must cover RCWA at CAD 750 nm, ×8 and 1849 harmonics.')
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(fixture=fixture, step_nm=187.5, order=residual['ORDER'], channels=residual['WORST_CHANNEL'],
                  meep_22=old, meep_66=new, rcwa=basis, comparisons=comparisons, restart_control=control,
                  opencl={key: val for key, val in gpu.items() if key != 'fixture'})
    with (args.out/'report.json').open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
