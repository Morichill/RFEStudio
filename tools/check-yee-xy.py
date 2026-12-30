"""Compare 3D Meep and vector RCWA for a doubly periodic absorber."""
import argparse
from contextlib import contextmanager
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from capacity import Scheduler, estimate
import floquet
import lab
import solver
import volume

PLACEMENTS = {'origin': (0., 0., 0.), 'X': (.25, 0., 0.), 'Y': (0., .25, 0.),
              'Z': (0., 0., .25), 'XYZ': (.25, .25, .25)}


@contextmanager
def reserved(scheduler, config, wavelength, *, probe_only=False):
    project = dict(wavelengths=[wavelength])
    if probe_only:
        # This CLI calls one point directly. It does not allocate the web
        # worker or serialize field maps, and captures volume fields only for
        # the GPU comparison. Retain the full Meep and CAD geometry budget.
        upper = volume.estimate(project, config)
        need = estimate('run', dict(project=upper))
        need['ram'] += 96*2**20 + 950*math.prod(need['shape'])
        need['disk'] += 32*2**20
        if config['lab'].get('loss_gpu') is not None:
            from particle_gpu import RESERVE
            cells = math.prod(volume.bounds(config))
            need['vram'] = RESERVE+72*cells
            need['ram'] += need['vram']+256*cells
    else:
        need = estimate('volume', dict(project=project, options=config))
    _, ticket = scheduler.check(need, True)
    try:
        yield project
    finally:
        scheduler.release(ticket)


def rcwa(c, w, order, scheduler, gpu=None, *, method='direct', geometry='voxel', refinement=2, internal_flux_nm=()):
    c = dict(c, lab=dict(kind='rcwa', harmonics_x=order, harmonics_y=order,
                         rcwa_gpu=gpu,rcwa_factorization=method,rcwa_geometry=geometry,
                         rcwa_projector_refinement=refinement))
    with reserved(scheduler, c, w) as project:
        if internal_flux_nm:
            import rcwa as rcwa_solver
            analysis = rcwa_solver.solve(project, c, lambda *_: None, internal_flux_nm=internal_flux_nm)['analysis']
        else:
            analysis = volume.solve(project, c, lambda *_: None)['analysis']
    return dict(**analysis['spectra'][0], device=analysis['coefficient_device'],
                geometry=analysis['geometry'],projector_refinement=analysis['projector_refinement'])


def meep(c, w, placement, smooth, scheduler, gpu=None):
    import meep as mp

    options = dict(kind='floquet', I=1000, yee_smoothing=smooth,
                   **dict(zip(('yee_x', 'yee_y', 'yee_z'), placement)))
    if gpu is not None:
        options['loss_gpu'] = gpu
    c = dict(c, lab=options)
    mp.verbosity(0)
    with reserved(scheduler, c, w, probe_only=True):
        notes = []
        prepared = volume.prepare(c, [w], notes, {})
        prepared.update(capture=True, capture_volume=gpu is not None)
        row, warnings = solver._point(mp, prepared, 0, lambda *_: None)
        result = dict(row=row, orders=prepared['orders'], planes_nm=prepared['planes_nm'],
                      warnings=notes + warnings, bricks=prepared['bricks'])
        if gpu is not None:
            tags = volume.solid(c)[0]
            _, loss, _ = lab.material_losses(c, prepared['media'], tags, 0)
            factor = 2*np.pi*options['I']/(w*1.e-9)
            field = prepared['E']
            power, q, _ = lab.loss_maps(field, loss, factor)
            gpu_power, gpu_q, device = lab.loss_maps(field, loss, factor, gpu)
            np.testing.assert_allclose(gpu_q, q, rtol=1.e-12, atol=1.e-6)
            np.testing.assert_allclose(gpu_power, power, rtol=1.e-12, atol=1.e-12)
            volume_a = float(q.mean()*c['depth']*1.e-9 /
                             (options['I']*math.cos(math.radians(c['theta']))))
            result['gpu'] = dict(device=device, adapter=gpu, max_Q_W_m3=float(np.max(abs(q-gpu_q))),
                                 volume_A=volume_a, residual=row['A']-volume_a)
    return result


def scores(model, reference, pol):
    def coefficients(result):
        return {tuple(o[:2]): np.asarray(o[6::2])+1j*np.asarray(o[7::2]) for o in result['orders']}

    got, target = coefficients(model), coefficients(reference)
    if got.keys() != target.keys():
        raise ValueError('Распространяющиеся порядки Meep и RCWA не совпали.')
    difference = np.abs(np.array([got[key]-target[key] for key in got]))
    cross = 1 if pol == 's' else 0
    row = model['row']
    balance = floquet.power_balance(model['orders'], row)
    return dict(R=row['R'], T=row['T'], A=row['A'], delta_A=row['A']-reference['row']['A'],
                complex_error=float(difference.max()), cross_error=float(difference[:, cross::2].max()),
                order_flux_error=max(abs(balance['delta_r']), abs(balance['delta_t'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--steps', nargs='+', type=int, default=[6000, 4000], choices=[12000, 6000, 4000])
    parser.add_argument('--placements', nargs='+', choices=list(PLACEMENTS), default=list(PLACEMENTS))
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--resume', action='store_true', help='reuse saved points in the output directory')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scheduler = Scheduler(args.out)
    path = ROOT / 'examples' / 'RFE_Floquet_Absorber_XY.optics.json'
    config = json.loads(path.read_text('utf-8'))['settings']['volume']['config']
    wavelength = config['lo']
    report_path = args.out / 'report.json'
    results = dict(wavelength_nm=wavelength, theta_deg=config['theta'], phi_deg=config['phi'],
                   fixture=config, rcwa={}, meep=[])
    if args.resume:
        saved = json.loads(report_path.read_text('utf-8'))
        if saved.get('fixture', config) != config:
            parser.error('The saved report uses a different fixture.')
        results.update(saved)
    completed = {(run['step_nm'], run['placement'], run['smooth'], run['pol']):run for run in results['meep']}
    refs = {}
    for pol in ('s', 'p'):
        c = dict(config, pol=pol)
        previous = results['rcwa'].get(pol, {}).get('runs', {})
        runs = {order: previous.get(str(order)) or rcwa(c, wavelength, order, scheduler) for order in (2, 3, 4, 5)}
        ref = refs[pol] = runs[5]
        assert any(m != 0 and n != 0 for m, n, *_ in ref['orders'])
        results['rcwa'][pol] = dict(results['rcwa'].get(pol, {}), runs=runs, convergence={
            order: scores(result, ref, pol) for order, result in runs.items()})
        print('RCWA', pol, f'A={ref["row"]["A"]:.7f}',
              f'complex 81→121={results["rcwa"][pol]["convergence"][4]["complex_error"]:.6g}', flush=True)
        if args.gpu is not None and results['rcwa'][pol].get('gpu', {}).get('adapter') != args.gpu:
            accelerated = rcwa(c, wavelength, 5, scheduler, args.gpu)
            comparison = scores(accelerated, ref, pol)
            assert comparison['complex_error'] < 1.e-10
            results['rcwa'][pol]['gpu'] = dict(device=accelerated['device'], adapter=args.gpu, **comparison)
            print('RCWA GPU', pol, accelerated['device'], comparison['complex_error'], flush=True)

    solver._save(report_path, results)
    fields = ['step_nm','placement','smooth','pol','R','T','A','delta_A',
              'complex_error','cross_error','order_flux_error']
    geometry = None
    with (args.out / 'metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results['meep'])
        stream.flush()
        for step in args.steps:
            for name in args.placements:
                for smooth in (False, True):
                    for pol in ('s', 'p'):
                        c = dict(config, pol=pol, dx=step)
                        gpu = args.gpu if name == args.placements[-1] and smooth and step == min(args.steps) else None
                        key = (step, name, int(smooth), pol)
                        previous = completed.get(key)
                        if previous is not None and (gpu is None or previous.get('gpu', {}).get('adapter') == gpu):
                            continue
                        run = meep(c, wavelength, PLACEMENTS[name], smooth, scheduler, gpu)
                        bricks = run.pop('bricks')
                        if geometry is None:
                            geometry = volume.prepare(config, [wavelength], [], {})['bricks']
                        assert bricks == geometry, 'The geometry changed with the mesh.'
                        stats = dict(step_nm=step, placement=name, smooth=int(smooth), pol=pol,
                                     **scores(run, refs[pol], pol))
                        if previous is not None:
                            results['meep'].remove(previous)
                        completed[key] = dict(shift_cells=PLACEMENTS[name], **stats, **run)
                        results['meep'].append(completed[key])
                        solver._save(report_path, results)
                        stream.seek(0)
                        writer.writeheader()
                        writer.writerows(results['meep'])
                        stream.truncate()
                        stream.flush()
                        print(step, name, int(smooth), pol, f'A={stats["A"]:.7f}',
                              f'dA={stats["delta_A"]:+.6g}', f'complex={stats["complex_error"]:.6g}',
                              run.get('gpu', ''), flush=True)


if __name__ == '__main__':
    main()
