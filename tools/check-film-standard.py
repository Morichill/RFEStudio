"""Reproduce the synthetic plane-wave Touchstone fixture and its independent checks."""
import argparse
import cmath
from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from capacity import Scheduler, estimate
import optics
import studies

# Independent of the CAD project. Lengths in nm, S with exp(+i omega t).
C_NM_S = 299_792_458 * 10**9
Z0 = 376.730313412
INDEX = 2.5 - 0.055j
DEPTH = 48_000
GAP = 32_000
WAVELENGTHS = range(60_000, 120_001, 2_000)
FIXTURE = ROOT / 'examples' / 'rf-film.s2p'
MODEL = ROOT / 'examples' / 'RFE_Standard_Film.optics.json'


def airy(wavelength):
    """Complex reflection and transmission at the two air/film boundaries."""
    rho = (1 - INDEX) / (1 + INDEX)
    p = cmath.exp(-2j * math.pi * INDEX * DEPTH / wavelength)
    denominator = 1 - (rho * p)**2
    return rho * (1 - p*p) / denominator, (1 - rho*rho) * p / denominator


def instrument(order, wavelength):
    """Convert the s order to exp(+i omega t), including the empty-cell phase."""
    blank = cmath.exp(-2j * math.pi * (2*GAP + DEPTH) / wavelength)
    return complex(*order[6:8]).conjugate(), complex(*order[10:12]).conjugate() * blank


def touchstone():
    lines = [
        '! Synthetic absorbing film, air on both sides. No experimental data.',
        '! exp(+i omega t), N = 2.5 - 0.055i. Normal incidence, s polarization.',
        '! Thickness 48 um. Ports 32 um from each face. S21 includes air paths.',
        '! Fresnel-Airy reference. See docs/FilmStandard.md.',
        '! frequency_Hz  S11_re S11_im  S21_re S21_im  S12_re S12_im  S22_re S22_im',
        f'# Hz S RI R {Z0}',
    ]
    for wavelength in reversed(WAVELENGTHS):
        r, t = airy(wavelength)
        air = cmath.exp(-4j * math.pi * GAP / wavelength)
        values = [C_NM_S / wavelength]
        for amplitude in (r, t, t, r):
            wave = amplitude * air
            values.extend((wave.real, wave.imag))
        lines.append(' '.join(f'{v:.17g}' for v in values))
    return '\n'.join(lines) + '\n'


def match_fields(wavelength, nodes, weights):
    """Solve E and Z0 H continuity at each face, then integrate Joule loss."""
    k0 = 2 * math.pi / wavelength
    k = k0 * INDEX
    p = np.exp(-1j * k * DEPTH)
    # Unknowns are reflected, forward and backward internal waves, transmitted.
    r, forward, backward, t = np.linalg.solve([
        [1, -1, -1, 0],
        [-1, -INDEX, INDEX, 0],
        [0, p, 1/p, -1],
        [0, INDEX*p, -INDEX/p, -1],
    ], [-1, -1, 0, 0])
    z = (nodes + 1) * DEPTH / 2
    field = forward*np.exp(-1j*k*z) + backward*np.exp(1j*k*z)
    loss = -k0 * (INDEX**2).imag * np.dot(weights, abs(field)**2) * DEPTH / 2
    return r, t, loss


@contextmanager
def reserve(scheduler, kind, *, nbytes=0, **settings):
    _, ticket = scheduler.check(estimate(kind, settings, nbytes), True)
    try:
        yield
    finally:
        scheduler.release(ticket)


def verify(analysis, rf, tmm):
    nodes, weights = np.polynomial.legendre.leggauss(48)
    errors = {}

    def check(key, error):
        value = float(abs(error))
        if not math.isfinite(value) or value > 1e-12:
            raise AssertionError(f'{key} at {wl} nm: {value:.4g}')
        errors[key] = max(value, errors.get(key, 0.0))

    if rf['ports'] != 2 or list(rf['z0_ohm']) != [Z0, Z0]:
        raise AssertionError('Expected two power-wave ports with the impedance of vacuum')
    if rf['diagnostics']['passivity_violations'] or rf['diagnostics']['reciprocity_deviations']:
        raise AssertionError('Expected passive reciprocal scattering')
    for wl, sample, row, film in zip(WAVELENGTHS, analysis['spectra'], reversed(rf['rows']),
                                     tmm['rows'], strict=True):
        measurement = dict(zip(rf['columns'], row, strict=True))
        point = sample['row']
        if (point['wavelength'] != wl or film['wavelength'] != wl or point['theta'] != 0 or
                sample['planes_nm'] != [-GAP, GAP + DEPTH]):
            raise AssertionError('Unexpected frequency, angle or reference planes')
        (order,) = sample['orders']
        if tuple(order[:2]) != (0, 0):
            raise AssertionError('Only the zeroth order should be open')
        check('relative_frequency', measurement['frequency_Hz'] * wl / C_NM_S - 1)
        check('cross_polarization', max(abs(complex(*order[i:i+2])) for i in (8, 12)))
        r, t = airy(wl)
        boundary_r, boundary_t, loss = match_fields(wl, nodes, weights)
        check('airy_vs_fields', max(abs(r - boundary_r), abs(t - boundary_t)))
        check('airy_vs_joule', 1 - abs(r)**2 - abs(t)**2 - loss)
        check('rcwa_vs_joule', point['A'] - loss)
        check('tmm_vs_joule', film['A'] - loss)
        check('touchstone_vs_joule', measurement['unobserved_power'] - loss)
        s11, s21 = instrument(order, wl)
        for key, power in [('R', abs(r)**2), ('T', abs(t)**2)]:
            check(f'touchstone_vs_airy_{key}', measurement[key] - power)
            check(f'rcwa_vs_airy_{key}', point[key] - power)
            check(f'tmm_vs_airy_{key}', film[key] - power)
        air = cmath.exp(-4j * math.pi * GAP / wl)
        for name, calculated, exact in [('S11', s11, r), ('S21', s21, t),
                                        ('S12', s21, t), ('S22', s11, r)]:
            measured = complex(measurement[name + '_re'], measurement[name + '_im'])
            check('touchstone_vs_airy', measured - exact*air)
            check('touchstone_vs_rcwa_' + name, measured - calculated)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'out' / 'film-standard')
    parser.add_argument('--generate', action='store_true', help='Only generate a new .s2p in --out')
    parser.add_argument('--gpu', type=int, help='OpenCL FP64 device for Touchstone powers')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scheduler = Scheduler(args.out)
    if args.generate:
        # Bound the small ASCII fixture before generating it, without loading CAD.
        with reserve(scheduler, 'rf_network', nbytes=16*1024, options=dict(filename=FIXTURE.name)):
            path = args.out / FIXTURE.name
            path.write_text(touchstone(), encoding='ascii', newline='\n')
            print(path)
        return
    data = json.loads(MODEL.read_text(encoding='utf-8'))
    flat = data['project']
    flat['wavelengths'] = np.linspace(flat['lo'], flat['hi'], flat['count']).tolist()
    with reserve(scheduler, 'run', project=flat):
        tmm = optics.tmm(*optics.spec(flat, data['materials']))
    c = data['settings']['volume']['config']
    c['lab'] = c['study35']
    project = dict(wavelengths=np.linspace(c['lo'], c['hi'], c['count']).tolist())
    with reserve(scheduler, 'volume', project=project, options=c):
        analysis = studies.run('volume', project, c, lambda *_: None)['analysis']
    options = dict(filename=FIXTURE.name, text=FIXTURE.read_text(encoding='ascii'), gpu=args.gpu)
    with reserve(scheduler, 'rf_network', options=options):
        rf = studies.run('rf_network', {}, options, lambda *_: None)
        summary = dict(points=len(analysis['spectra']), device=rf['device'], max_error=verify(analysis, rf, tmm))
        for name, result in [('analysis', analysis), ('rf', rf), ('tmm', tmm), ('summary', summary)]:
            (args.out / (name + '.json')).write_text(
                json.dumps(result, ensure_ascii=False, allow_nan=False, default=lambda x:x.tolist()),
                encoding='utf-8')
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
