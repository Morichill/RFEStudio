"""Numerical checks for the 1D quadratic FEM. No Meep or network required."""
import copy
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import adaptive
import optics


def stack(*films, wavelength=600.):
    return dict(wavelengths=[wavelength], layers=[
        dict(thickness=d, shape='film', nk=[[n, k]], incoherent=False) for d, n, k in films])


def run(spec, **options):
    return adaptive.solve(spec, options, lambda *args: None)


class AdaptiveChecks(unittest.TestCase):
    def test_quarter_wave_glass(self):
        spec = stack((100, 1.5, 0))
        result = run(spec, tol=1e-7, levels=12)
        expected = ((1.5**2-1)/(1.5**2+1))**2
        self.assertAlmostEqual(result['R'], expected, delta=1e-7)
        self.assertAlmostEqual(result['T'], 1 - expected, delta=1e-7)
        self.assertEqual(result['A'], 0)
        self.assertTrue(result['converged'])
        self.assertGreater(len(result['history']), 1)
        self.assertGreater(abs(result['history'][0]['R'] - expected), .002)

    def test_unit_incidence_and_phase(self):
        r = run(stack((150, 1., 0.)), tol=1e-8)
        f = r['profile']
        u = np.asarray(f['re']) + 1j*np.asarray(f['im'])
        z = np.asarray(f['z'])
        np.testing.assert_allclose(u, np.exp(2j*np.pi*z/600), atol=4e-5)
        self.assertAlmostEqual(abs(u[0]-1)**2, r['R'])
        self.assertAlmostEqual(abs(u[-1])**2, r['T'])
        self.assertAlmostEqual(u[-1].imag, 1., delta=5e-5)

    def test_lossy_slab_field_and_integral(self):
        # Independent Fresnel series, including the backward wave.
        q, d = 1.8 + .22j, 130.
        r = run(stack((d, q.real, q.imag)), levels=12, tol=1e-8)
        f = r['profile']
        z = np.asarray(f['z'])
        u = np.asarray(f['re']) + 1j*np.asarray(f['im'])
        rho, phase = (1-q)/(1+q), 2j*np.pi*q/600
        exact = 2/(1+q)*(np.exp(phase*z)-rho*np.exp(phase*(2*d-z)))/(1-rho**2*np.exp(2*phase*d))
        np.testing.assert_allclose(u, exact, atol=1e-6)
        np.testing.assert_allclose(f['intensity'], abs(u)**2, atol=1e-14)
        self.assertTrue(.40 < r['A'] < .42)
        self.assertAlmostEqual(sum(r['mesh']['absorption']), r['A'], places=13)
        self.assertAlmostEqual(r['R'] + r['A'] + r['T'], 1., places=11)

    def test_local_refinement_at_absorbing_surface(self):
        r = run(stack((1000, .3, 4)), tol=1e-6, levels=8)
        h = r['mesh']['h']
        self.assertTrue(r['converged'])
        self.assertLess(h[0], h[-1] / 4)
        self.assertAlmostEqual(h[-1], 1000 / r['history'][0]['cells'])
        self.assertLess(len(h), 2*r['history'][0]['cells'])
        self.assertGreater(max(r['mesh']['indicator']), 0.)
        self.assertTrue(all(i >= 0 for i in r['mesh']['indicator']))

    def test_interfaces_history_and_progress(self):
        spec = stack((24, .3, 4), (89, 1.45, 0), (212, 2, .2))
        reports = []
        keep = copy.deepcopy(spec)
        r = adaptive.solve(spec, {'tol': 1e-6}, lambda *args: reports.append(args))
        self.assertEqual(spec, keep)
        self.assertTrue(r['converged'])
        mesh = r['mesh']
        self.assertEqual(mesh['interfaces'], [0., 24., 113., 325.])
        self.assertEqual(r['profile']['z'][::2], mesh['z'])
        self.assertEqual(len(mesh['z']), len(mesh['h']) + 1)
        self.assertEqual(len(mesh['layer']), len(mesh['h']))
        for i, index in enumerate(mesh['layer']):
            self.assertLessEqual(mesh['interfaces'][index], mesh['z'][i])
            self.assertLessEqual(mesh['z'][i+1], mesh['interfaces'][index+1])
            self.assertGreater(mesh['h'][i], 0.)
            if index == 1:
                self.assertEqual(mesh['absorption'][i], 0.)
        self.assertEqual(r['reference'], optics.tmm(spec, [])['rows'][0])
        last = None
        for row in r['history']:
            self.assertEqual(row['nodes'], 2*row['cells']+1)
            self.assertLess(row['balance'], 1e-10)
            error = max(abs(row[c]-r['reference'][c]) for c in 'RTA')
            self.assertAlmostEqual(row['errorMax'], error)
            if last:
                self.assertEqual(row['cells'], last['cells']+last['marked'])
                self.assertGreater(last['errorMax'], r['tol'])
            last = row
        self.assertEqual(last['marked'], 0)
        self.assertLessEqual(last['errorMax'], r['tol'])
        progress = [p[0] for p in reports]
        self.assertEqual((progress[0], progress[-1]), (0, 100))
        self.assertEqual(progress, sorted(progress))
        self.assertEqual(len(reports[1][2]['history']), 1)
        self.assertEqual(reports[-1][2]['history'], r['history'])
        json.dumps(r, allow_nan=False)

    def test_bundled_example(self):
        spec = stack((114, 1.42, 0), (78, 3.8, .18), (470, 1.61, 0), (64, 2.4, 0))
        result = run(spec)
        self.assertTrue(result['converged'])
        self.assertEqual([it['cells'] for it in result['history']], [12, 16, 21])
        self.assertAlmostEqual(result['R'], .1181363650762275, places=10)
        self.assertAlmostEqual(result['T'], .3841282868338464, places=10)
        self.assertAlmostEqual(result['A'], .49773534808992537, places=10)
        self.assertAlmostEqual(result['errorMax'], .0003132699641782838, places=10)

    def test_bulk_selection(self):
        # The smallest set carrying at least 70% of the squared indicators.
        eta2 = np.array([4., 1., 5., 2.])
        self.assertEqual(adaptive._mark(eta2, 4).tolist(), [0, 2])
        self.assertEqual(adaptive._mark(eta2, 1).tolist(), [2])
        self.assertFalse(len(adaptive._mark(eta2, 0)))
        self.assertFalse(len(adaptive._mark(eta2 * 0, 4)))

    def test_limit_no_replacement_with_tmm(self):
        result = run(stack((100, 1.5, 0)), levels=1, tol=1e-8)
        self.assertFalse(result['converged'])
        self.assertTrue(result['warnings'])
        self.assertGreater(result['errorMax'], 1e-3)
        self.assertNotEqual(result['rows'][0]['R'], result['reference']['R'])

    def test_size_cap(self):
        cap = adaptive.MAX_CELLS
        r = run(stack((150*cap, 1, 0)), tol=1e-8)
        self.assertFalse(r['converged'])
        self.assertEqual(len(r['profile']['z']), adaptive.MAX_NODES)
        self.assertEqual(len(r['history']), 1)
        self.assertLess(len(json.dumps(r)), 4 * 2**20)
        with self.assertRaises(ValueError):
            run(stack((150*(cap+1), 1, 0)))
        with self.assertRaises(ValueError):
            run(stack((100*cap, 1, 0), (100*cap, 1, 0)))

    def test_project_lookup(self):
        p = dict(wavelengths=[550], dx=5, px=200, py=200, r=100, t=100, pad=200, pml=500,
                 pol='Ex', mode='meep', layers=[dict(shape='film', name='A', thickness=80,
                 x=0, y=0, mat=dict(id='user:sample', rows=[[500, 1.8, .18], [600, 2., .22]]))])
        self.assertEqual(adaptive.estimate(p, {})['mode'], 'tmm')
        self.assertEqual(p['mode'], 'meep')
        s, _ = optics.spec(p, {})
        measured = run(s)
        known = run(stack((80, 1.9, .2), wavelength=550))
        for key in 'RTA':
            self.assertAlmostEqual(known[key], measured[key], places=11)

    def test_reject_unsupported_data(self):
        spec = stack((100, 1.5, 0))
        for settings in ({'tol': 0}, {'levels': False}, {'levels': 2.5}, {'tol': math.nan},
                         {'levels': 13}, {'key': 1}, {'tol': 1e-9}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                run(spec, **settings)
        for override in ({'shape': 'circle'}, {'incoherent': True}, {'thickness': 0},
                         {'nk': [[1.5, -.2]]}, {'nk': [[1, math.inf]]}, {'nk': []},
                         {'nk': [[1.5, 0], [1.5, .2]]}):
            case = copy.deepcopy(spec)
            case['layers'][0].update(override)
            with self.subTest(override=override), self.assertRaises(ValueError):
                run(case)
        for wavelengths in ([], [0], [False], [500, 600], [math.nan]):
            with self.assertRaises(ValueError):
                run(dict(spec, wavelengths=wavelengths))


if __name__ == '__main__':
    unittest.main()
