"""Statistical checks and analytic limits for nonlinear laser processing."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capacity
import convergence
import processing as p
import server
from tests.test_deposition import case, ignore


def sample(**changes):
    spec, opt = case()
    spec['layers'][0].update(nk=[[1., .03]], thickness=10000.)
    row = dict(rho=2000, cp=1000, ks=6, kl=4, tm=1200, tb=2400, fusion=4e5, vapor=3e6,
               crystal_ns=5, beta=0., sigma=0., isat=0., carrier_ns=1., stored=0., dn=0., dk=0.)
    row.update(changes)
    opt['laser'].update(duration=10, cool=30, power=4., temporal='flat', profile='flat', rear='fixed')
    opt['process'] = [row]
    return spec, opt


class ConvergenceTests(unittest.TestCase):
    def test_empty_bounds(self):
        lo, hi = convergence.bounds(np.array([0, 100]), 100, .025)
        self.assertEqual(lo[0], 0)
        self.assertAlmostEqual(hi[0], 1-.025**.01)
        self.assertEqual(hi[1], 1)
        self.assertAlmostEqual(lo[1], .025**.01)

    def test_independent_replay(self):
        spec, opt = case(batches=5, histories=600)
        a = convergence.solve(spec, opt, ignore)
        self.assertEqual(a, convergence.solve(spec, opt, ignore))
        self.assertEqual(len(set(a['seeds'])), 5)
        self.assertEqual(a['histories'], 3000)
        self.assertAlmostEqual(a['map']['inside_uJ']+a['map']['outside_uJ'], a['fractions']['A']*.1)
        self.assertTrue(a['empty'])
        self.assertGreater(np.min(a['map']['upper_J_m3']), 0)
        self.assertAlmostEqual(sum(a['fractions'].values()), 1.)

    def test_early_stop_and_budget(self):
        spec, opt = case(batches=6, histories=500, tolerance=50.)
        result = convergence.solve(spec, opt, ignore)
        self.assertTrue(result['met'])
        self.assertEqual(len(result['runs']), 4)
        opt['tolerance'] = .0001
        result = convergence.solve(spec, opt, ignore)
        self.assertFalse(result['met'])
        self.assertEqual(len(result['runs']), 6)

    def test_transparent_variance(self):
        spec, opt = case(batches=8, histories=1000)
        spec['layers'][0]['nk'] = [[1.5, 0]]
        result = convergence.solve(spec, opt, ignore)
        self.assertLess(result['covariance_RT'], 0)
        self.assertIsNone(result['curves'][-1][-1])
        self.assertFalse(result['met'])
        # Binomial SE proportional to N^(-1/2) at a transparent Fresnel boundary.
        samples = np.array(result['runs'])
        x = np.arange(1, len(samples)+1)*opt['histories']
        r = np.cumsum(samples[:,0])/np.arange(1, len(samples)+1)
        self.assertAlmostEqual(np.polyfit(np.log(x), np.log(np.sqrt(r*(1-r)/x)), 1)[0], -.5, delta=.09)

    def test_admission(self):
        for kind in ('convergence', 'processing'):
            spec, opt = case(batches=5)
            for resource in ('ram','disk'):
                info = dict(ram=2**35,disk=2**35,host=None,errors=[],notes=[])
                info[resource] = 0
                with patch.object(capacity, 'metrics', return_value=info), patch.object(server, 'launch_study') as start:
                    with self.assertRaises(capacity.Blocked):
                        server.api(kind, dict(project=spec, options=opt))
                    start.assert_not_called()


class ProcessingTests(unittest.TestCase):
    def test_two_photon_law(self):
        i = np.array([1., 10., 1e8])
        z = np.full((3, 10), .1)
        out, one, two = p.transport(i, z, z*0, np.full(10, .2))
        np.testing.assert_allclose(out, i/(1+.2*i))
        np.testing.assert_allclose(one, 0.)
        np.testing.assert_allclose(two.sum(axis=1), i-out)

    def test_mixed_transport(self):
        i = np.array([1e13])
        z = np.full((1, 24), 1e-6/24)
        out, one, two = p.transport(i, z, np.full_like(z, 1e6), np.full(24, 1e-8))
        expected = i*math.exp(-1)/(1+.1*(1-math.exp(-1)))
        np.testing.assert_allclose(out, expected, rtol=1e-12)
        np.testing.assert_allclose(one.sum()+two.sum()+out, i)
        weak, _, _ = p.transport(i, z, np.full_like(z, 1e6), np.full(24, 1e-30))
        np.testing.assert_allclose(weak, i/math.e, rtol=1e-12)

    def test_phase_plateau(self):
        t, f = p.phase(np.array([800., 950., 1000., 1200.]), 300., 1., 1200., 100.)
        np.testing.assert_allclose(t, [1100., 1200., 1200., 1400.])
        np.testing.assert_allclose(f, [0., .5, 1., 1.])

    def test_stefan_freezing_front(self):
        # Semi-infinite liquid at Tm, one cold wall. In scaled units Ste = 1.
        from scipy.optimize import brentq
        root = brentq(lambda x: math.sqrt(math.pi)*x*math.exp(x*x)*math.erf(x)-1, 0, 1)
        expected = 2*root*math.sqrt(.04)
        for n in (40, 80):
            w = np.full((1,n), 1./n)
            props = dict(ks=np.ones(n), kl=np.ones(n), cp=np.ones(n))
            h = np.full_like(w, 2.)
            steps = math.ceil(.04*n*n*5)
            for _ in range(steps):
                t, f = p.phase(h, 0., 1., 1., 1.)
                q, _ = p.exchange(t, f, w, w, props, .04/steps, 0., True)
                h += q/w
            _, f = p.phase(h, 0., 1., 1., 1.)
            self.assertAlmostEqual(float((1-f).mean()), expected, delta=.5/n)

    def test_freeze_remelt(self):
        self.assertAlmostEqual(p.freeze(1., 0., 0., 1., 1.), 1-math.exp(-1))
        self.assertEqual(p.freeze(1., 1., .8, 1., 1.), 0.)

    def test_front_mass_and_energy(self):
        # First layer completely removed, next one loses half its mass.
        m, q = np.array([[2., 1.]]), np.array([[32., 1.]])
        carried, overflow = p.evaporate(m, q, np.zeros_like(q), np.array([3., 4.]), np.array([10., 6.]))
        np.testing.assert_allclose(m, [[0., .5]])
        self.assertAlmostEqual(float(q.sum()+carried.sum()+overflow.sum()), 33.)

    def test_saturation_and_carriers(self):
        spec, opt = sample(beta=1e-7, stored=.4, carrier_ns=1000)
        opt['laser']['power'] = .05
        one = p.solve(spec, opt, ignore)
        self.assertGreater(one['generated_pairs'], 0.)
        self.assertGreater(one['carrier_uJ'], 0.)
        opt['process'][0].update(sigma=1e-18)
        self.assertGreater(p.solve(spec, opt, ignore)['free_uJ'], 0.)
        opt['process'][0].update(sigma=0., isat=1e6)
        self.assertLess(p.solve(spec, opt, ignore)['absorbed_uJ'], one['absorbed_uJ'])

    def test_table_and_feedback(self):
        spec, opt = sample()
        a = p.solve(spec, opt, ignore)
        opt['process'][0]['table'] = '600 300 1 .03\n600 9000 1 .03'
        b = p.solve(spec, opt, ignore)
        self.assertAlmostEqual(a['reflected_uJ'], b['reflected_uJ'])
        opt['process'][0]['table'] = '600 300 1 .03\n600 350 1.2 .04'
        c = p.solve(spec, opt, ignore)
        self.assertGreater(c['reflected_uJ'], a['reflected_uJ'])
        self.assertTrue(any('диапазон' in x for x in c['warnings']))
        opt['process'][0]['table'] = '500 300 1 .03\n500 9000 1 .03'
        self.assertRaises(ValueError, p.solve, spec, opt, ignore)

    def test_cold(self):
        spec, opt = sample()
        opt['laser']['power'] = .001
        result = p.solve(spec, opt, ignore)
        self.assertEqual(result['mass_pg'], 0.)
        self.assertEqual(result['crater_nm'], 0.)
        self.assertEqual(result['melt_nm'], 0.)
        self.assertLess(result['energy_error'], 1e-10)

    def test_loss_and_crater(self):
        spec, opt = sample(beta=1e-8, stored=.2, dn=1e-4)
        opt['laser'].update(power=8., profile='gaussian')
        result = p.solve(spec, opt, ignore)
        self.assertGreater(result['mass_pg'], 0)
        self.assertAlmostEqual(result['mass_pg'], 2*result['volume_um3'])
        self.assertGreater(result['carried_uJ'], 0)
        self.assertGreater(result['profile'][0][1], result['profile'][-1][1])
        self.assertLess(result['energy_error'], 1e-9)
        self.assertLess(result['optical_error'], 1e-9)

    def test_pass_through(self):
        spec, opt = sample()
        spec['layers'] *= 2
        opt['process'] *= 2
        opt['laser']['power'] = 500.
        result = p.solve(spec, opt, ignore)
        self.assertAlmostEqual(result['crater_nm'], 20000.)
        self.assertLess(result['energy_error'], 1e-9)
        self.assertGreater(result['transmitted_uJ'], 0)
