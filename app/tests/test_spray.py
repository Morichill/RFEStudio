"""Analytic and conservative limits for SPH, charge kinetics and repeated spall."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.constants import e

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capacity
import kinetics
import processing
import server
import spray
import stackwave
import surface
from tests.test_dynamics import stack, ignore


def config():
    spec, opt = stack()
    f = opt['effects']
    f['flow'].update(model='sph', spacing_nm=700, sph_sound=3500, span_ns=.05, cs=.15,
                     lift=0, spot_um=2., offset_um=.25)
    f['plasma'].update(model='kinetic', second_eV=16., third_eV=32., seed_pct=.1,
                       impact=1e-15, recombine=1e-19, exchange_ps=10)
    f['spall']['repeat'] = dict(limit=4, delay_ps=10)
    return spec, opt


def gas():
    cfg = config()[1]['effects']['plasma']
    return kinetics.KineticPlume(cfg, 1, 532., np.ones(1))


class SprayTests(unittest.TestCase):
    def test_smagorinsky_rotation_and_shear(self):
        g = np.array([[[0., 5., 0.], [-5., 0., 0.], [0., 0., 0.]], np.eye(3)])
        np.testing.assert_allclose(spray.strain_viscosity(g, 2., .1), 0.)
        g[0, 1, 0] = 0
        self.assertAlmostEqual(spray.strain_viscosity(g, 2., .1)[0], .2)
        self.assertFalse(spray.strain_viscosity(g, 2., 0.).any())

    def test_internal_impulse_and_dissipation(self):
        x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        m = np.array([1., 2., 3., 1.])
        cfg = config()[1]['effects']['flow']
        a, _, _ = spray.derivatives(x, x, m, np.full(4, 1.04), 1., cfg, 1.)
        np.testing.assert_allclose(m@a, 0., atol=1e-8)
        cfg['gamma'] = 0.
        a, rate, nut = spray.derivatives(x, -x, m, np.ones(4), 1., cfg, 1.)
        self.assertLess(m@np.sum(-x*a, axis=1), 0.)
        self.assertTrue((rate > 0).all())
        self.assertGreater(nut.max(), 0.)

    def test_uniform_translation(self):
        x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        cfg = dict(config()[1]['effects']['flow'], gamma=0.)
        for derivative in spray.derivatives(x, np.ones_like(x), np.ones(3), np.ones(3), 1., cfg, 1.):
            np.testing.assert_allclose(derivative, 0.)

    def test_droplet_connectivity(self):
        x = np.array([[0., 0., 0.], [0., 0., 2.], [0., 0., 4.],
                      [0., 1., 4.], [1., 0., 4.], [1., 1., 4.], [10., 0., 6.]])
        def classify():
            return spray.clusters(x, np.ones_like(x), np.ones(7), 2., 1., np.zeros(7))
        tags, drops = classify()
        self.assertFalse(drops)
        self.assertEqual(tags[-1], -1)
        x[1, 2] = 1.
        tags, drops = classify()
        self.assertEqual(drops[0]['particles'], 4)
        self.assertAlmostEqual(drops[0]['diameter_um']*1e-6, (12/np.pi)**(1/3))
        np.testing.assert_array_equal(tags, [0, 0, 1, 1, 1, 1, -1])

    def test_seed_and_ballistic_detachment(self):
        cfg = dict(config()[1]['effects']['flow'], spacing_nm=1000, span_ns=4.,
                   spot_um=1e4, lift=250., gamma=0., cs=0., eta=1e-7)
        r = np.arange(4)*1e-6
        m = np.full((3, 1), 1e-3)
        s = spray.Spray(cfg, np.array([1000.]), np.array([1e-6]), 1, r, np.pi*np.diff(r*r))
        s.observe(1e-9, m, np.ones_like(m), np.zeros((2, 3, 1)))
        d = s.run([], ignore)
        self.assertAlmostEqual(d['coverage'], 1.)
        self.assertEqual(d['frames'][0]['count'], 0)
        self.assertEqual(len(d['drops']), 1)
        self.assertAlmostEqual(d['drops'][0]['mass_pg'], d['mass_pg'])
        self.assertAlmostEqual(d['drops'][0]['velocity'][2], 250., places=4)
        self.assertAlmostEqual(d['added_uJ'], .5*d['mass_pg']*1e-9*250**2, places=8)
        self.assertAlmostEqual(d['drops'][0]['xyz_um'][2], .5, places=5)

    def test_dry_pool(self):
        s = spray.Spray({}, np.ones(1), np.ones(1), 1, np.arange(2.), np.ones(1))
        notices = []
        self.assertIsNone(s.run(notices, ignore))
        self.assertTrue(notices)

    def test_charge_chain(self):
        f = np.array([[1., 0., 0., 0.]])
        up = np.array([[2., 0., 0.]])
        zero = np.zeros_like(up)
        for n in (10, 100):
            state = f.copy()
            for _ in range(n):
                state = kinetics.transitions(state, up, zero, 1./n)
            self.assertAlmostEqual(state[0, 0], (1+2/n)**(-n))
            self.assertLess(abs(state[0, 0]-np.exp(-2)), .3/n)
        hot = kinetics.transitions(f, up+3, zero, 1.)
        self.assertTrue((hot > 0).all())
        self.assertAlmostEqual(hot.sum(), 1.)
        cold = kinetics.transitions(hot, zero, up+3, 1.)
        self.assertLess(float((cold@kinetics.Z)[0]), float((hot@kinetics.Z)[0]))

    def test_exchange_relaxation(self):
        p = gas()
        p.cfg.update(impact=0., recombine=0.)
        p.pop[0, 1] = 1e18
        p.ee[0], p.eh[0] = 10., 2.
        p.react(p.cfg['exchange_ps']*1e-12)
        self.assertAlmostEqual(p.ee[0]-p.eh[0], 8/np.e)
        self.assertAlmostEqual(p.ee[0]+p.eh[0], 12.)

    def test_multicharge_energy(self):
        p = gas()
        p.pop[0] = [1e18, 1e18, 0., 0.]
        p.ee[0] = 1e18*e*200
        p.eh[0] = 2.
        p.state()
        u = p.u[0]
        p.react(1e-11)
        self.assertGreater(p.pop[0, 3], 0.)
        self.assertAlmostEqual(p.u[0], u)
        self.assertAlmostEqual(p.pop.sum()/1e18, 2.)
        self.assertAlmostEqual(p.ne[0]*p.length[0]/1e18, p.pop[0]@kinetics.Z/1e18)
        self.assertNotAlmostEqual(p.temp[0], p.heavy[0])

    def test_neutral_limit_and_optical_budget(self):
        p = gas()
        p.cfg['seed_pct'] = 0.
        p.step(np.array([1e-5]), np.array([500.]), 1e-12)
        light = np.array([1e13])
        out, _ = p.optics(light, 1e-12)
        p.step(np.zeros(1), np.zeros(1), 1e-12)
        self.assertEqual(p.ne[0], 0.)
        self.assertAlmostEqual((light-out)[0]*1e-12, p.absorbed[0])
        self.assertLess(p.results(np.ones(1))['energy_error'], 1e-10)

    def test_repeated_planes_and_holdoff(self):
        rows = [dict(sound=1., gruneisen=1., strength_MPa=1., bond_MPa=1.)]*3
        w = stackwave.StackRelease(rows, (1, 6), np.full(6, 1e-12), np.ones(6), 2,
                                   dict(limit=2, delay_ps=3.))
        m = np.ones((1, 6))
        def step(cell=None):
            w.forward.fill(0.)
            w.backward.fill(0.)
            if cell is not None:
                w.forward[0, cell-1] = -2e6
            mask = w.advance(0., 1e-12, m, np.zeros_like(m))
            m[mask] = 0.
        step(2)
        step(4)
        self.assertEqual(w.count[0], 1)
        step(4)
        step(4)
        self.assertEqual(w.count[0], 1)
        step()
        step(4)
        step(5)
        d = w.results(np.array([1e-12]))
        self.assertEqual([r['plane'] for r in d['events']], [2, 4])
        self.assertEqual([b['detached_um2'] for b in d['bonds']], [1., 1.])
        self.assertEqual(m.sum(), 2.)
        self.assertEqual(sum(r['mass_pg'] for r in d['events']), 4000.)

    def test_many_events_one_layer(self):
        spec, opt = config()
        spec['layers'] = spec['layers'][:1]
        opt['process'] = opt['process'][:1]
        opt['effects'] = dict(spall=dict(sound=5000, gruneisen=1., strength_MPa=100,
                                         repeat=dict(limit=6, delay_ps=30)))
        a = processing.solve(spec, opt, ignore)
        s = a['effects']['stack']
        self.assertTrue(s['events'])
        self.assertAlmostEqual(sum(x['mass_pg'] for x in s['events']), a['effects']['spall_pg'])
        self.assertFalse(s['bonds'])
        self.assertLess(a['energy_error'], 1e-9)

    def test_coupled_events_spray_and_charge(self):
        spec, opt = config()
        opt['laser']['cool'] = 1.2
        layers = opt['effects']['spall']['layers']
        layers[0]['strength_MPa'], layers[1]['strength_MPa'] = 350, 100
        result = processing.solve(spec, opt, ignore)
        data = result['effects']
        self.assertGreater(max(data['stack']['counts']), 1)
        self.assertAlmostEqual(sum(d['mass_pg'] for d in data['stack']['events']), data['spall_pg'])
        cloud = data['spray']
        self.assertEqual(cloud['added_uJ'], 0.)
        self.assertEqual(len(cloud['frames']), 13)
        self.assertAlmostEqual(cloud['mass_pg'], cloud['attached_pg']+cloud['unresolved_pg']+
                               cloud['frames'][-1]['detached_pg'])
        fractions = np.array(data['plume']['kinetic']['history'])[:, 3:]
        sums = fractions.sum(axis=1)
        self.assertTrue(np.any(sums > 0))
        np.testing.assert_allclose(sums[sums > 0], 100.)
        for err in (data['mass_error'], data['plume']['energy_error'],
                    result['optical_error'], result['energy_error']):
            self.assertLess(err, 1e-8)

    def test_validation_and_budget(self):
        spec, opt = config()
        request = dict(project=spec, options=opt)
        full = capacity.estimate('processing', request)
        self.assertEqual(full['vram'], 0)
        for limit in ('ram', 'disk'):
            info = dict(ram=2**35, disk=2**35, host=None, notes=[], errors=[])
            info[limit] = 0
            with patch.object(capacity, 'metrics', return_value=info), patch.object(server, 'launch_study') as start:
                self.assertRaises(capacity.Blocked, server.api, 'processing', request)
                start.assert_not_called()
        opt['effects']['flow']['model'] = 'ns'
        basic = capacity.estimate('processing', request)
        for key in ('ram', 'disk'):
            self.assertGreater(full[key], basic[key])
        opt['effects']['spall']['repeat']['limit'] = 1.5
        self.assertRaises(ValueError, surface.parameters, opt, 2)
        opt['effects'].pop('spall')
        opt['effects']['plasma']['third_eV'] = 1.
        self.assertRaises(ValueError, surface.parameters, opt, 2)
