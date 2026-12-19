"""Multilevel gas, phase function and time-dependent excitation limits."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.constants import k

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capacity
import processing
from angular import Ordinates, directions, phase_matrix
from excitation import Excitation
from octree import Octree
from tests.test_angular import angular_case
from tests.test_volume_plume import gas, ignore


def case():
    spec, opts = angular_case()
    cfg = opts['coupled']['volume']['spatial']['angular']
    cfg.update(depth=2, parents=12, g=.55, upsilon=[.05])
    return spec, opts, cfg


def atom(strength=1., rate=1e8):
    return Excitation(dict(transitions=[[0., 10000., 1, 3, rate, 0, .04]],
                           upsilon=[strength]), 1)


class MultilevelTests(unittest.TestCase):
    def test_three_levels_and_merging(self):
        _, _, cfg = case()
        cfg.update(depth=3, parents=48)
        g = gas()
        m = Octree(g.shape, g.spacing, cfg, 4)
        g.cr = Excitation(cfg, m.n)
        g.pop[62, 0] = 1e17
        g.mass = g.pop.sum(axis=1)*g.atom
        g.cr.values[62] = [8e16, 2e16]
        g.eh[62] = .1
        g.state()
        before = g.area@g.u
        m.adapt(g)
        self.assertEqual(m.scale.min(), 1/8)
        self.assertLessEqual(len(m.marks), 48)
        ids = ~m.open
        sizes = m.scale[m.a[ids]]/m.scale[m.b[ids]]
        self.assertTrue(np.all((sizes >= .5) & (sizes <= 2.)))
        np.testing.assert_allclose(g.area@g.u, before, rtol=1e-12)
        np.testing.assert_allclose(g.area@g.cr.values, [8e16, 2e16]*np.array(m.area))
        m.remap(g, set())
        self.assertEqual(m.n, 125)
        np.testing.assert_allclose(g.area@g.u, before, rtol=1e-12)
        np.testing.assert_allclose(g.cr.values[62], [8e16, 2e16])

    def test_multilevel_beer(self):
        _, _, cfg = case()
        g = gas()
        m = Octree(g.shape, g.spacing, cfg, 4)
        g.pop[:, 0] = 2e-5/g.atom
        g.mass.fill(2e-5)
        g.eh[62] = .7
        g.state()
        m.adapt(g)
        self.assertLessEqual(m.scale.min(), .25)
        out, _ = m.optics(g, np.ones(25), 1.)
        np.testing.assert_allclose(out, np.exp(-1e-4*g.cfg['opacity']))
        np.testing.assert_allclose(g.area@g.absorbed, (1-out).sum()*m.area)

    def test_angular_band_independence(self):
        from tests.test_angular import tree
        rng = np.random.default_rng(181)
        grid = tree(3, 1.)
        grid.build(np.arange(27) == 4)
        for count in (8, 24):
            op = Ordinates(grid, count, -.4)
            alpha = rng.random((grid.n, 5))
            scatter = rng.random(grid.n)
            emitted = rng.random(alpha.shape)
            surface = rng.random((len(op.bottom), 5))
            eps, cover = rng.random(5), rng.random(len(op.bottom))
            result = op.solve(alpha, scatter, emitted, surface, eps, cover)
            for b in range(5):
                ids = slice(b, b+1)
                one = op.solve(alpha[:, ids], scatter, emitted[:, ids], surface[:, ids], eps[ids], cover)
                for batch, single in zip(result[:3], one[:3]):
                    np.testing.assert_allclose(batch[:, ids], single, atol=1.e-10, rtol=1.e-10)

    def test_anisotropy(self):
        for m in (8, 24):
            mu = directions(m)
            for g in (-.95, -.3, 0., .67, .95):
                p = phase_matrix(mu, g)
                self.assertTrue(np.all(p >= 0))
                np.testing.assert_allclose(p.sum(axis=0), 1.)
                np.testing.assert_allclose(p, p.T)
                np.testing.assert_allclose(np.einsum('ij,ik->jk', p, mu), g*mu, atol=1e-12)

    def test_backscatter_and_conservation(self):
        grid = Octree((2, 2, 2), (1.,)*3, dict(parents=0, threshold=.5), 4)
        returned = []
        for g in (-.6, 0., .6):
            op = Ordinates(grid, 24, g)
            zero = np.zeros((8, 1))
            heat, down, leak, _ = op.solve(zero, np.ones(8), zero, np.ones((4, 1)),
                                           np.ones(1), np.ones(4))
            self.assertFalse(heat.any())
            self.assertAlmostEqual(down.sum()+leak.sum(), 4., places=9)
            returned.append(down.sum())
        self.assertGreater(returned[0], returned[1])
        self.assertGreater(returned[1], returned[2])

    def test_spontaneous_decay_converges(self):
        p = SimpleNamespace(temp=np.array([0.]), ne=np.array([0.]), ee=np.zeros(1), length=np.ones(1))
        errors = []
        for steps in (8, 16, 32):
            cr = atom()
            cr.values[0, 1] = 1.
            radiated = 0.
            for _ in range(steps):
                cr.step(p, 1e-8/steps)
                radiated += cr.values[0, 1]/steps
            self.assertAlmostEqual(cr.values.sum(), 1.)
            self.assertAlmostEqual(cr.values[0, 1]+radiated, 1.)
            errors.append(abs(cr.values[0, 1]-np.exp(-1.)))
        self.assertLess(errors[2], errors[0]/3.5)

    def test_collision_balance_and_electron_budget(self):
        p = SimpleNamespace(temp=np.array([1e4]), ne=np.array([1e22]), ee=np.array([1.5*k*1e26]), length=np.ones(1))
        cr = atom(rate=0.)
        cr.values[0, 0] = 1e17
        for _ in range(8):
            cr.step(p, 1e-7)
        expected = 3*np.exp(-cr.energy[1]/(k*p.ee[0]/(1.5*k*1e22)))
        self.assertAlmostEqual(cr.values[0, 1]/cr.values[0, 0], expected)
        self.assertAlmostEqual(float((p.ee+cr.stored())[0]), 1.5*k*1e26)
        cr = atom()
        cr.values[0, 0] = 1e24
        cr.step(p, 1e-8)
        self.assertGreater(p.ee[0], 0.)
        self.assertLess(p.ee[0], 1.5*k*1e26)

    def test_multiple_lines_and_charges(self):
        cr = Excitation(dict(transitions=[[0, 9000, 1, 3, 1e7, 0, .05],
                                          [9000, 22000, 3, 5, 4e7, 0, .05],
                                          [0, 17000, 3, 2, 3e7, 1, .05]],
                             upsilon=[.5, .9, .2]), 2)
        ions = np.array([[1e21, 1e20, 0., 0.], [2e20, 3e20, 0., 0.]])
        cr.reconcile(ions)
        p = SimpleNamespace(ne=ions[:, 1], length=np.ones(2), ee=1.5*k*ions[:, 1]*18000)
        initial = p.ee.copy()
        dt = 1e-8
        cr.step(p, dt)
        photons = sum(dt*rate*cr.values[:, j]*(cr.energy[j]-cr.energy[i])
                      for i, j, gl, gu, rate, u in cr.edges)
        np.testing.assert_allclose(p.ee+cr.stored()+photons, initial, rtol=1e-12)
        for z, indices in cr.groups.items():
            np.testing.assert_allclose(cr.values[:, indices].sum(axis=1), ions[:, z])
        self.assertTrue((cr.values > 0).all())

    def test_charge_loss(self):
        cr = atom()
        cr.values[0] = [400, 100]
        stored = cr.stored()
        returned = cr.reconcile(np.array([[250., 250., 0., 0.]]))
        np.testing.assert_allclose(returned, .5*stored)
        cr.reconcile(np.array([[500., 0., 0., 0.]]))
        np.testing.assert_allclose(cr.values[0], [450, 50])

    def test_input_and_capacity(self):
        spec, opts, cfg = case()
        def estimate():
            return capacity.estimate('processing', dict(project=spec, options=opts))
        before = estimate()
        cfg['depth'] = 3
        self.assertGreater(estimate()['ram'], before['ram'])
        for name, invalid in [('depth', 4), ('g', 1.), ('upsilon', []), ('upsilon', [-1.]),
                              ('transitions', [[0, 90000, 1, 3, 100., 0, .08]])]:
            old = cfg[name]
            cfg[name] = invalid
            with self.subTest(name=name), self.assertRaises(ValueError):
                estimate()
            cfg[name] = old

    def test_coupled_cr(self):
        spec, opts, _ = case()
        r = processing.solve(spec, opts, ignore)
        p = r['plasma']
        s, v = p['spectrum'], p['volume']
        self.assertLess(max(p['energy_error'], v['mass_error'], r['energy_error'], s['error']), 1e-9)
        self.assertEqual(s['angular']['populations'], 'CR')
        self.assertEqual(min(row[-1] for row in v['grid']['amr']['cells']), 1)
        excitation = p['kinetic']['excitation']
        self.assertGreater(excitation['remaining_pJ'], 0.)
        self.assertEqual(len(excitation['history']), len(p['history']))
        self.assertGreater(s['lines'][0]['spontaneous_pJ'], 0.)
