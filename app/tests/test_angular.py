"""Independent limits for octree gas, angular radiation and atomic lines."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.constants import h, k, c

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capacity
import processing
from angular import Ordinates, directions, populations, einstein
from octree import Octree
from spatial import bins
from tests.test_volume_plume import gas, volume_case, ignore


def angular_case():
    spec, options = volume_case()
    cfg = dict(directions=8, parents=6, threshold=.15, scatter=500,
               transitions=[[0, 50566.414, 1, 3, 2.79e7, 0, .08]])
    options['coupled']['volume']['spatial'] = dict(angular=cfg, strength=0, interval=12, lines=[])
    return spec, options


def tree(n=5, d=2e-6):
    return Octree((n,)*3, (d,)*3, dict(parents=1, threshold=.3), 4)


class AngularTests(unittest.TestCase):
    def test_split_merge(self):
        m, g = tree(), gas()
        g.pop[:, 1] = 1e16
        g.mass = g.pop.sum(axis=1)*g.atom
        g.eh[62] = 1.
        g.state()
        m.adapt(g)
        self.assertEqual(m.n, 132)
        self.assertEqual(np.sum(m.volume < 2e-18), 8)
        np.testing.assert_allclose(g.eh@g.area, 4e-12)
        g.momentum[:, 1] = np.linspace(-1., 1., m.n)*g.mass*1000
        g.speed = np.linalg.norm(g.momentum, axis=1)/g.mass
        def sums():
            return np.sum(np.column_stack((g.pop, g.momentum,
                          g.u+.5*g.mass*g.speed**2))*g.area[:, None], axis=0)
        before = sums()
        m.remap(g, np.zeros(125, bool))
        self.assertEqual(m.n, 125)
        np.testing.assert_allclose(sums(), before, rtol=2e-13, atol=1e-28)

    def test_internal_flux_and_wall(self):
        m = tree(3, 1.)
        m.build(np.arange(27) == 13)
        u = np.zeros((m.n, 10))
        u[:, [0, 7, 9]] = m.length[:, None]*[1., 1.5, 1.5]
        result, lost = m.transport(u, np.zeros((m.n, 3)), m.length, np.full(m.n, np.sqrt(5/3)), .1, None)
        np.testing.assert_allclose(result[m.split[m.parent]], u[m.split[m.parent]], atol=1e-15)
        np.testing.assert_allclose(lost[0], 5*9*.05*np.sqrt(5/3))
        np.testing.assert_allclose(np.sum((u-result)*m.weight[:, None], axis=0)[[0, 7]], lost[[0, 7]])

    def test_laser_column(self):
        m, g = tree(), gas()
        g.mass.fill(2e-5)
        g.pop[:, 0] = g.mass/g.atom
        m.remap(g, np.arange(125) == 62)
        incident = np.arange(25.)+1
        out, _ = m.optics(g, incident, 1.)
        np.testing.assert_allclose(out, incident*np.exp(-1e-4*g.cfg['opacity']))
        np.testing.assert_allclose(g.absorbed@g.area, (incident-out).sum()*m.area)

    def test_quadrature_moments(self):
        for count in (8, 24):
            mu = directions(count)
            np.testing.assert_allclose(np.sum(mu**2, axis=1), 1.)
            np.testing.assert_allclose(mu.mean(axis=0), 0., atol=1e-15)
            np.testing.assert_allclose(np.einsum('ij,ik->jk', mu, mu)/count, np.eye(3)/3, atol=1e-15)

    def test_one_cell_absorber(self):
        op = Ordinates(tree(1, 1.), 8)
        heat, down, leak, _ = op.solve(np.array([[2.]]), np.zeros(1), np.zeros((1, 1)),
                                       np.ones((1, 1)), np.ones(1), np.ones(1))
        self.assertAlmostEqual(heat.item(), 2/(2+np.sqrt(3.)))
        self.assertEqual(down.item(), 0.)
        np.testing.assert_allclose(leak, (1-heat.item())/3)

    def test_conservative_scattering(self):
        m = tree(3, 1.)
        m.build(np.arange(27) == 4)
        op = Ordinates(m, 24)
        blank = np.zeros((m.n, 1))
        args = (blank, op.area[:, None], np.ones(1), np.ones(len(op.area)))
        heat, back, leak, _ = op.solve(blank, np.ones(m.n), *args)
        self.assertFalse(heat.any())
        self.assertGreater(back.sum(), 0.)
        self.assertAlmostEqual(back.sum()+leak.sum(), 9., places=9)
        self.assertEqual(op.solve(blank, np.zeros(m.n), *args)[1].sum(), 0.)
        with self.assertRaises(InterruptedError):
            op.solve(blank, np.ones(m.n), *args, progress=lambda: (_ for _ in ()).throw(InterruptedError()))

    def test_partition_and_kirchhoff(self):
        rows = [[0, 20000, 1, 3, 2e7, 0, .1], [20000, 30000, 3, 5, 1e7, 0, .2]]
        t = np.array([4000., 9000.])
        states = populations(rows, np.full((2, 4), 1e22), t)
        np.testing.assert_allclose(sum(states.values()), 1e22)
        lam = 500e-9
        x = h*c/(k*t*lam)
        np.testing.assert_allclose(states[0, 20000]/states[0, 0], 3*np.exp(-x))
        power, alpha = einstein(rows[0], states)
        np.testing.assert_allclose(power/(4*np.pi*alpha), 2*h*c*c/lam**5/np.expm1(x)*1e-9)

    def test_validation_and_reserve(self):
        spec, o = angular_case()
        cfg = o['coupled']['volume']
        control = cfg['spatial']['angular']
        request = dict(project=spec, options=o)
        before = capacity.estimate('processing', request)
        control['directions'] = 24
        self.assertGreater(capacity.estimate('processing', request)['ram'], before['ram'])
        with self.assertRaises(ValueError):
            bins(cfg, 400)
        for field, value in [('parents', -1), ('threshold', 0), ('scatter', -1), ('directions', 9),
                             ('transitions', control['transitions']*2),
                             ('transitions', [[1, 20000, 1, 3, 1e7, 0, .1]])]:
            saved = control[field]
            control[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                bins(cfg, 25)
            control[field] = saved

    def test_coupled_octree(self):
        spec, options = angular_case()
        r = processing.solve(spec, options, ignore)
        p = r['plasma']
        s, v = p['spectrum'], p['volume']
        self.assertLess(max(p['energy_error'], v['mass_error'], r['energy_error'], s['error']), 1e-9)
        self.assertGreater(len(v['grid']['history']), 1)
        self.assertEqual(125+7*len(v['grid']['amr']['split']), len(v['fields']))
        self.assertGreater(s['lines'][0]['spontaneous_pJ'], 0.)
        self.assertAlmostEqual(sum(s['leakage_uJ']), r['budget_uJ']['radiation'])
