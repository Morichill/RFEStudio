"""Conservation and analytic limits for adaptive gas and 3D line transfer."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.constants import atomic_mass

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gas_grid import Grid, overlap
from spatial import transfer, line_profile, bins
from tests.test_volume_plume import gas, volume_case, ignore
import capacity
import processing


def spatial_case():
    s, o = volume_case()
    o['coupled']['volume']['spatial'] = dict(strength=2, interval=12,
                                             lines=[[288.15771, .08, 800, 0]])
    return s, o


class SpatialTests(unittest.TestCase):
    def test_remap_weights(self):
        a = np.arange(6.)
        b = np.array([0., 2., 2.1, 2.2, 4., 5.])
        w = overlap(a, b)
        np.testing.assert_allclose(w@np.ones(5), 1.)
        np.testing.assert_allclose(np.diff(b)@w, np.diff(a))

    def test_density_gradient_moves_all_axes(self):
        g = gas()
        grid = g.grid = Grid(g.shape, g.spacing, 2., 10)
        g.mass[62] = 1e-5
        g.eh[62] = .4
        g.pop[62, 0] = g.mass[62]/g.atom
        g.state()
        grid.adapt(g)
        self.assertTrue(grid.history)
        for axis in grid.edges:
            self.assertLess(np.diff(axis).min(), 2e-6)
            self.assertAlmostEqual(axis[-1]*1e6, 10.)
        u = np.arange(25.)
        np.testing.assert_allclose(grid.surface(u)@grid.face, u.sum()*grid.area)
        np.testing.assert_allclose(grid.surface(u, reverse=True).sum()*grid.area, u@grid.face)

    def test_remap_energy_and_momentum(self):
        rng = np.random.default_rng(33)
        g = gas()
        g.mass = rng.random(125)*1e-4
        g.pop[:, 1] = g.mass/g.atom
        g.speed = rng.random(125)*1e3
        g.momentum[:, 0] = g.speed*g.mass
        g.ee, g.eh = rng.random((2, 125))
        g.state()
        def totals():
            return g.area@np.column_stack((g.pop, g.momentum, g.u+.5*g.mass*g.speed**2))
        before = totals()
        grid = Grid(g.shape, g.spacing, 3., 8)
        grid.adapt(g)
        np.testing.assert_allclose(totals(), before, rtol=1e-13)

    def test_six_neighbours(self):
        grid = Grid((3, 3, 3), (1., 1., 1.), 0., 8)
        source = np.zeros((1, 27))
        source[0, 13] = 1.
        alpha = np.full_like(source, np.log(2.))
        heat, returned, leak = transfer(grid, alpha, source, np.zeros((1, 9)),
                                       np.ones(1), np.ones(9), None)
        self.assertAlmostEqual(heat[0, 13], -3.)
        np.testing.assert_allclose(heat[0, [4, 10, 12, 14, 16, 22]], .25)
        self.assertAlmostEqual(returned.sum(), .25)
        np.testing.assert_allclose(leak[:, 0], [.5, .5, .25])
        self.assertAlmostEqual(heat.sum()+returned.sum()+leak.sum(), 0.)

    def test_nonuniform_beer_law(self):
        grid = Grid((4, 3, 3), (1., 1., 1.), 0., 8)
        grid.edges = [np.array([0., .5, 1., 3.]), np.array([0., 2., 2.8, 3.]),
                      np.array([0., .1, 1., 1.5, 4.])]
        grid.update()
        alpha = np.full((1, 36), .5)
        heat, _, leak = transfer(grid, alpha, alpha*0., np.ones((1, 9)),
                                 np.ones(1), np.ones(9), None)
        self.assertAlmostEqual(leak[2, 0], 9*np.exp(-2))
        self.assertAlmostEqual(float((heat@np.tile(grid.face, 4))[0])+leak.sum(), 9.)

    def test_profile_lorentz_and_doppler(self):
        x = np.linspace(-1., 1., 201)
        w = np.full_like(x, .01)
        profile = line_profile(x, w, 400., .02, 28*atomic_mass, np.array([0., 3e5]))
        np.testing.assert_allclose(w@profile, 1.)
        self.assertAlmostEqual(profile[99, 0]/profile[100, 0], .5)
        self.assertLess(profile[100, 1], profile[100, 0])
        np.testing.assert_allclose(profile, profile[::-1])

    def test_spatial_limits(self):
        s, o = spatial_case()
        cfg = o['coupled']['volume']
        params = cfg['spatial']
        request = dict(project=s, options=o)
        large = capacity.estimate('processing', request)
        for k, value in [('strength', 5), ('interval', 0), ('lines', [[500., 0., 1., 0]]),
                         ('lines', [[10., .01, 10., 4]])]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                bins(dict(cfg, spatial={**params, k: value}), 25)
        with self.assertRaises(ValueError):
            bins(dict(cfg, nz=32), 484)
        del cfg['spatial']
        base = capacity.estimate('processing', request)
        self.assertGreater(large['ram'], base['ram'])
        self.assertGreater(large['disk'], base['disk'])

    def test_coupled_adaptation_and_lines(self):
        s, o = spatial_case()
        r = processing.solve(s, o, ignore)
        p = r['plasma']
        spec = p['spectrum']
        self.assertLess(max(r['energy_error'], p['energy_error'], p['volume']['mass_error'], spec['error']), 1e-10)
        self.assertGreater(len(p['volume']['grid']['history']), 1)
        self.assertAlmostEqual(sum(spec['leakage_uJ']), r['budget_uJ']['radiation'])
        self.assertTrue(all(x > 0 for x in spec['leakage_uJ']))
        self.assertGreater(len(spec['lines'][0]['samples']), 20)
        cfg = o['coupled']['volume']['spatial']
        cfg['lines'][0][2] = 0.
        reference = processing.solve(s, o, ignore)
        self.assertNotEqual(reference['budget_uJ']['radiation'], r['budget_uJ']['radiation'])
