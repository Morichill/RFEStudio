"""Photon number, energy partition, line profiles and CR transport limits."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.constants import h, c, e, k

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capacity
import processing
from excitation import Excitation
from octree import Octree
from photo import Channels, cross_section, laser_channels
from spatial import bins, line_profile
from tests.test_multilevel import case, gas, ignore


def example():
    spec, opts, cfg = case()
    cfg.update(pump=True, photo=[1e-21, 5e-22, 2e-22],
               rates=[[100, .02, .0005], [10000, .05, .00025], [1e6, .09, .00003]])
    return spec, opts, cfg


def sample():
    _, _, cfg = example()
    g = gas()
    g.cfg['opacity'] = 0.
    g.grid = Octree(g.shape, g.spacing, cfg, 4)
    g.local = True
    g.cr = Excitation(cfg, len(g.mass))
    g.pop[:, 0] = 2e19
    g.mass = g.pop.sum(axis=1)*g.atom
    g.cr.reconcile(g.pop)
    g.state()
    return g


class PhotoTests(unittest.TestCase):
    def test_threshold(self):
        cut = h*c*1e9/(8*e)
        np.testing.assert_allclose(cross_section(np.array([cut*2, cut, cut/2, np.inf]), 8, 1e-21),
                                   [0., 1e-21, 1.25e-22, 0.], atol=0.)
        g = sample()
        out, _ = g.optics(np.ones(25), 1.)
        np.testing.assert_allclose(out, 1.)
        self.assertFalse(g.cr.events.any())

    def test_direct_beer_and_photoelectron(self):
        g = sample()
        photon = 1.25*g.threshold[0]*e
        g.omega = 2*np.pi*photon/h
        out, _ = g.optics(np.ones(25), 1.)
        expected = np.exp(-5*2e19*1e-21/1.25**3)
        np.testing.assert_allclose(out, expected)
        np.testing.assert_allclose(g.absorbed, g.u, rtol=1e-12)
        np.testing.assert_allclose(g.ee, .2*g.absorbed)
        np.testing.assert_allclose(g.pop[:, 1], g.absorbed/photon)
        np.testing.assert_allclose(g.cr.values[:, 0], g.pop[:, 0])
        self.assertAlmostEqual(g.cr.events[0]*photon/(25*g.grid.area), 1.-expected)

    def test_resonance(self):
        g = sample()
        energy = g.cr.energy[1]
        g.omega = 2*np.pi*energy/h
        out, _ = g.optics(np.full(25, .001), 1.)
        self.assertLess(out.max(), .001)
        np.testing.assert_allclose(g.cr.values[:, 1]*energy, g.absorbed, rtol=1e-12)
        np.testing.assert_allclose(g.cr.values.sum(axis=1), g.pop[:, 0])
        self.assertFalse(g.ee.any())
        g.cr.values[:] = [5e18, 1.5e19]
        np.testing.assert_allclose(laser_channels(g).opacity(np.zeros((1, 125))), 0.)

    def test_saturation_retransmits(self):
        g = sample()
        g.omega = 2*np.pi*g.cr.energy[1]/h
        out, _ = g.optics(np.full(25, 1e6), 1.)
        self.assertGreater(g.cr.saturated, 0)
        self.assertTrue(np.all(g.cr.values[:, 1] <= .75*g.pop[:, 0]))
        self.assertGreater(out.min(), 999000.)
        np.testing.assert_allclose(g.grid.area*(1e6-out).sum(), g.area@g.cr.stored(), rtol=1e-9)

    def test_multicharge(self):
        g = sample()
        g.pop[:] = [1e19, 6e18, 3e18, 1e18]
        g.cr.reconcile(g.pop)
        g.state()
        old = g.u.copy()
        channels = Channels(g, np.array([10., 50., 120.]))
        absorbed = channels.accept(np.ones((3, 125)))
        np.testing.assert_allclose(g.u-old, absorbed, rtol=1e-11)
        np.testing.assert_allclose(g.pop.sum(axis=1), 2e19)
        self.assertTrue(np.all(g.cr.events[:3] > 0))

    def test_temperature_and_detailed_balance(self):
        g = sample()
        cr = g.cr
        np.testing.assert_allclose(cr.coefficient(1, [10, 1000, 1e8]), [.02, .035, .09])
        t, ne, dt = np.full(125, 1e5), np.full(125, 1e20), 1e-9
        values, _ = cr.solve(t, ne, dt)
        down = 8.629e-12*1e20*.07/(3*np.sqrt(1e5))
        up = down*3*np.exp(-cr.energy[1]/(k*1e5))
        np.testing.assert_allclose(values[:, 1]/2e19, up*dt/(1+dt*(up+down+2.79e7)))

    def test_stark_lorentz(self):
        cr = sample().cr
        widths = cr.width(0, np.array([100., 100., 100.]), np.array([0., 1e23, 2e23]))
        np.testing.assert_allclose(widths, [.08, .0805, .081])
        x = np.array([0., .04, .04025, .0405])
        phi = line_profile(x, np.ones(4), 197., widths, 1., np.zeros(3))
        np.testing.assert_allclose(phi[0], 2*np.diag(phi[1:]))
        np.testing.assert_allclose(phi.sum(axis=0), 1.)

    def test_resources(self):
        spec, opts, cfg = example()
        vol = opts['coupled']['volume']
        energy = [8., 16., 32.]
        edges = bins(vol, 25, energy)
        for v in energy:
            self.assertLess(np.min(abs(edges-h*c*1e9/(v*e))), 1e-10)
        def estimate():
            return capacity.estimate('processing', dict(project=spec, options=opts))
        before = estimate()
        del cfg['photo']
        self.assertLess(estimate()['ram'], before['ram'])
        for field, value in [('photo', [-1, 0, 0]), ('rates', [[100, 1, 0], [100, 2, 0]]),
                             ('rates', [[100, 1], [200, 1]]), ('pump', 1)]:
            old = cfg.get(field)
            cfg[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                estimate()
            cfg.pop(field)
            if old is not None:
                cfg[field] = old

    def test_diffuse_coupling(self):
        spec, opts, _ = example()
        r = processing.solve(spec, opts, ignore)
        p = r['plasma']
        self.assertLess(max(r['energy_error'], p['energy_error'], p['spectrum']['error'],
                            p['volume']['mass_error']), 1e-9)
        q = p['kinetic']['excitation']['photons']
        self.assertTrue(np.all(np.array(q['ionized']+q['pumped']+q['stark_nm']) > 0.))
        self.assertEqual(len(q['history']), len(p['history']))
        self.assertTrue(np.all(np.diff(q['history'], axis=0) >= 0))
