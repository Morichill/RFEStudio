"""Analytic and conservative checks for 3D gas, Planck bands and viscous heating."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.constants import h, c, k
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capacity
import coupled
import particle_cpu
import processing
import radiation
import spectral
from volume_plume import VolumePlume, fluxes
from tests.test_coupled import case, ignore


def volume_case(side=5):
    spec, options = case(side)
    options['effects']['plasma']['length_nm'] = 2000
    options['coupled']['volume'] = dict(nz=5, bands=[[400, 3000, .4], [900, 2000, .5],
                                                    [3000, 1000, .6], [0, 500, .7]])
    return spec, options


def gas():
    return VolumePlume(volume_case()[1]['effects']['plasma'], 5, 5, 600., 2e-6)


class VolumeTests(unittest.TestCase):
    def test_planck_integral(self):
        temp = np.array([300., 3000., 1e4, 5e4])
        edges = np.array([400., 900., 3000., 0.])
        bands = spectral.fractions(temp, edges)
        np.testing.assert_allclose(bands.sum(axis=0), 1.)
        self.assertTrue((bands >= 0).all())
        for i, t in enumerate(temp):
            a, b = h*c*1e9/(k*t*edges[1::-1])
            value = quad(lambda x: x**3/np.expm1(x), a, b)[0]*15/np.pi**4
            self.assertAlmostEqual(value, bands[1, i], delta=3e-7)

    def test_multigroup_grey_limit(self):
        g = gas()
        g.heavy[:] = 1600.
        g.mass[:] = 2e-4
        g.eh[:] = 1e4
        t = np.full(25, 1100.)
        present = np.arange(25) > 2
        bands = spectral.Spectrum([[750, 200, .3], [0, 200, .3]], 5, 25, 300., 1., None)
        a = bands.exchange(g, t, t, 1e-8, present)
        b = radiation.exchange(np.full(25, .2), t, np.full(25, 1600.), 300., .3, 1e-8, t, t, present)
        for j, values in enumerate(a):
            np.testing.assert_allclose(values.reshape(-1, 25).sum(axis=0), b[j], atol=1e-15)
        emission, returned, net, escape = bands.totals
        np.testing.assert_allclose(emission-returned, net+escape, atol=1e-14)

    def test_uniform_flow_interior(self):
        u = np.ones((5, 5, 5, 10))
        v = np.full((5, 5, 5, 3), .25)
        p = np.ones((5, 5, 5))
        out, loss = fluxes(u, v, p, p, (1., 2., 3.), .02)
        np.testing.assert_allclose(out[1:-1, 1:-1, 1:-1], 1.)
        np.testing.assert_allclose(out[..., :4].sum(axis=(0, 1, 2))+loss[:4], 125.)
        self.assertAlmostEqual(out[..., 7].sum()+loss[7], 125.)

    def test_isotropic_puff(self):
        g = gas()
        j = 62
        g.mass[j] = 1e-5
        g.pop[j] = g.mass[j]/g.atom*np.array([.7, .3, 0., 0.])
        g.eh[j], g.ee[j] = 1., .1
        g.transport(1e-11)
        adjacent = j+np.array([-25, -5, -1, 1, 5, 25])
        self.assertTrue(np.all(g.mass[adjacent] > 0))
        np.testing.assert_allclose(g.mass[adjacent], g.mass[adjacent[0]])
        np.testing.assert_allclose(g.pop[adjacent, 1]*g.atom/g.mass[adjacent], .3)
        np.testing.assert_allclose(g.momentum.sum(axis=0), 0., atol=1e-18)
        self.assertGreater(g.momentum[j+25, 2], 0.)
        self.assertAlmostEqual((g.eh+g.ee+.5*g.mass*g.speed**2).sum(), 1.1)

    def test_beer_column(self):
        g = gas()
        g.mass[:] = .01/(g.nz*g.cfg['opacity'])
        leaving, _ = g.optics(np.ones(25), .2)
        np.testing.assert_allclose(leaving, np.exp(-.01))
        np.testing.assert_allclose(g.pending.reshape(5, 25).sum(axis=0), .2*(-np.expm1(-.01)))

    def test_viscous_energy(self):
        p = np.ones((3, 16))
        p[:, :3] = np.eye(3)
        p[:, 4:7] = [[1., 2., 0.], [-2., 0., 0.], [0., 0., 0.]]
        p[:, 15] = [1., 2., 3.]
        p[2, 11] = 0.  # fixed solid neighbour
        v = p[:, 4:7].copy()
        mass = p[:, 15]
        rates = particle_cpu.evaluate(p, case()[1]['effects']['flow'], 1.)
        heat = coupled.dissipate(v, mass, rates, .3/rates[:, 11].max())
        self.assertTrue((heat >= 0).all())
        self.assertGreater(heat.sum(), 0.)
        self.assertAlmostEqual(heat.sum(), .5*mass@np.sum(p[:, 4:7]**2-v**2, axis=1))
        p[:, 4:7] = 0.
        self.assertFalse(particle_cpu.evaluate(p, case()[1]['effects']['flow'], 1.)[:, 10].any())

    def test_spectral_grid_limits(self):
        spec, opt = volume_case()
        for cfg in [None, dict(nz=1), dict(nz=10, bands=[[0, 2, .5]]),
                    dict(nz=5, bands=[[1, 1, 1], [0, -1, .1]]),
                    dict(nz=4, bands=[[600, 1, .1], [400, 2, .1], [0, 0, 1]])]:
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                capacity.estimate('processing', dict(project=spec, options=dict(opt, coupled=dict(opt['coupled'], volume=cfg))))
        req = dict(project=spec, options=opt)
        full = capacity.estimate('processing', req)
        del opt['coupled']['volume']
        basic = capacity.estimate('processing', req)
        self.assertGreater(full['ram'], basic['ram'])
        self.assertGreater(full['disk'], basic['disk'])

    def test_full_feedback(self):
        spec, opt = volume_case()
        r = processing.solve(spec, opt, ignore)
        plume = r['plasma']
        self.assertLess(max(plume['energy_error'], r['energy_error'], plume['volume']['mass_error']), 1e-10)
        self.assertAlmostEqual(plume['volume']['remaining_pg']+plume['volume']['escaped_pg'], r['history'][-1][4])
        self.assertGreater(r['history'][-1][-1], 0.)
        self.assertEqual(-r['budget_uJ']['viscous_input'], r['history'][-1][-1])
        self.assertGreater(plume['absorbed_uJ'], 0.)
        bands = np.array(plume['spectrum']['bands'])
        self.assertAlmostEqual(bands[:, -1].sum(), r['budget_uJ']['radiation'])
        self.assertGreater(bands[:, 4].sum(), 0.)
        self.assertTrue(np.all(np.max(np.abs(np.array(plume['volume']['fields'])[:, 6:]), axis=0) > 0.))
