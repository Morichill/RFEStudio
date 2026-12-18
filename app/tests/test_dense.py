"""Independent limits of screening, thermal EOS, recombination and radiation."""
import sys
from pathlib import Path
import unittest

import numpy as np
from scipy.constants import e, k, h, c, epsilon_0, m_e
from scipy.integrate import quad
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dense
import adas
from excitation import Excitation
from tests.test_continuum import parse, atomic_case, prepared, capacity
from spatial import bins


def synthetic():
    # Unit-test fixture with an affine function in log density and log T.
    return ('3 2 2 1 3 /TEST\n----------\n16 20\n-1 1\n'+
            ''.join(f'-----/ IGRD=1 / IPRT=1 / Z1={z} /\n-14 -12\n-12 -10\n' for z in (1, 2, 3)))


def acd():
    return parse({'acd00_li.dat': synthetic()})['adas']


def gas_with_adas():
    g = prepared()
    cfg = atomic_case()[2]
    del cfg['capture'], cfg['ipd']
    cfg['dense'] = dict(screen='ek', nuclear=3, adas=acd(), fermi=True)
    g.cr = Excitation(cfg, len(g.ne))
    g.cr.reconcile(g.pop)
    g.state()
    return g


class DenseTests(unittest.TestCase):
    def test_fermi_integrals(self):
        n = np.full(4, 4e28)
        ef = h**2/(8*m_e)*(3*n/np.pi)**(2/3)
        theta, classical = [], []
        for eta in (-6., 0., 2., 15.):
            def moment(p):
                return quad(lambda x: x**p*expit(eta-x), 0., 160., epsabs=1e-13)[0]
            a, b = moment(.5), moment(1.5)
            theta.append((2/(3*a))**(2/3))
            classical.append((theta[-1]*b/a-.6)/1.5)
        np.testing.assert_allclose(dense.temperature(ef/k*classical, n), ef/k*theta, rtol=5e-5)

    def test_fermi_limits_and_equilibration(self):
        g = gas_with_adas()
        tf = dense.FERMI*g.ne**(2/3)
        np.testing.assert_allclose(dense.temperature(tf*1e8, g.ne), tf*1e8, rtol=1e-8)
        np.testing.assert_allclose(dense.temperature(tf*np.pi**2*1e-8/6, g.ne), tf*1e-4)
        g.cfg.update(impact=0., recombine=0.)
        before = g.u.copy()
        g.react(1e-6)
        np.testing.assert_allclose(g.temp, g.heavy, rtol=1e-9)
        np.testing.assert_allclose(g.u, before)

    def test_lowering(self):
        n = np.array([1.e23])
        t = np.array([1.e10])
        shift = dense.screening('sp', n, n, t)
        lam = np.sqrt(epsilon_0*k*t/(2*e**2*n))
        np.testing.assert_allclose(shift, dense.COULOMB/lam, rtol=1e-7)
        n = np.array([1.e32])
        radius = (3/(4*np.pi*n))**(1/3)
        np.testing.assert_allclose(dense.screening('sp', n, n, t*0), 1.5*dense.COULOMB/radius, rtol=1e-5)
        np.testing.assert_allclose(dense.screening('mek', n, n, t), dense.COULOMB*2**(1/3)/radius)
        self.assertEqual(dense.screening('ek', n*0, n, t, 3)[0], 0.)
        t = np.full(3, 1e4)
        critical = (3/(4*np.pi))*(k*t/(9*e*dense.COULOMB))**3
        n = .5*critical*np.array([.25, 1., 8.])
        expected = dense.COULOMB*np.sqrt(critical[0]*e**2/(epsilon_0*k*t[0]))
        np.testing.assert_allclose(dense.screening('ek', n, n, t, 3), expected*np.array([.5, 1., 2.]))

    def test_acd_reader_and_units(self):
        g = gas_with_adas()
        model = g.cr.continuum
        self.assertEqual(len(model.cfg['adas']['sha256']), 64)
        np.testing.assert_allclose(adas.interpolate(model.adas, np.array([18.]), np.array([0.])), 1e-18)
        np.testing.assert_allclose(adas.interpolate(model.adas, np.array([21.]), np.array([2.])), 1e-16)
        for name, data in [('scd00_li.dat', synthetic()), ('acd00r_li.dat', synthetic()),
                           ('acd00_li.dat', synthetic()[:-5]), ('acd00_li.dat', synthetic().replace('Z1=2', 'Z1=1')),
                           ('acd00_li.dat', synthetic().replace('-14', 'nan'))]:
            with self.assertRaises(ValueError):
                parse({name: data})

    def test_acd_inventory(self):
        g = gas_with_adas()
        g.pop[:] = [0., g.length[0]*1e24, 0., 0.]
        g.ee = g.pop[:, 1]*1.5*e
        g.cr.reconcile(g.pop)
        g.state()
        g.temp.fill(e/k)
        before = g.u.copy()
        initial = g.pop[:, 1].copy()
        model = g.cr.continuum
        photons = model.capture(g, 1.e-7, np.array([200., 0.]))
        np.testing.assert_allclose(g.pop[:, 1], initial*np.exp(-.1))
        np.testing.assert_allclose(g.u, before)
        np.testing.assert_allclose(model.extra[5], g.area@g.pop[:, 0])
        self.assertFalse(photons.any() or model.counts.any())

    def test_continuum(self):
        energies = e*np.array([6., 4., 2.])
        edges = np.r_[h*c*1e9/energies, 0.]
        t = np.array([2.*e/k])
        for gap in (0., 2.*e):
            weights = dense.spectrum(edges, t, gap)
            self.assertAlmostEqual(weights.sum(), 1.)
            self.assertAlmostEqual(weights[0, 0], np.exp(-(energies[0]-gap)/(k*t[0])))
            self.assertTrue(np.all(weights >= 0.))
            if gap:
                self.assertAlmostEqual(weights[-1, 0], 0.)
        g = prepared()
        g.cr = Excitation(dict(transitions=[], upsilon=[], dense=dict(gaunt=1.2)), len(g.mass))
        g.state()
        before = g.u.copy()
        light = g.cr.continuum.capture(g, 1.e-9, edges)
        np.testing.assert_allclose(light.sum(axis=0), 1.426e-40*1.e-9*1.2*100*g.ne**2*g.length)
        np.testing.assert_allclose(g.u+light.sum(axis=0), before)

    def test_cascade(self):
        g = prepared()
        cfg = dict(transitions=[[0., 20000., 1, 3, 2e9, 0, .1], [20000., 40000., 3, 1, 1e9, 0, .1]],
                   upsilon=[0., 0.], capture=atomic_case()[2]['capture'],
                   dense=dict(free_bound=True, branches=[[0, 40000, 1., 0., 0., 0.]]))
        g.cr = Excitation(cfg, len(g.mass))
        g.cr.reconcile(g.pop)
        g.state()
        before = g.u.copy()
        light = g.cr.continuum.capture(g, 1.e-8, np.array([200., 0.]))
        np.testing.assert_allclose(g.u+light.sum(axis=0), before)
        upper = g.cr.values[:, 2].copy()
        self.assertTrue((upper > 0).all())
        g.cr.step(g, 1.e-9)
        np.testing.assert_allclose(g.cr.values[:, 2], upper/2)
        np.testing.assert_allclose(g.cr.values[:, 1], upper/6)

    def test_satellite(self):
        g = prepared()
        model = g.cr.continuum
        model.cfg = dict(branches=[[0, 50566.414, .4, .6, 450., .06]], free_bound=True)
        before = g.u.copy()
        profile = (np.array([1]), 450., .06, 0., 0, np.zeros(1), np.ones(1))
        light = model.capture(g, 1.e-8, np.array([400., 500., 0.]), [profile])
        np.testing.assert_allclose(g.u+light.sum(axis=0), before)
        self.assertGreater(model.extra[3], 0.)
        self.assertAlmostEqual(model.extra[3], model.counts[1, 0]*.6*h*c/450e-9*1e12)
        np.testing.assert_allclose(g.cr.values.sum(axis=1), g.pop[:, 0])
        np.testing.assert_allclose(model.extra[4], g.cr.values[:, 1]@g.area)

    def test_limits(self):
        spec, opts, cfg = atomic_case()
        def estimate():
            return capacity.estimate('processing', dict(project=spec, options=opts))
        old = estimate()
        cfg['dense'] = dict(fermi=True)
        self.assertGreater(estimate()['ram'], old['ram'])
        for data in [dict(screen='bad'), dict(adas=acd()), dict(gaunt=-.1), dict(fermi=1),
                     dict(branches=[[0, 50566.414, .8, .8, 450, .06]]*2),
                     dict(branches=[[0, 50566.414, 0., .8, -1, .06]])]:
            cfg['dense'] = data
            with self.assertRaises(ValueError):
                bins(opts['coupled']['volume'], 25, [8., 16., 32.])
