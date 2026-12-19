"""Independent limits for the Fermi sea and explicit resonant states."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.constants import k, e, h, c, m_e
from scipy.integrate import quad
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from excitation import Excitation
from photo import Channels, laser_channels
from tests.test_continuum import prepared, atomic_case, capacity
from quantum import cold, eta, impact, collision, FERMI, FUGACITY, CM

ROW = [0, 72000, 4, 0, 2, 8.e10, 50566.414, 2.e10, .06, .001]


def plasma(**options):
    g = prepared()
    cfg = dict(transitions=atomic_case()[2]['transitions'], upsilon=[.05], dense=options)
    g.cr = Excitation(cfg, len(g.mass))
    g.cr.reconcile(g.pop)
    g.state()
    return g


def radiate(g, dt):
    profiles = []
    for row in g.cr.continuum.quantum.rows:
        if row[7]:
            profiles.append((np.array([0]), 1.e7/(row[1]-row[6]), row[8], 0., 0, np.zeros(1), np.ones(1)))
    return g.cr.continuum.capture(g, dt, np.array([0.]), profiles)[0]


class QuantumTests(unittest.TestCase):
    def test_sea_cache_tracks_charge_and_depth(self):
        from unittest.mock import Mock
        gas = plasma(cold=True)
        gas.gpu = Mock()
        gas.gpu.run.side_effect = lambda name, n, params, arrays, length: cold(*arrays)
        initial = gas.sea()
        self.assertFalse(initial.flags.writeable)
        gas.ee *= 2
        np.testing.assert_array_equal(gas.sea(), initial)
        self.assertEqual(gas.gpu.run.call_count, 1)
        gas.pop[:, 1] *= 2.
        np.testing.assert_allclose(gas.sea(), 2.**(5/3)*initial)
        gas.length[:] *= 2.
        np.testing.assert_allclose(gas.sea(), 2.*initial)
        self.assertEqual(gas.gpu.run.call_count, 3)

    def test_pressure_and_compression(self):
        g = plasma(cold=True)
        g.ee.fill(0.)
        g.eh.fill(0.)
        g.state()
        ef = h**2/(8*m_e)*(3*g.ne/np.pi)**(2/3)
        np.testing.assert_allclose(g.pressure, .4*g.ne*ef)
        np.testing.assert_allclose(g.sea(), .6*g.pop[:, 1]*ef)
        # Mechanical definition P = -dU/dV at fixed N and entropy.
        n, dz = g.pop[:, 1], g.length.copy()
        delta = 1.e-5*dz
        np.testing.assert_allclose((cold(n, dz-delta)-cold(n, dz+delta))/(2*delta), g.pressure, rtol=1.e-9)
        np.testing.assert_allclose(cold(n, dz/8), 4.*g.sea())

    def test_pressure_adaptation_and_flux(self):
        g = plasma(cold=True, auto=[ROW])
        g.pop[62, 1] *= 4
        g.mass = g.pop.sum(axis=1)*g.atom
        g.cr.reconcile(g.pop)
        g.state()
        initial = g.u@g.area
        g.grid.adapt(g)
        self.assertGreater(len(g.ne), 125)
        np.testing.assert_allclose(g.u@g.area, initial)
        g.grid.remap(g, set())
        g.transport(1.e-12)
        g.state()
        np.testing.assert_allclose((g.u+.5*g.mass*g.speed**2+g.escaped)@g.area, initial, rtol=1.e-11)

    def test_vacancy_and_mu(self):
        tf = np.array([1.e5, 1.e5])
        mu = eta(tf, np.array([1., 1.e13]))
        self.assertAlmostEqual(mu[0]/1.e5, 1.)
        self.assertAlmostEqual(mu[1], np.log(FUGACITY*1.e-12))
        g = plasma(pauli=True)
        g.cr.sigma[0] = 1.e-21
        g.ee.fill(0.)
        g.state()
        ef = FERMI*g.ne[0]**(2/3)*k
        waves = h*c*1e9/(g.threshold[0]*e+ef*np.array([.01, 2.]))
        parts = Channels(g, waves).parts
        self.assertTrue(parts)
        j, _, ids, alpha, _ = parts[0]
        ratio = np.zeros(2)
        ratio[ids] = alpha[:, 0]
        self.assertLess(ratio[0], 1.e-8*ratio[1])

    def test_scattering_integrals(self):
        for mu in (-6., 0., 4., 14.):
            for d in (.1, 3., 20.):
                reverse = quad(lambda x: expit(mu-x)*expit(x+d-mu), 0., 100.)[0]
                actual = collision(np.array([mu]), np.ones(1), d)[0]
                self.assertAlmostEqual(actual, reverse/FUGACITY, places=9)
            expected = quad(lambda x: np.exp(-x)*expit(x/2-mu)**2, 0., 150., epsabs=1.e-16)[0]
            np.testing.assert_allclose(impact(np.array([mu])), expected, rtol=1.e-9)
        self.assertAlmostEqual(impact(np.array([-50.]))[0], 1.)

    def test_photo_energy_with_cold_reservoir(self):
        g = plasma(cold=True, pauli=True)
        g.cr.sigma[0] = 1.e-21
        initial = g.u.copy()
        old = g.sea()
        light = Channels(g, np.array([100.])).accept(np.ones((1, len(g.ne))))
        np.testing.assert_allclose(initial+light, g.u, rtol=1.e-13)
        self.assertTrue(np.all(g.sea() > old))

    def test_single_resonance_branching(self):
        # Initially no free electrons. Frozen inverse rate is zero.
        row = ROW[:9]
        g = plasma(auto=[row])
        g.pop[:] = [2.e19, 0., 0., 0.]
        g.ee.fill(0.)
        g.cr.values.fill(0.)
        idx = g.cr.index[0, 72000]
        g.cr.values[:, idx] = 2.e19
        g.state()
        initial = g.u.copy()
        light = radiate(g, 1.e-11)
        np.testing.assert_allclose(g.cr.values[:, idx], 1.e19)
        np.testing.assert_allclose(g.pop[:, 1], 8.e18)
        np.testing.assert_allclose(g.ee, 8.e18*(72000*CM-g.threshold[0]*e))
        np.testing.assert_allclose(light, 2.e18*(72000-50566.414)*CM)
        np.testing.assert_allclose(g.u+light, initial, rtol=1.e-13)

    def test_inverse_detailed_balance(self):
        row = ROW[:7]+[0., 0.]
        g = plasma(auto=[row], pauli=True)
        mu = eta(FERMI*g.ne**(2/3), g.temp)
        x = (72000*CM-g.threshold[0]*e)/(k*g.temp)
        expected = g.pop[:, 1]*2.*np.exp(mu-x)
        idx = g.cr.index[0, 72000]
        g.cr.values[:, idx] = expected
        g.cr.values[:, 0] -= expected
        g.state()
        radiate(g, 1.e-11)
        np.testing.assert_allclose(g.cr.values[:, idx], expected, rtol=1.e-12)
        dc, ai = g.cr.continuum.quantum.yields[0, :2]
        np.testing.assert_allclose(dc, ai, rtol=1.e-12)

    def test_multiple_branches_and_collisions(self):
        second = [0, 72000, 4, 0, 2, 0., 0., 4.e10, .05]
        g = plasma(auto=[ROW, second], pauli=True, cold=True)
        g.cr.values[:, 1] = 1.e17
        g.cr.values[:, 0] -= 1.e17
        g.state()
        initial = g.u.copy()
        for _ in range(3):
            initial -= radiate(g, 1.e-12)
            np.testing.assert_allclose(g.u, initial, rtol=1.e-12)
            np.testing.assert_allclose(g.pop.sum(axis=1), 2.e19)
        yields = g.cr.continuum.quantum.yields
        np.testing.assert_allclose(yields[1, 2], 2.*yields[0, 2])
        self.assertTrue((yields[0] > 0).all())

    def test_pump_then_ionize(self):
        row = [0, 72000, 4, 0, 2, 8.e10, 0., 2.e10, .06]
        g = plasma(auto=[row])
        g.cr.pump = True
        g.omega = 2*np.pi*c*100*72000
        initial = g.u.copy()
        absorbed = laser_channels(g).accept(np.ones((1, len(g.mass)))*1.e-6)
        self.assertTrue((absorbed > 0.).all())
        self.assertTrue((g.cr.values[:, g.cr.index[0, 72000]] > 0.).all())
        light = radiate(g, 1.e-12)
        np.testing.assert_allclose(initial+absorbed, g.u+light)

    def test_resonance_cascade_and_screening(self):
        # Radiative transition from the upper resonance into the lower one.
        rows = [[0, 80000, 6, 0, 2, 1.e9, 72000, 3.e10, .06], ROW]
        g = plasma(auto=rows, pauli=True, cold=True, screen='sp')
        g.cr.values[:, g.cr.index[0, 80000]] = 1.e17
        g.cr.values[:, 0] -= 1.e17
        g.state()
        initial = g.u.copy()
        light = radiate(g, 1.e-11)
        np.testing.assert_allclose(g.u+light, initial, rtol=1.e-12)
        self.assertTrue((g.cr.continuum.quantum.yields[:, 2] > 0).all())
        self.assertGreater(g.cr.continuum.peak[0], 0.)

    def test_validation_and_reserve(self):
        spec, opts, a = atomic_case()
        def estimate():
            return capacity.estimate('processing', dict(project=spec, options=opts))
        old = estimate()
        a['dense'] = dict(auto=[ROW])
        with self.assertRaises(ValueError):
            estimate()  # Double counting tabulated DR.
        del a['capture']
        estimate()
        for invalid in ([ROW, ROW], [ROW[:1]+[60000]+ROW[2:]], [ROW[:8]+[-1]], [ROW+[3]], [ROW[:5]+[0]+ROW[6:]]):
            a['dense'] = dict(auto=invalid)
            with self.assertRaises(ValueError):
                estimate()
        a['dense'] = dict(auto=[ROW], cold=True, pauli=True)
        self.assertGreater(estimate()['ram'], old['ram'])
