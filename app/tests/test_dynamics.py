"""Independent limits for the pressure solve, layer acoustics and LTE gas."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.constants import k, e, h, m_e, epsilon_0, c

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_surface import experiment, ignore
import capacity
import melt
import plume
import processing
import stackwave
import surface


def stack():
    s, o = experiment()
    s['layers'] = [dict(s['layers'][0], thickness=x) for x in (3000, 7000)]
    o['process'].append(dict(o['process'][0], rho=3000))
    cfg = o['effects']
    cfg['spall'] = dict(layers=[
        dict(sound=5000, gruneisen=1., strength_MPa=5000),
        dict(sound=4500, gruneisen=1., strength_MPa=2000, bond_MPa=80)])
    cfg['flow'].update(model='ns', recoil=0)
    cfg['plasma'].update(model='lte', mass_u=28, ion_eV=8, collision_Hz=1e14,
                         length_nm=500, heat_fraction=.1)
    return s, o


class DynamicsTests(unittest.TestCase):
    def test_variable_faces(self):
        # Unequal depths, a vanished cell and a split face.
        i, j, z, width = melt.sides(np.array([[0., 2., 2.], [2., 1., 2.]]))
        np.testing.assert_allclose(width, [2., 1., 1.])
        np.testing.assert_array_equal(j, [2, 1, 1])
        np.testing.assert_array_equal(z, [2, 1, 0])

    def test_radial_heat(self):
        r = np.arange(3.)
        area = np.pi*np.diff(r*r)
        w = np.ones((2, 1))
        q = melt.radial_heat(w, r, np.array([[3.], [1.]]), w, .1, area)
        np.testing.assert_allclose(q[:, 0], [-.4, .4/3])
        self.assertAlmostEqual(float(area@q[:, 0]), 0.)

    def test_projection_open_and_closed(self):
        a, b = np.array([0, 2]), np.array([1, 3])
        qs = np.zeros(4)
        ks = np.array([1., 1., 0., 0.])
        p, q, top = melt.project(a, b, np.ones(2), np.array([0., 4.]), ks, qs,
                                 np.array([3., 0., 0., 0.]))
        np.testing.assert_allclose(p[:2], [2., 1.])
        np.testing.assert_allclose(q, [1., 0.], atol=1e-14)
        np.testing.assert_allclose(melt.divergence(a, b, q, 4)+top, 0., atol=1e-14)

    def test_hydrostatic_rest_then_impulse(self):
        r = np.arange(5.)
        area = np.pi*np.diff(r**2)
        m = np.ones((4, 4))
        ns = melt.Melt(dict(eta=.01, gamma=1., slope=0.), m.shape, np.ones(4),
                       np.ones(4), 4, r, area)
        fields = [m, 2*m, 3*m, 4*m]
        ns.advance(fields, np.ones_like(m), m*2, np.full(4, 3.), .001)
        np.testing.assert_allclose(ns.velocity, 0., atol=1e-14)
        np.testing.assert_allclose(ns.pressure, 3.)
        ns.advance(fields, np.ones_like(m), m*2, np.array([4., 0., 0., 0.]), .01)
        self.assertGreater(ns.velocity[0, 0, 0], 0.)
        self.assertGreater(ns.velocity[1, 0, 0], 0.)
        self.assertLess(m[0, 0], 1.)
        np.testing.assert_allclose(m[:, 1:], 1., atol=1e-14)
        for j, f in enumerate(fields, 1):
            self.assertAlmostEqual(float(area@f.sum(axis=1)), 4*j*area.sum())
        self.assertLess(ns.residual, 1e-12)

    def test_pressure_pulse_inertia_and_solid_lock(self):
        r = np.arange(6.)
        m = np.ones((5, 4))
        ns = melt.Melt(dict(eta=.1, gamma=0., slope=0.), m.shape, np.ones(4),
                       np.ones(4), 4, r, np.pi*np.diff(r*r))
        ns.advance([m], np.ones_like(m), m, r[:-1], .01)
        ns.advance([m], np.ones_like(m), m, r[:-1]*0, .01)
        self.assertGreater(np.linalg.norm(ns.velocity), 0.)
        ns.advance([m], np.zeros_like(m), m, r[:-1]*0, .01)
        self.assertFalse(ns.velocity.any())

    def test_cut_cell_mass_heat_momentum(self):
        radii = np.arange(3.)
        a = np.pi*np.diff(radii**2)
        m = np.array([[.04, 1.], [.05, 1.]])
        fields = [m, 7*m, 2*m, 3*m]
        ns = melt.Melt(dict(eta=1., gamma=0., slope=0.), m.shape, np.ones(2),
                       np.ones(2), 2, radii, a)
        ns.velocity[0, :, 0] = 2.
        before = ns.velocity[0]*m
        with patch.object(ns, '_pool', return_value=0.):
            ns.advance(fields, np.array([[1., 1.], [1., 0.]]), m.copy(), np.zeros(2), .1)
        self.assertEqual(ns.merges, 1)
        self.assertTrue(ns.pinned)
        np.testing.assert_allclose(m, [[0., 1.04], [.05, 1.]])
        for f, ratio in zip(fields, (1., 7., 2., 3.)):
            np.testing.assert_allclose(f, ratio*m)
        self.assertAlmostEqual(ns.velocity[0, 0, 1]*m[0, 1], before[0].sum())

    def test_impedance_energy(self):
        for a, b in [(1., 1.), (1., 3.), (5., 2.)]:
            t, r = stackwave.scatter(1., 0., (b-a)/(a+b))
            self.assertAlmostEqual(t, 2*b/(a+b))
            self.assertAlmostEqual(t*t*a/b+r*r, 1.)
            self.assertAlmostEqual(t, 1+r)
            self.assertAlmostEqual(t/b, (1-r)/a)

    def test_bond_failure_and_echo(self):
        rows = [dict(sound=1., gruneisen=1., strength_MPa=10),
                dict(sound=1., gruneisen=1., strength_MPa=10, bond_MPa=1)]
        w = stackwave.StackRelease(rows, (1, 4), np.ones(4), np.array([1, 1, 2, 2]), 2)
        w.forward[0, 0] = -.9e6
        def step():
            return w.advance(0., 1., np.ones((1, 4)), np.zeros((1, 4)))
        self.assertFalse(step().any())
        np.testing.assert_array_equal(step(), [[True, True, False, False]])
        self.assertAlmostEqual(w.forward[0, 2], -1.2e6)
        self.assertAlmostEqual(w.backward[0, 1], -.3e6)
        self.assertAlmostEqual(w.cut_time[0], 2.)
        self.assertFalse(step().any())

    def test_twelve_layers(self):
        rows = [dict(sound=2., gruneisen=1., strength_MPa=10, bond_MPa=1.)]*12
        w = stackwave.StackRelease(rows, (2, 24), np.ones(24), np.ones(24), 2)
        w.forward[0, 21] = -2e6
        w.forward[1, 21] = 2e6
        mask = w.advance(0., .5, np.ones((2, 24)), np.zeros((2, 24)))
        np.testing.assert_array_equal(mask.sum(axis=1), [22, 0])
        self.assertEqual(w.results(np.array([1e-12]*2))['bonds'][-1]['detached_um2'], 1.)

    def test_saha_inverse(self):
        t = np.array([4000., 8000., 15000.])
        n = np.array([1e23, 1e25, 1e26])
        chi = 8*e
        equilibrium = 2*(2*np.pi*m_e*k*t/h**2)**1.5*np.exp(-chi/(k*t))/n
        x = 2/(1+np.sqrt(1+4/equilibrium))
        recovered, temp = plume.saha(n, x*chi+1.5*k*t*(1+x), chi)
        np.testing.assert_allclose(recovered, x, rtol=1e-9)
        np.testing.assert_allclose(temp, t, rtol=1e-9)

    def test_drude_vacuum_and_cutoff(self):
        omega = 2*np.pi*c/600e-9
        critical = epsilon_0*m_e*omega**2/e**2
        r, a = plume.drude(critical*np.array([0., .75, 2.]), omega, 0.)
        np.testing.assert_allclose(r, [0., 1/9, 1.], atol=1e-14)
        np.testing.assert_allclose(a, [0., 0., 2*omega/c], atol=1e-8)

    def test_expansion_budget(self):
        cfg = stack()[1]['effects']['plasma']
        gas = plume.Plume(cfg, 1, 532.)
        gas.step(np.array([1e-5]), np.array([1000.]), 1e-12)
        initial = gas.temp.copy()
        light = np.array([1e12])
        out, _ = gas.optics(light, 1e-13)
        self.assertLess(out[0], light[0])
        self.assertAlmostEqual(float((out*1e-13+gas.absorbed+gas.reflected)[0]), .1)
        gas.step(np.zeros(1), np.zeros(1), 1e-10)
        self.assertLess(gas.temp[0], initial[0])
        self.assertGreater(gas.length[0], 500e-9)
        self.assertLess(gas.results(np.ones(1))['energy_error'], 1e-12)

    def test_dynamic_coupling(self):
        s, o = stack()
        a = processing.solve(s, o, ignore)
        f = a['effects']
        self.assertGreater(f['melt']['speed_m_s'], 0.)
        self.assertGreater(f['stack']['bonds'][0]['detached_um2'], 0.)
        gas = f['plume']
        self.assertGreater(gas['absorbed_uJ'], 0.)
        self.assertGreater(gas['reflected_uJ'], 0.)
        self.assertAlmostEqual(gas['absorbed_uJ']+gas['reflected_uJ'], f['screened_uJ'])
        self.assertEqual(len(gas['history']), len(a['history']))
        np.testing.assert_allclose(np.hypot(a['map']['radial_m_s'], a['map']['axial_m_s']),
                                   a['map']['speed_m_s'])
        for err in (a['energy_error'], a['optical_error'], f['mass_error'],
                    f['melt']['divergence'], gas['energy_error']):
            self.assertLess(err, 1e-9)

    def test_admission_and_validation(self):
        s, o = stack()
        request = dict(project=s, options=o)
        full = capacity.estimate('processing', request)
        self.assertEqual(full['vram'], 0)
        cfg = o.pop('effects')
        basic = capacity.estimate('processing', request)
        for key in ('ram', 'disk'):
            self.assertGreater(full[key], basic[key])
        o['effects'] = cfg
        cfg['spall']['layers'][1].pop('bond_MPa')
        self.assertRaises(ValueError, surface.parameters, o, 2)
        cfg.pop('spall')
        cfg['plasma']['ion_eV'] = -1
        self.assertRaises(ValueError, surface.parameters, o, 2)
