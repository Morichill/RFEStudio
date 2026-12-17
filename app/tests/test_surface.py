"""Reference limits and integrated checks for the optional surface processes."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_processing import sample, ignore
import capacity
import processing
import server
import surface


def experiment():
    spec, options = sample(beta=1e-8, stored=.25)
    options['laser'].update(duration=.1, cool=10, power=8., profile='gaussian')
    options['effects'] = dict(spall=dict(sound=5000, gruneisen=1., strength_MPa=500),
                              flow=dict(eta=.005, gamma=.5, slope=-.0002),
                              plasma=dict(opacity=2000, lifetime_ns=5))
    return spec, options


class SurfaceTests(unittest.TestCase):
    def test_marangoni_couette(self):
        # No pressure gradient. Mean speed is half the surface speed.
        q = surface.flux(np.ones(4), np.full(4, .2), np.arange(4.)*3, .5, 2., 1., -.1)
        np.testing.assert_allclose(q, -.1*6*.2**2/4)
        np.testing.assert_allclose(surface.flux(np.ones(4), np.ones(4), np.ones(4),
                                                1., 2., 1., .1), 0.)

    def test_capillary_paraboloid(self):
        r = np.arange(7)+.5
        # Constant curvature except for the outer wall, hence no flow.
        q = surface.flux(r**2, r*0+1, r, 1., 1., 1., 0.)
        np.testing.assert_allclose(q[:-1], 0.)
        self.assertLess(q[-1], 0.)

    def test_radial_conservation(self):
        area = np.array([1., 3., 5.])
        fields = [np.arange(1., 7.).reshape(3, 2)*i for i in range(1, 5)]
        initial = [area@x.sum(axis=1) for x in fields]
        surface.move(fields, np.ones((3, 2), bool), np.zeros(3, int), np.ones(3),
                     area, np.array([.2, -.4]))
        np.testing.assert_allclose([area@x.sum(axis=1) for x in fields], initial)
        self.assertAlmostEqual(fields[0][1, 0], 3+(.2*3+.4*11)/3)

    def test_pinned_solid_and_interface(self):
        _, opt = experiment()
        mass = np.array([[1., 1.], [0., 1.]])
        for nz, melt in ((1, np.ones_like(mass)), (2, np.array([[0., 1.], [0., 1.]]))):
            steps, _ = surface.advect(opt['effects']['flow'], [mass], np.ones(2), nz,
                                       mass*300, melt, np.arange(3.), np.array([1., 3.]), .1, 10)
            self.assertEqual(steps, 0)

    def test_release_travel_and_sign(self):
        shape = (1, 5)
        wave = surface.Release(dict(sound=2., gruneisen=1., strength_MPa=1), shape, 1.)
        wave.backward[0, 1] = 2e6
        def shift():
            return wave.advance(0., .5, np.ones(shape), np.zeros(shape))
        self.assertFalse(shift().any())
        self.assertEqual(wave.backward[0, 0], 2e6)
        self.assertFalse(shift().any())
        self.assertEqual(wave.forward[0, 0], -2e6)
        np.testing.assert_array_equal(shift(), [[True, False, False, False, False]])
        self.assertFalse(shift().any())

    def test_compression_and_liquid_do_not_break(self):
        shape = (1, 5)
        wave = surface.Release(dict(sound=1., gruneisen=2., strength_MPa=1), shape, 1.)
        wave.forward[0, 1] = 3e6
        self.assertFalse(wave.advance(0., 1., np.ones(shape), np.zeros(shape)).any())
        wave.forward[0, 1] = -3e6
        self.assertFalse(wave.advance(0., 1., np.ones(shape), np.ones(shape)).any())
        self.assertFalse(wave.cut.any())

    def test_gruneisen_impulse(self):
        shape = (1, 6)
        wave = surface.Release(dict(sound=1., gruneisen=2., strength_MPa=1), shape, 2.)
        wave.advance(np.full(shape, 123.), .01, np.ones(shape), np.zeros(shape))
        np.testing.assert_allclose((wave.forward+wave.backward)[0, 1:-1], 123.)

    def test_plume_decay_and_transmission(self):
        cfg = dict(plasma=dict(opacity=2., lifetime_ns=1e9))
        mass = np.ones((1, 1))
        s = surface.Surface(cfg, mass, np.ones(1), np.ones(1), 1, np.arange(2.), np.ones(1))
        i = np.array([3.])
        np.testing.assert_allclose(s.illuminate(i, 1.), i)
        for before in (mass*2, mass):
            s.step(before, [mass]*4, mass, mass, 0., 1., False)
        target = 3*np.exp(-2*(1-np.exp(-1))*np.exp(-1))
        np.testing.assert_allclose(s.illuminate(i, 1.), target)
        np.testing.assert_allclose(s.screened, 3-target)

    def test_feedback_and_legacy(self):
        spec, opt = experiment()
        plume = opt.pop('effects')['plasma']
        base = processing.solve(spec, opt, ignore)
        opt['effects'] = {}
        self.assertEqual(processing.solve(spec, opt, ignore), base)
        opt['effects'] = dict(plasma=plume)
        screened = processing.solve(spec, opt, ignore)
        self.assertLess(screened['absorbed_uJ'], base['absorbed_uJ'])
        self.assertLess(screened['mass_pg'], base['mass_pg'])
        plume['opacity'] = 0.
        self.assertEqual(processing.solve(spec, opt, ignore)['absorbed_uJ'], base['absorbed_uJ'])

    def test_coupled_balances(self):
        spec, opt = experiment()
        result = processing.solve(spec, opt, ignore)
        data = result['effects']
        for key in ('spall_pg', 'vapor_pg', 'screened_uJ', 'fragment_uJ', 'displaced_um3'):
            self.assertGreater(data[key], 0.)
        for error in (data['mass_error'], result['energy_error'], result['optical_error']):
            self.assertLess(error, 1e-10)
        profile = np.array(result['profile'])
        np.testing.assert_allclose(profile[:, 1], profile[:, 5]+profile[:, 6]-profile[:, 7], atol=1e-8)
        self.assertAlmostEqual(result['mass_pg'], 2*result['volume_um3'])
        self.assertAlmostEqual(result['incident_uJ'], result['absorbed_uJ']+result['reflected_uJ']+
                               result['transmitted_uJ']+data['screened_uJ'])

    def test_no_spall_above_peak_and_rim(self):
        spec, opt = experiment()
        opt['effects']['spall']['strength_MPa'] = 5000
        a = processing.solve(spec, opt, ignore)
        self.assertEqual(a['effects']['spall_pg'], 0.)
        self.assertGreater(a['effects']['rim_nm'], 0.)
        self.assertGreater(a['effects']['excavated_um3'], a['volume_um3'])

    def test_validation(self):
        spec, opt = experiment()
        self.assertRaises(ValueError, surface.parameters, opt, 2)
        opt['effects']['flow']['eta'] = 0
        self.assertRaises(ValueError, processing.solve, spec, opt, ignore)
        self.assertRaises(ValueError, surface.parameters, dict(effects={'unknown': {}}), 1)

    def test_admission(self):
        spec, opt = experiment()
        for limit in ('ram', 'disk'):
            info = dict(ram=2**35, disk=2**35, host=None, errors=[], notes=[])
            info[limit] = 0
            with patch.object(capacity, 'metrics', return_value=info), patch.object(server, 'launch_study') as start:
                with self.assertRaises(capacity.Blocked):
                    server.api('processing', dict(project=spec, options=opt))
                start.assert_not_called()
