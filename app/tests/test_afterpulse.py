"""Plane-wave Green function, aerosol mass and passive coating tests."""
import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.constants import atomic_mass

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import afterpulse as model
import processing
from tests.test_volume_plume import volume_case, ignore


def controls():
    return dict(acoustic=dict(gamma=.2, sound=5000, range_mm=1, receiver=12, medium=1.5, speed=1500),
                aerosol=dict(height_um=100, span_ns=500, cooling_ns=100, expansion=100,
                             sigma=.5, sticking=.5, deposit=20, steps=512, fill=.15,
                             substrate=1.5, eps=5, plasma=9, damping=.08, surface=1e6))


def parcel(**change):
    cfg = dict(controls()['aerosol'], **change)
    return model.aerosol(cfg, 1e-14, 1e-10, 28*atomic_mass, 2000, 2400, 3e6, 300, None, ignore)


class AfterPulse(unittest.TestCase):
    def test_rectangle(self):
        cfg = dict(controls()['acoustic'], receiver=1.5)
        def signal(q):
            return model.acoustic(cfg, np.array([0., 1e-9]), np.array([5e-6, 5e-6]),
                                  np.array([[0., q]]), None, ignore)
        r = signal(2.)
        self.assertAlmostEqual(r['peak_Pa'], .5*.2*2/5e-6, delta=25)
        self.assertAlmostEqual(r['peak_ns'], 1e6/1500+2, delta=.002)
        self.assertLess(r['integral_error'], 1e-5)
        self.assertAlmostEqual(signal(4.)['peak_Pa'], 2*r['peak_Pa'])
        self.assertEqual(signal(0.)['peak_Pa'], 0.)
        self.assertIsNone(signal(0.)['cutoff_MHz'])

    def test_interface(self):
        cfg = controls()['acoustic']
        def peak(z):
            return model.acoustic(dict(cfg, medium=z), np.array([0., 2e-9]), np.array([1e-6]),
                                  np.array([[1.]]), None, ignore)['peak_Pa']
        self.assertAlmostEqual(peak(4)/peak(12), .5)

    def test_lossless_film(self):
        cfg = controls()['aerosol']
        spectrum = np.asarray(model.coating(cfg, np.array([]), np.array([]), 200e-9, None))
        np.testing.assert_allclose(spectrum[:,1], .04)
        np.testing.assert_allclose(spectrum[:,3], 0., atol=1e-14)

    def test_clean_substrate(self):
        p = parcel(sticking=0)
        self.assertEqual(p['deposited_pg'], 0)
        np.testing.assert_allclose(np.array(p['optics'])[:,1:4], np.tile([.04,.96,0.], (651,1)), atol=1e-14)

    def test_mass_and_spectrum(self):
        p = parcel()
        self.assertGreater(p['deposited_pg'], 0)
        h = np.array(p['history'])
        np.testing.assert_allclose(h[:,2:].sum(axis=1), 10., rtol=1e-10)
        self.assertTrue((np.diff(h[:,4])>=0).all())
        bins = np.array(p['histogram'])
        self.assertAlmostEqual(np.sum(bins[:,2]),1.)
        self.assertAlmostEqual(np.sum(bins[:,1]*np.pi/6*(bins[:,0]*1e-9)**3)*1e9/.15, p['thickness_nm'])
        s = np.array(p['optics'])
        np.testing.assert_allclose(s[:,1:4].sum(axis=1),1.)
        self.assertGreater(s[:,3].max(),0.)
        self.assertAlmostEqual(parcel(steps=1024)['deposited_pg'], p['deposited_pg'], delta=.03*p['deposited_pg'])

    def test_no_collector(self):
        r = parcel(deposit=0)
        self.assertGreater(r['history'][-1][3],0.)
        self.assertEqual(r['thickness_nm'],0.)

    def test_controls(self):
        for change in (dict(fill=.8), dict(steps=100000), dict(sigma=np.nan)):
            with self.assertRaises(ValueError):
                model.validate(dict(volume={}, aerosol=dict(controls()['aerosol'], **change)))

    def test_link(self):
        spec, opt = volume_case()
        opt['coupled'].update(controls())
        r = processing.solve(spec, opt, ignore)
        self.assertGreater(r['acoustic']['peak_Pa'], 0)
        self.assertAlmostEqual(r['aerosol']['history'][0][2], r['plasma']['volume']['escaped_pg'])
        self.assertGreater(r['aerosol']['deposited_pg'], 0)
        self.assertLessEqual(r['acoustic']['heat_J_m2']*1e-10, r['absorbed_uJ']*1e-6)
