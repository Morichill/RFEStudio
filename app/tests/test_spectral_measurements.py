"""Independent interval, calibration and import checks."""
import unittest
import numpy as np
from spectral_measurements import Instrument,compare,quantile,settings
from spectral_uncertainty import evaluate
from tests.test_spectral_ensemble import ensemble,fixture


class Measurements(unittest.TestCase):
    def test_normal_prediction(self):
        edges = np.array([0.,1.,2.])
        result = compare({0:(13.9,1.),1:(14.5,1.)},Instrument(shift=.5),edges,3.,[[10.,10.]]*4,[[4.,4.]]*4)
        width = 1.959963984540054*np.sqrt(5.)
        for r in result['rows']:
            self.assertAlmostEqual(r['lower'],10.-width)
            self.assertAlmostEqual(r['upper'],10.+width)
            self.assertEqual(r['raw_lo'],10.)
            self.assertEqual(r['raw_hi'],10.)
        self.assertEqual(result['covered'],1)
        self.assertTrue(result['calibration_linear_warning'])

    def test_point_masses(self):
        mu = np.array([[1.],[4.],[9.]])
        for p,q in ((.025,1.),(.5,4.),(.975,9.)):
            np.testing.assert_allclose(quantile(mu,np.zeros_like(mu),p),q)

    def test_detector_derivative(self):
        edges = np.array([9.,10.2,11.])
        centres = np.array([[10.,10.5],[10.5,11.]])
        photons = np.array([[5.,19.],[36.,18.]])
        predictor = lambda x:evaluate(edges,.7,x,photons,None,True)
        step = 1.e-5
        plus = np.asarray(predictor(centres+step)['photons'])
        minus = np.asarray(predictor(centres-step)['photons'])
        np.testing.assert_allclose(predictor(centres)['calibration_derivative'],(plus-minus)/(2*step),rtol=1.e-9)

    def test_correlated_noise_changes_sum_not_marginals(self):
        edges = np.arange(4,dtype=float)
        d = compare({0:(5.,2.),2:(8.,3.)},Instrument(noise_rho=.5),edges,1.,
                    [[5.,0.,8.]]*2,[[0.,0.,0.]]*2)
        np.testing.assert_allclose(d['covariance_photons2'],[[4,1.5],[1.5,9.]])
        for r in d['rows']:
            self.assertEqual(r['before_lower'],r['lower'])
            self.assertEqual(r['before_upper'],r['upper'])
        self.assertAlmostEqual(d['band']['upper']-13,1.959963984540054*4.)

    def test_correlated_slope_and_bias(self):
        d = compare({0:(2.,0.),1:(3.,0.)},Instrument(shift=.2,slope_ppm=1000.,
                    pivot_cm=2.,calibration_rho=-1.),np.array([1.,2.,3.]),1.,
                    [[2.,3.]]*2,[[1.,2.]]*2,[[200.,-100.]]*2)
        np.testing.assert_allclose(d['covariance_photons2'],[[0.,0.],[0.,.25]],atol=1.e-15)
        self.assertEqual(d['rows'][0]['lower'],2.)
        self.assertLess(d['rows'][1]['lower'],d['rows'][1]['before_lower'])

    def test_tilt_derivative(self):
        edges = np.array([9.,10.2,11.])
        centres = np.array([[10.,10.5],[10.5,11.]])
        photons = np.array([[5.,19.],[36.,18.]])
        pivot = 8.5
        nominal = evaluate(edges,.7,centres,photons,None,True,pivot)
        def shifted(t):
            return np.asarray(evaluate(edges,.7,centres+t*(centres-pivot),photons,None)['photons'])
        step = 1.e-5
        np.testing.assert_allclose(nominal['calibration_tilt_derivative'],
                                   (shifted(step)-shifted(-step))/(2*step),rtol=1.e-8)

    def test_bounds_and_coverage(self):
        s = dict(fixture(8.),gas_measured_spectrum=[[1,7990,7992.5,2.,.5],[1,8000,8002.5,1000.,.5]],
                 gas_detector_calibration_cm=.2)
        d = ensemble(s)['detector']['comparison']
        self.assertEqual(d['bins'],2)
        self.assertEqual(d['covered'],1)
        self.assertTrue(d['rows'][0]['inside'])
        self.assertFalse(d['rows'][1]['inside'])
        for bad in ([[1,7990,7993,2.,.5]],[[1,7990,7992.5,2.,.5]]*2,[[2,7990,7992.5,2.,.5]]):
            with self.assertRaises(ValueError):
                settings(dict(s,gas_measured_spectrum=bad),(np.linspace(7960,8040,33),3.))
