"""Independent Gaussian integrals and centre-shift derivatives."""
import unittest
import numpy as np
from scipy.constants import c,e,h
from math import erf,sqrt
from spectral_uncertainty import evaluate,settings


class DetectorCovariance(unittest.TestCase):
    def test_gaussian_integral_and_covariance(self):
        edges = np.array([8.,9.,10.5,12.])
        sigma = .6
        nodes = np.array([[10.,10.3],[10.5,11.]])
        photons = np.array([[100.,25.],[70.,10.]])
        centre_cov = np.array([[.014,-.006],[-.006,.026]])
        covariance = dict(lines=[1,2],matrix_eV2=(centre_cov*(100*h*c/e)**2).tolist())

        def reference(shift):
            density = [sum(w*.5*(erf((b-x-d)/(sqrt(2)*sigma))-erf((a-x-d)/(sqrt(2)*sigma)))
                           for line,weights,d in zip(nodes,photons,shift) for x,w in zip(line,weights))
                       for a,b in zip(edges,edges[1:])]
            return np.asarray(density)

        step = 1.e-5
        jacobian = np.column_stack([(reference(x*step)-reference(-x*step))/(2*step) for x in np.eye(2)])
        solved = evaluate(edges,sigma,nodes,photons,covariance)
        np.testing.assert_allclose(solved['photons'],reference([0.,0.]),rtol=1.e-13)
        np.testing.assert_allclose(solved['covariance_photons2'],jacobian@centre_cov@jacobian.T,rtol=1.e-8)
        self.assertAlmostEqual(sum(solved['photons'])+solved['outside_photons'],photons.sum())

    def test_opposite_shifts_cancel_for_coincident_equal_lines(self):
        edges = np.array([8.,10.,12.])
        nodes = np.array([[10.],[10.]])
        photons = np.array([[20.],[20.]])
        covariance = dict(lines=[1,2],matrix_eV2=(np.array([[1.,-1.],[-1.,1.]])*(100*h*c/e)**2).tolist())
        result = evaluate(edges,1.,nodes,photons,covariance)
        np.testing.assert_array_equal(result['uncertainty_photons'],0.)
        tail = evaluate(np.array([20.,21.]),1.,nodes,photons,covariance)
        self.assertGreater(tail['photons'][0],0.)

    def test_window_validation(self):
        covariance = dict(lines=[1],matrix_eV2=[[0.]])
        options = dict(gas_cov_detector=[0.,15.,12,1.],gas_widths=[1.])
        self.assertEqual(len(settings(options,covariance)[0]),13)
        for changes in (dict(gas_cov_spectrum=True),dict(gas_cov_detector=[15.,0.,12,1.]),
                        dict(gas_cov_detector=[0.,15.,257,1.])):
            with self.assertRaises(ValueError):
                settings(dict(options,**changes),covariance)
