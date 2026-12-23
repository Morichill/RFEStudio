"""Analytic transport balance and correlated ensemble comparison."""
import unittest
import numpy as np
from line_transfer import UNIT
from redistribution import Spectrum
from spectral_ensemble import draws,run
from tests.test_feedback import grid
from scipy.constants import e


def fixture(error):
    s = dict(gas_lines=[[1,0,8000],[2,0,8000]],gas_widths=[4.,4.],gas_gamma=[.1,.1],
             gas_cov_detector=[7960.,8040.,32,3.],gas_cov_samples=32,gas_cov_seed=81)
    s['gas_cov_matrix'] = dict(levels=[[1,0],[1,8000],[2,0],[2,8000]],
                               matrix=(error**2*np.outer([0,1,0,-1],[0,1,0,-1])).tolist())
    return s


def transport(s,card=None,g=None,opacity=1.e6):
    from multifluid import propagated_covariance
    if g is None:
        g = grid(3)
    gap = 8000*UNIT
    spec = Spectrum(s,[(0,0,1,gap),(1,2,3,gap)],covariance=propagated_covariance(s))
    source = np.zeros((g.n,2))
    source[:,0] = 100./g.n
    kappa = np.full_like(source,opacity)
    caught,heat,escaped = spec.solve(g,source,kappa,card,None)
    np.testing.assert_allclose(escaped+gap*caught.sum()+heat.sum(),100*gap,rtol=1.e-12)
    return spec.summary()


def ensemble(s,card=None,g=None,opacity=1.e6):
    def solver(spec,options,report):
        config = options['coupled']['series']
        result = transport(config,card,g,opacity)
        return dict(series=dict(records=[dict(maxwell=dict(neutrals=dict(redistribution=result)))]))
    result = run(solver,None,dict(coupled=dict(series=s)),lambda *_:None)
    return result['series']['records'][0]['maxwell']['neutrals']['redistribution']


class SpectralEnsemble(unittest.TestCase):
    def test_singular_joint_draw(self):
        scale = (UNIT/e)**2
        cov = dict(lines=[1,3],matrix_eV2=(4*scale*np.array([[1.,-1.],[-1.,1.]])).tolist())
        values = draws(cov,3,20000,31)
        np.testing.assert_allclose(values[:,0],-values[:,2],atol=1.e-13)
        self.assertAlmostEqual(values[:,0].std(),2.,delta=.04)
        np.testing.assert_array_equal(values[:,1],0.)

    def test_shift_changes_overlap_and_conserves_energy(self):
        s = fixture(4.)
        base = transport(s)
        offset = transport(dict(s,_gas_line_shift_cm=[8.,-8.]))
        self.assertLess(offset['transfer'][0][1],.2*base['transfer'][0][1])
        self.assertGreater(sum(offset['detector']['photons']),sum(base['detector']['photons']))

    def test_optically_thin_limit_and_overlap(self):
        s = fixture(.01)
        thin = ensemble(dict(s,gas_cov_samples=64),opacity=0.)['detector']
        self.assertLess(thin['ensemble']['relative_std_difference'],.25)
        thick = ensemble(fixture(8.))
        d = thick['detector']
        self.assertGreater(abs(sum(d['ensemble']['mean_photons'])-sum(d['photons'])),1.)
        self.assertLess(d['ensemble']['mean_transfer_photons'][0][1],thick['transfer'][0][1])
        np.testing.assert_allclose(np.diag(d['ensemble']['covariance_photons2']),
                                   np.square(d['ensemble']['uncertainty_photons']),atol=1.e-14)
