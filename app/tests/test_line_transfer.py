"""Spectral limits, energy conservation and a two-step recombination cascade."""
import unittest
import numpy as np
from scipy.constants import c,e
from scipy.integrate import quad
from tests.test_feedback import grid,plasma,case,state,validate
from redistribution import Spectrum,UNIT


def line(**options):
    s = dict(gas_widths=[1.],gas_nodes=33)
    s.update(options)
    return Spectrum(s,[(0,0,1,10000*UNIT)])


class SpectralLimits(unittest.TestCase):
    def test_voigt_by_convolution(self):
        spec = line(gas_gamma=[.6])
        def exact(x):
            return quad(lambda u: np.exp(-.5*u*u)/((x-u)**2+.36),-12.,12.,epsabs=1.e-13)[0]
        for i in (0,10,16,19,25):
            self.assertAlmostEqual(spec.bands[i,2],exact(spec.bands[i,0]-10000)/exact(0.),places=10)
        self.assertGreater(spec.bands[0,2],line().bands[0,2])

    def test_gaussian_limit(self):
        spec = line(gas_gamma=[0.])
        np.testing.assert_allclose(spec.bands[:,2],np.exp(-.5*np.linspace(-4,4,33)**2))

    def test_doppler(self):
        g = grid(3)
        src = np.ones((g.n,1))
        spec = line(gas_doppler=True)
        flow = np.tile([c/10000,0.,0.],(g.n,1))
        _,heat,energy = spec.solve(g,src,0*src,None,None,velocity=[flow])
        x = np.linspace(-4.,4.,33)
        def profile(delta):
            w = np.exp(-.5*(x-delta)**2)
            w[[0,-1]] *= .5
            return w/w.sum()
        # +/- one sigma on the two axial beams, four unshifted transverse beams.
        np.testing.assert_allclose(spec.escaped/g.n,(profile(1)+profile(-1)+4*profile(0))/6)
        self.assertAlmostEqual((heat.sum()+energy)/(UNIT*g.n),10000.)

    def test_partial(self):
        g = grid(3)
        src = np.ones((g.n,1))
        spectra = []
        for p in (0.,.35,1.):
            spec = line(gas_prd=p)
            count,_,_ = spec.solve(g,src,src*2.e5,None,None,upper=src)
            spec.restart()
            _,heat,escaped = spec.solve(g,count,0*src,None,None,upper=count)
            spectra.append(spec.escaped.copy())
            self.assertAlmostEqual(spec.coherent.sum(),p*count.sum())
            self.assertAlmostEqual((escaped+heat.sum())/(UNIT*count.sum()),10000.)
            spec.forget()
            self.assertIsNone(spec.previous)
        np.testing.assert_allclose(spectra[1],.65*spectra[0]+.35*spectra[2])
        self.assertGreater(spectra[2][16],spectra[0][16])

    def test_shifted_energy(self):
        g = grid(3)
        spec = line(gas_doppler=True,gas_prd=.75,gas_gamma=[.3])
        src = np.ones((g.n,1))
        velocity = [np.zeros((g.n,3))]
        velocity[0][:,0] = np.linspace(-15000,15000,g.n)
        for _ in range(2):
            count,heat,out = spec.solve(g,src,src*5.e5,None,None,velocity=velocity,upper=src)
            self.assertAlmostEqual((out+heat.sum())/(UNIT*10000)+count.sum(),g.n)

    def test_cascade(self):
        s = dict(case(),gas_feedback=True,ions=True,gas_cascade=[[2,12000,.7]])
        for row in s['neutral_gases']:
            row[8] = 0.
        f = plasma(grid(3),**s).fluids
        f.advance(1.e-15,None)
        f.pool(1)[0,11] = 100.
        f.finish(state())
        self.assertAlmostEqual(f.captured[0],70.)
        self.assertAlmostEqual(f.binding/e,140.)
        self.assertAlmostEqual((f.continuum+f.totals()[1])/f.binding,1.)
        for _ in range(2):
            f.p.bath.fill(0.)
            f.advance(1.e-9,None)
            f.finish(state())
        self.assertGreater(f.events[3,2],0.)
        self.assertGreater(f.events[2,2],0.)
        self.assertAlmostEqual((f.continuum+f.radiation+f.totals()[1])/f.binding,1.)

    def test_validation(self):
        s = dict(case(),gas_feedback=True,ions=True,gas_widths=[500.]*4,gas_opacity=[1.e-17]*4)
        for bad in (dict(gas_prd=1.1),dict(gas_doppler=1),dict(gas_gamma=[1.]),
                    dict(gas_gamma=[-1.]*4),dict(gas_cascade=[[1,8000,.8],[1,12000,.4]]),
                    dict(gas_cascade=[[2,15000,1.]])):
            with self.assertRaises(ValueError):
                validate(dict(s,**bad),{})
