"""Numerical checks with independent forward models and known constants."""
import cmath
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import optics
from inverse import solve


def synthetic_film(substrate=True,noise=0,lossy=True):
    ws=np.arange(400.,801.,5.)
    n=1.7+.05*(500/ws)**2
    k=(.05+.03*(500/ws)) if lossy else np.zeros_like(ws)
    layers=[dict(shape='film',thickness=120.,nk=list(zip(n,k)),incoherent=False)]
    if substrate:
        layers.append(dict(shape='film',thickness=1e6,nk=[[1.5,0.]]*len(ws),incoherent=True))
    rng=np.random.default_rng(42)
    rows=[]
    for r in optics.tmm(dict(wavelengths=ws,layers=layers),[])['rows']:
        rows.append([float(r['wavelength']),float(r['T']+rng.normal()*noise),float(r['R']+rng.normal()*noise)])
    job=dict(mode='film',thickness=120,rows=rows,n0=1.8,k0=.03)
    if substrate:
        job.update(substrate=dict(id='constant',n=1.5,k=0),substrateThickness=1e6)
    return job,n,k


def synthetic_slab():
    ws=np.arange(400.,801.,5.)
    n=1.48+.012*(550/ws)**2
    k=1.8e-6+3e-6*np.exp(-((ws-560)**2)/2400.)
    layers=[dict(shape='film',thickness=1e6,nk=list(zip(n,k)),incoherent=True)]
    rows=[[float(r['wavelength']),float(r['T']),float(r['R'])] for r in optics.tmm(dict(wavelengths=ws,layers=layers),[])['rows']]
    return dict(mode='slab',thickness=1e6,rows=rows),n,k


class InverseChecks(unittest.TestCase):
    def test_slab(self):
        job,n,k=synthetic_slab()
        d=solve(job)
        recovered=np.array(d['rows'])
        np.testing.assert_allclose(recovered[:,1],n,rtol=0,atol=1e-12)
        np.testing.assert_allclose(recovered[:,2],k,rtol=0,atol=1e-14)
        self.assertLess(d['maxResidual'],1e-12)

    def test_slab_no_absorption(self):
        x=solve(dict(mode='slab',thickness=4e6,rows=[[800,12/13,1/13],[400,12/13,1/13]]))
        np.testing.assert_allclose(x['rows'],[[400,1.5,0],[800,1.5,0]],atol=1e-14)

    def test_film_substrate(self):
        job,n,k=synthetic_film()
        d=solve(job)
        recovered=np.array(d['rows'])
        np.testing.assert_allclose(recovered[:,1],n,atol=1e-9)
        np.testing.assert_allclose(recovered[:,2],k,atol=1e-9)
        self.assertTrue(any(d['alternative']))
        self.assertLess(d['maxResidual'],1e-10)

    def test_film_free(self):
        job,n,k=synthetic_film(substrate=False)
        d=solve(job)
        self.assertLess(d['maxResidual'],1e-10)
        np.testing.assert_allclose(np.array(d['rows'])[:,1],n,atol=1e-7)

    def test_noisy_film(self):
        job,n,k=synthetic_film(noise=.0002)
        d=solve(job)
        fit=np.array(d['rows'])
        self.assertTrue(any(d['weak']))
        self.assertLess(np.median(abs(fit[:,1]-n)),.01)
        self.assertLess(np.median(abs(fit[:,2]-k)),.001)
        self.assertLess(d['rmseT'],.002)
        self.assertLess(d['rmseR'],.002)

    def test_regularized_noisy_film(self):
        job,n,k=synthetic_film(noise=.0002)
        d=solve(dict(job,curvature=.0001,tolerance=.0002))
        fit=np.array(d['rows'])
        self.assertLess(np.median(abs(fit[:,1]-n)),.0005)
        self.assertLess(np.median(abs(fit[:,2]-k)),.00008)
        self.assertLess(d['rmseT'],.0003)
        self.assertLess(d['rmseR'],.0003)
        self.assertGreater(d['rmseR'],1e-6)

    def test_alpha_both_roots(self):
        z=2.1+.23j
        r=abs((1-z)/(1+z))**2
        job=dict(mode='alpha',rows=[[w,4*math.pi*z.imag*1e7/w,r] for w in [500,600]])
        np.testing.assert_allclose(solve(job)['rows'][0],[500,z.real,z.imag])
        job.update(branch='low')
        np.testing.assert_allclose(solve(job)['rows'][0],[500,(1+.23**2)/z.real,z.imag])

    def test_ellipsometry(self):
        z=1.6+.17j
        theta=math.radians(70)
        ci=math.cos(theta)
        ct=cmath.sqrt(1-(math.sin(theta)/z)**2)
        rp=(z*ci-ct)/(z*ci+ct)
        rs=(ci-z*ct)/(ci+z*ct)
        rho=rp/rs
        rows=[[w,math.degrees(math.atan(abs(rho))),math.degrees(cmath.phase(rho))] for w in [500,600]]
        out=solve(dict(mode='ellipsometry',rows=rows,angle=70))
        np.testing.assert_allclose(out['rows'][0],[500,z.real,z.imag])

    def test_invalid_measurements(self):
        for rows in ([[500,.6,.5],[600,.6,.5]],[[500,.6,.2],[500,.6,.2]],[[500,.6],[600,.6]],
                     [[500,.6,.2]],[[500,.0,.2],[600,.6,.2]],[[500,.6,.2],[600,math.nan,.2]]):
            with self.assertRaises(ValueError):solve(dict(mode='slab',thickness=1e6,rows=rows))
        with self.assertRaises(ValueError):solve(dict(mode='alpha',rows=[[500,1e7,.02],[600,1e7,.02]]))

if __name__=='__main__':unittest.main()
