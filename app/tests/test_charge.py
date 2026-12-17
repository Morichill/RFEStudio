"""Numerical checks of 1-D drift-diffusion, units, contacts and plasma dispersion."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import charge as c


def case(**kwargs):
    args=dict(temperature=300,ni=1.e10,eps_r=11.7,mu_n=1350,mu_p=450,
              tau_n=1000,tau_p=1000,g=0,alpha=0,nodes=301,
              zones=[dict(nm=1000,dop=-1e16),dict(nm=2000,dop=1e16)],
              vmin=-.2,vmax=.6,count=9,sample=0)
    return c.run({**args,**kwargs})


class TransportChecks(unittest.TestCase):
    def test_equilibrium(self):
        r=case()
        vt=c.KB*300/c.Q
        self.assertAlmostEqual(r['builtin'],2*vt*np.arcsinh(1e16/(2e10)),places=12)
        self.assertEqual(r['jsc'],0.)
        p=r['profile']
        np.testing.assert_allclose(np.array(p['n'])*p['p'],1e20,rtol=1.e-14)
        self.assertTrue(all(j==0 for j in p['Jn']+p['Jp']))
        self.assertTrue(r['iv'][0]['J']<0<r['iv'][-1]['J'])
        # Expression for the depletion-region field in the abrupt approximation
        # only gives a scale, not a reference solution of the coupled equations.
        field=np.sqrt(c.Q*1.e16*r['builtin']/(c.E0*11.7))
        self.assertTrue(.85<p['maxE']/field<1.10)

    def test_uniform_ohmic(self):
        for doping in (0.,-1.e16,1.e16):
            p=case(zones=[dict(nm=2000,dop=doping)],sample=.15)
            n=1.e10*np.exp(np.arcsinh(doping/2e10))
            sigma=c.Q*(n*1350+1.e20/n*450)
            self.assertAlmostEqual(p['profile']['J']/(sigma*.15/2.e-4),1.,places=10)
            np.testing.assert_allclose(p['profile']['E'],.15/2.e-4,rtol=1.e-10)

    def test_illuminated_pin(self):
        zones=[dict(nm=500,dop=-2.e16),dict(nm=2000,dop=0),dict(nm=500,dop=2.e16)]
        r=case(zones=zones,g=1.e21,sample=.2)
        self.assertTrue(-r['jgen']<r['jsc']<-.65*r['jgen'])
        p=r['profile']
        np.testing.assert_allclose(np.array(p['Jn'])+p['Jp'],p['J'],atol=1.e-8)
        x=np.array(p['z_nm'])*1e-7
        w=(x[2:]-x[:-2])*.5
        src=(np.array(p['SRH'])-p['G'])[1:-1]
        np.testing.assert_allclose(np.diff(p['Jn']),c.Q*w*src,atol=1.e-8)
        np.testing.assert_allclose(np.diff(p['Jp']),-c.Q*w*src,atol=1.e-8)

    def test_mesh_convergence(self):
        a,b,d=[case(g=1.e21,alpha=1.e4,nodes=n) for n in (101,201,401)]
        self.assertLess(abs((b['jsc']-d['jsc'])/d['jsc']),3.e-4)
        self.assertLess(abs(b['jsc']-d['jsc']),abs(a['jsc']-b['jsc'])/2)

    def test_generation_normalization(self):
        x,h,d=c._grid([dict(nm=500,dop=0),dict(nm=2000,dop=1e14)],201)
        w=np.diff(np.r_[0,x[:-1]+h/2,x[-1]])
        for alpha in (0,1e2,1.e5,1.e7):
            self.assertAlmostEqual(np.sum(c._source(x,h,1.e20,alpha)*w)/(1.e20*x[-1]),1.,places=12)

    def test_drude(self):
        inputs=dict(action='drude',lo=500,hi=1000,count=2,mat={'id':'constant','n':3.5,'k':0.},
                    mass_n=.26,mass_p=.39,mu_n=1350,mu_p=450,delta_n=0,delta_p=0)
        np.testing.assert_allclose(c.run(inputs)['rows'],[[500,3.5,0,0,0],[1000,3.5,0,0,0]])
        row=c.run(dict(inputs,delta_n=1.e18))['rows'][-1]
        self.assertTrue(row[3]<0<row[4])
        freq=2*np.pi*299792458/1.e-6
        m=.26*9.1093837139e-31
        gamma=c.Q/(m*.135)
        delta=(row[1]+1j*row[2])**2-3.5**2
        self.assertAlmostEqual(-delta.imag/delta.real,gamma/freq,places=11)

    def test_invalid_inputs(self):
        for v in [dict(nodes=20),dict(temperature=0),dict(ni=-1),dict(zones=[]),dict(alpha=-2),dict(g=-1)]:
            with self.assertRaises(ValueError): case(**v)


if __name__=='__main__': unittest.main()
