"""Coherent dose and analytic or independent references for Maxwell–Drude."""
import sys,unittest
from pathlib import Path
import numpy as np
from scipy.constants import epsilon_0,m_e,e,c
from scipy.linalg import expm
from scipy.special import erf
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from maxwell import Maxwell,material,driven
from pulsefilm import timeline,coherent_weights
from tests.test_pulsefilm import train,ignore
import processing


def pair(delay,phase,angle=0.,gaussian=True):
    s = dict(shots=2,period_ns=delay,coherent=True,phase_deg=[0,phase],polar_deg=[0,angle])
    t,p = timeline(s,1e-9,gaussian,0.,1)
    return coherent_weights(s,t,p,1e-9,gaussian).sum()


class Coherence(unittest.TestCase):
    def test_phases(self):
        for gauss in (True,False):
            for phase,expected in [(0,4),(90,2),(180,0),(360,4)]:
                self.assertAlmostEqual(pair(0.,phase,gaussian=gauss),expected,places=12)
            self.assertAlmostEqual(pair(0.,0.,90.,gauss),2.,places=12)

    def test_overlap(self):
        self.assertAlmostEqual(pair(.4,180,gaussian=False),.8,places=12)
        self.assertAlmostEqual(pair(1.,0.,gaussian=False),2.,places=12)
        for t in (.375,1.,1.5):
            # Product of two Gaussians integrated on their common truncated support.
            a = 2*np.sqrt(np.log(2))
            overlap = 2**(-t*t)*erf(a*(3-t/2))/erf(3*a)
            self.assertAlmostEqual(pair(t,0.),2+2*overlap,places=12)

    def test_negligible_grain(self):
        import grains
        from types import SimpleNamespace
        cfg = train()[1]['coupled']
        layer = np.array([[[1.e-17,1.e5,0.],[2.e-73,9.e-69,0.]]])
        film = SimpleNamespace(layer=layer,rho=2100.,area=1.e-12)
        extra = {}
        grains.solve(cfg,extra,[],ignore,film)
        self.assertIn('mie',extra['grains'])
        self.assertGreater(layer[0,1,0],0.)

    def test_dark(self):
        spec,opt = train()
        opt['coupled']['series'].update(burst=True,period_ns=0.,coherent=True,
                                        phase_deg=[0.,180.],polar_deg=[0.,0.])
        r = processing.solve(spec,opt,ignore)
        self.assertEqual(r['pulse_uJ'],0.)
        self.assertEqual(r['absorbed_uJ'],0.)
        self.assertEqual(r['series']['rows'][0][3],0.)


class Waves(unittest.TestCase):
    def test_vacuum(self):
        m = Maxwell((11,4,5),(1.,1.,1.),1.)
        dt = 2.5/c
        m.step(np.zeros(220),np.zeros((220,3)),0.,dt,3)
        ref = np.repeat(np.cos(2*np.pi*(np.arange(11)-2.5)/11),20)
        for i in (0,4):
            np.testing.assert_allclose(m.state[:,i],ref,atol=1.e-14)
        self.assertLess(m.result()['error'],1.e-13)

    def test_oscillation(self):
        m = Maxwell((3,3,3),(1.,1.,1.),0.)
        m.state[:,1] = 1.
        m.restart()
        omega = 1.e9
        ne = np.full(27,omega**2*epsilon_0*m_e/e**2)
        m.step(ne,np.zeros((27,3)),0.,np.pi/(2*omega),2)
        np.testing.assert_allclose(m.state[:,1],0.,atol=2.e-15)
        np.testing.assert_allclose(m.state[:,7],1.)
        self.assertLess(m.result()['error'],1.e-13)

    def test_critical_and_forced(self):
        for x,y in ((0.,0.),(0.,2.),(1.,2.),(2.,1.),(5.,6.),(.00001,200.),(40.,9.)):
            a,b,d = material(np.array([x]),y,1.)[0]
            f,g,l = driven(np.array([x]),y,1.)[0]
            ref = expm([[0.,-x,1.,0.],[x,-y,0.,0.],[0.,0.,0.,0.],[1.,0.,0.,0.]])
            np.testing.assert_allclose([[a,-b,f],[b,d,g],[f,-g,l]],ref[[0,1,3],:3],atol=1.e-11)

    def test_dispersion(self):
        # At B=J=0 the standing transverse mode has E=E0*cos(sqrt(c²k²+wp²)t).
        n = 9
        omega = 2*np.pi*c/n
        ne = np.full(n**3,omega**2*epsilon_0*m_e/e**2)
        previous = None
        for count in (4,8,16,32):
            m = Maxwell((n,)*3,(1.,)*3,0.)
            wave = np.repeat(np.cos(2*np.pi*np.arange(n)/n),n*n)
            m.state[:,0] = wave
            m.restart()
            m.step(ne,np.zeros((n**3,3)),0.,1./omega,count)
            error = np.linalg.norm(m.state[:,0]-wave*np.cos(np.sqrt(2)))/np.linalg.norm(wave)
            if previous:
                self.assertLess(error,previous*.3)
            previous = error
            self.assertLess(m.result()['error'],1.e-12)

    def test_energy(self):
        rng = np.random.default_rng(24)
        m = Maxwell((5,5,5),(1.e-6,)*3,700.)
        for _ in range(4):
            m.step(rng.uniform(1.e20,1.e24,125),rng.normal(size=(125,3))*1.e5,1.e12,1.e-13,5)
        out = m.result()
        self.assertGreater(m.heat,0.)
        self.assertLess(out['error'],1.e-12)
        self.assertLess(out['divB_T_m'],1.e-10)
