import cmath
import math
import unittest

import numpy as np

import rcwa
from tests.test_volume import model


class RCWATests(unittest.TestCase):
    def test_lossy_slab_complex_fresnel_airy_s_and_p(self):
        epsilon=(1.61+.17j)**2
        layers=[(np.ones((4,4),int),12)]
        for pol in ('s','p'):
            c=dict(model(),pol=pol,theta=26,phi=20)
            row,orders=rcwa.point(c,600.,layers,np.array([1.,epsilon]),1,1)
            u=math.sin(math.radians(c['theta']))
            q0=math.sqrt(1-u*u)
            q=cmath.sqrt(epsilon-u*u)
            air,slab=(q0,q) if pol=='s' else (1/q0,epsilon/q)
            reflection=(air-slab)/(air+slab)
            inside=cmath.exp(2j*math.pi*q*120/600)
            reflected=reflection*(1-inside**2)/(1-reflection**2*inside**2)
            transmitted=(1-reflection**2)*inside/(1-reflection**2*inside**2)
            r=reflected*cmath.exp(4j*math.pi*q0*c['r']/600)
            t=transmitted*cmath.exp(-2j*math.pi*q0*120/600)
            a=orders[0]
            i,j=(6,10) if pol=='s' else (8,12)
            self.assertAlmostEqual(complex(*a[i:i+2]),r)
            self.assertAlmostEqual(complex(*a[j:j+2]),t)
            self.assertAlmostEqual(row['A'],1-abs(r)**2-abs(t)**2)

    def test_asymmetric_2d_lossless_cell_conserves_power(self):
        c=dict(model(),px=800,py=720,depth=80,dx=10,theta=14,phi=31)
        section=np.zeros((80,72),int)
        section[9:43,6:32]=1
        section[44:64,36:58]=2
        row,orders=rcwa.point(c,600.,[(section,8)],np.array([1.,2.8,1.44]),2,2)
        self.assertAlmostEqual(row['A'],0.,places=11)
        self.assertTrue(any(abs(complex(*x[12:14]))>1.e-4 for x in orders))

    def test_fourier_rectangle_exact_origin_and_integral(self):
        pixels=np.ones((20,16),complex)
        pixels[2:9,3:7]=2.+.4j
        m=np.array([0,2,-6,9]);n=np.array([0,-3,7,-4])
        cx=-.5+5.5/20;cy=-.5+5./16
        expected=(1.+.4j)*(7/20)*(4/16)*np.sinc(m*7/20)*np.sinc(n*4/16)
        expected*=np.exp(-2j*np.pi*(m*cx+n*cy))
        expected[0]+=1
        np.testing.assert_allclose(rcwa.fourier(pixels,m,n),expected,atol=2.e-15)

    def test_excluded_propagating_order_is_rejected(self):
        c=dict(model(),px=720,lab=dict(kind='rcwa',harmonics_x=0,harmonics_y=0))
        with self.assertRaisesRegex(ValueError,'гармоник'):
            rcwa.settings(c,[600.])

    def test_thick_absorber_remains_finite(self):
        c=dict(model(),theta=0.,depth=12_000_000)
        r,_=rcwa.point(c,600.,[(np.ones((4,4),int),1_200_000)],np.array([1.,(2+.7j)**2]),1,1)
        self.assertAlmostEqual(r['R'],abs((1-(2+.7j))/(1+(2+.7j)))**2)
        self.assertEqual(r['T'],0.)


if __name__=='__main__':
    unittest.main()
