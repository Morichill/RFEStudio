import cmath
import math
import unittest

import numpy as np

import rcwa
from tests.test_jones import solve
from tests.test_volume import model


def transfer_stack(layers,wavelength,theta,pol):
    """Independent 2×2 characteristic matrices for electric and magnetic fields."""
    incident_cosine=math.cos(math.radians(theta))
    k=2*math.pi/wavelength
    y_air=incident_cosine if pol=='s' else 1/incident_cosine
    product=np.eye(2,dtype=complex)
    for n,d in layers:
        # This reference uses the positive-time convention through all layers.
        axial=cmath.sqrt(n*n-1+incident_cosine**2)
        admittance=axial if pol=='s' else n*n/axial
        cd,sd=cmath.cos(k*axial*d),cmath.sin(k*axial*d)
        product=product@np.array([[cd,1j*sd/admittance],[1j*sd*admittance,cd]])
    waves=np.array([[1.,1.],[y_air,-y_air]])
    t=np.linalg.solve(waves,product@waves)
    return np.array([t[1,0]/t[0,0],1/t[0,0],
                     t[1,1]-t[1,0]*t[0,1]/t[0,0],-t[0,1]/t[0,0]])


class RCWAPortsTests(unittest.TestCase):
    def test_asymmetric_lossy_stack_both_polarizations(self):
        film=model()
        top,=film['objects']
        film.update(depth=160,dx=10,r=160,t=95,theta=33,phi=26,
                    objects=[dict(top,z=35,h=70,n=1.5,k=.02),dict(top,z=115,h=90,n=2.1,k=.13)])
        film['lab']=dict(kind='rcwa',harmonics_x=0,harmonics_y=0,rcwa_two_port=True,
                         rcwa_geometry='analytic')
        wavelengths=[600.,700.]
        data=solve(film,wavelengths)
        self.assertTrue(data['two_port'])
        q0=math.cos(math.radians(film['theta']))
        for sample,w in zip(data['spectra'],wavelengths,strict=True):
            powers=sample['two_port']
            self.assertAlmostEqual(powers['z0_ohm']['s'],rcwa.VACUUM_IMPEDANCE/q0)
            self.assertAlmostEqual(powers['z0_ohm']['p'],rcwa.VACUUM_IMPEDANCE*q0)
            for pol in ('s','p'):
                slab=transfer_stack([(1.,160),(1.5-.02j,70),(2.1-.13j,90),(1.,95)],w,film['theta'],pol)
                pairs=np.asarray(powers[pol]).reshape(4,2)
                values=pairs[:,0]+1j*pairs[:,1]
                np.testing.assert_allclose(values,slab,atol=5.e-14,rtol=0.)
                self.assertGreater(abs(values[0]-values[3]),.03)
                self.assertAlmostEqual(values[1],values[2],places=13)
                s=values[[0,2,1,3]].reshape(2,2)
                self.assertLess(float(np.linalg.svd(s,compute_uv=False).max()),1.)

    def test_empty_air_has_the_expected_delay_in_both_directions(self):
        scene=model()
        scene.update(objects=[],theta=0,phi=37,r=155,t=227)
        scene['lab']=dict(kind='rcwa',harmonics_x=0,harmonics_y=0,rcwa_two_port=True)
        analysis=solve(scene,[620.])
        a,=analysis['spectra']
        phase=cmath.exp(-2j*math.pi*(scene['r']+scene['depth']+scene['t'])/620)
        for pol in 'sp':
            pairs=np.asarray(a['two_port'][pol]).reshape(4,2)
            np.testing.assert_allclose(pairs[:,0]+1j*pairs[:,1],[0.,phase,phase,0.],atol=5.e-14)
            self.assertEqual(a['two_port']['z0_ohm'][pol],rcwa.VACUUM_IMPEDANCE)


if __name__ == '__main__':
    unittest.main()
