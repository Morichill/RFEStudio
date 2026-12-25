import math
import unittest

import numpy as np

import floquet
from solver import yee_boundary
from lab import loss_maps,material_losses


class FloquetTests(unittest.TestCase):
    def test_translated_order_references_restore_complex_phase(self):
        x=np.arange(24)/12-.96
        y=np.arange(12)/12-.44
        d=dict(kx=.125,ky=0.,phi=0.)
        blank=np.exp(2j*np.pi*d['kx']*x)[:,None]*np.ones((1,len(y)))
        harmonic=blank*np.exp(1j*np.pi*x)[:,None]
        incoming=np.stack((blank*0,blank,blank*0))
        u=.625; cosine=math.sqrt(1-u*u); incident_cosine=math.sqrt(1-d['kx']**2)
        scale=math.sqrt(cosine/incident_cosine)
        xshift,zshift=.023,-.037
        r,t=.13+.33j,-.17+.28j
        shifted_r=r*np.exp(2j*np.pi*(-xshift/2+(incident_cosine+cosine)*zshift))
        shifted_t=t*np.exp(2j*np.pi*(-xshift/2+(incident_cosine-cosine)*zshift))
        reflected=np.stack((harmonic*0,harmonic*shifted_r,harmonic*0))
        transmitted=np.stack((harmonic*0,harmonic*shifted_t,harmonic*0))
        rows,_=floquet.amplitudes(x,y,2,1,1,d,'s',[incoming,incoming],[incoming+reflected,transmitted],
                                 offset=(xshift,zshift))
        order=next(row for row in rows if row[:2]==[1,0])
        self.assertAlmostEqual(complex(*order[6:8]),r*scale)
        self.assertAlmostEqual(complex(*order[10:12]),t*scale)

    def test_yee_defaults_and_validation(self):
        self.assertEqual(yee_boundary({}),((0.,0.),False))
        self.assertEqual(yee_boundary(dict(yee_x=.25,yee_z=-.5,yee_smoothing=True)),((.25,-.5),True))
        for options in (dict(yee_x=.51),dict(yee_z='0'),dict(yee_x=math.nan),dict(yee_smoothing=1)):
            with self.assertRaises(ValueError):
                yee_boundary(options)

    def test_complex_cross_polarization_and_origin_shift(self):
        x = -.96+np.arange(24)/12
        y = -.44+np.arange(12)/12
        d = dict(kx=.125,ky=0.,phi=0.)
        phase = np.exp(2j*np.pi*d['kx']*x)[:,None]*np.ones((1,len(y)))
        incoming=np.stack((phase*0,phase,phase*0))
        kz=math.sqrt(1-.625**2)
        p=np.array([kz,0.,-.625])[:,None,None]
        order=phase*np.exp(1j*np.pi*x)[:,None]
        coefficient=.21-.13j
        outgoing=p*order*coefficient
        rows,normalization=floquet.amplitudes(x,y,2,1,1,d,'s',[incoming,incoming],[incoming,outgoing])
        a = next(row for row in rows if row[:2]==[1,0])
        self.assertAlmostEqual(normalization,1.)
        self.assertAlmostEqual(a[5],abs(coefficient)**2*kz/math.sqrt(1-.125**2))
        self.assertAlmostEqual(a[10],0.)
        self.assertAlmostEqual(a[11],0.)
        expected = coefficient*math.sqrt(kz/math.sqrt(1-.125**2))
        self.assertAlmostEqual(complex(*a[12:14]),expected)
        self.assertAlmostEqual(sum(row[5] for row in rows),a[5])

    def test_reflection_p_sign_and_phase_reference_for_empty_through(self):
        x=y=(np.arange(12)+.5)/12-.5
        base=np.ones((12,12),complex)
        u=.4;cs=math.sqrt(1-u*u)
        phase=base*np.exp(2j*np.pi*u*x)[:,None]
        incoming=np.array([cs,0.,-u])[:,None,None]*phase
        outgoing=np.array([cs,0.,u])[:,None,None]*phase*(-.4+.2j)
        d=dict(kx=u,ky=0.,phi=0.)
        rows,_=floquet.amplitudes(x,y,1,1,1,d,'p',[incoming,incoming*1j],
                                  [incoming+outgoing,incoming*1j])
        normal=next(r for r in rows if r[:2]==[0,0])
        self.assertAlmostEqual(complex(*normal[8:10]),-.4+.2j)
        self.assertAlmostEqual(complex(*normal[12:14]),1.)

    def test_cutoff_and_grid_accounting(self):
        d=dict(kx=0.,ky=0.,phi=0.)
        m,n,*_=floquet.channels(12,12,1,1,1,d)
        self.assertEqual(list(zip(m,n)),[(0,0)])
        with self.assertRaises(ValueError):
            floquet.channels(4,4,2,1,1,d)

    def test_shared_material_indices_reconstruct_loss_map(self):
        c=dict(objects=[dict(name='D1',mat='user:d'),dict(name='D2',mat='user:d'),dict(name='F')])
        tags=np.array([[[0,1,2,3]]])
        ids,loss,materials=material_losses(c,{0:[[1.5,.1]],1:[[1.5,.1]],2:[[2.,.25]]},tags,0)
        np.testing.assert_array_equal(ids,[[[0,1,1,2]]])
        self.assertEqual(materials[0]['objects'],['D1','D2'])
        field=np.ones((3,1,1,4),complex)*(1+1j)
        power,q,device=loss_maps(field,loss,2.)
        self.assertEqual(device,'CPU')
        np.testing.assert_allclose(power,6.)
        np.testing.assert_allclose(q,np.array([0.,3.6,3.6,12.]).reshape(q.shape))


if __name__=='__main__':
    unittest.main()
