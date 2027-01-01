import math
import unittest

import numpy as np

import floquet
from solver import yee_boundary
from lab import loss_maps,material_losses


class FloquetTests(unittest.TestCase):
    def test_vacuum_yee_port_translation_preserves_powers_and_specular_transmission(self):
        direction={'kx':0.,'ky':0.}
        row=[0,0,0.,0.,.25,.25,.5,0.,0.,0.,0.,0.,0.,.5]
        step,wavelength,courant=187.5,72000,.49
        kz=2*math.asin(math.sin(math.pi*courant*step/wavelength)/courant)/step
        distance=24000
        result=floquet.shift_vacuum_ports([row],direction,84000,84000,wavelength,step,courant,distance,distance)[0]
        self.assertEqual(row[:6],result[:6])
        self.assertAlmostEqual(complex(*result[6:8]),.5*np.exp(2j*kz*distance))
        self.assertAlmostEqual(complex(*result[12:14]),.5j)
        restored=floquet.shift_vacuum_ports([result],direction,84000,84000,wavelength,step,courant,-distance,-distance)
        np.testing.assert_allclose(restored,[row],atol=1.e-15)

    def test_translated_order_references_restore_complex_phase(self):
        x=np.arange(24)/12-.96
        y=np.arange(12)/6-.94
        d=dict(kx=.125,ky=0.,phi=0.)
        blank=np.exp(2j*np.pi*d['kx']*x)[:,None]*np.ones((1,len(y)))
        harmonic=blank*np.exp(1j*np.pi*(x[:,None]+y))
        incoming=np.stack((blank*0,blank,blank*0))
        u,v=.625,.5
        cosine=math.sqrt(1-u*u-v*v); incident_cosine=math.sqrt(1-d['kx']**2)
        scale=math.sqrt(cosine/incident_cosine)
        xshift,yshift,zshift=.023,.031,-.037
        r,t=.13+.33j,-.17+.28j
        lateral=-(xshift+yshift)/2
        shifted_r=r*np.exp(2j*np.pi*(lateral+(incident_cosine+cosine)*zshift))
        shifted_t=t*np.exp(2j*np.pi*(lateral+(incident_cosine-cosine)*zshift))
        azimuth=math.atan2(v,u)
        reflected=np.array([-math.sin(azimuth),math.cos(azimuth),0.])[:,None,None]*harmonic*shifted_r
        transmitted=np.array([cosine*math.cos(azimuth),cosine*math.sin(azimuth),-math.hypot(u,v)])[:,None,None]
        transmitted=transmitted*harmonic*shifted_t
        rows,_=floquet.amplitudes(x,y,2,2,1,d,'s',[incoming,incoming],[incoming+reflected,transmitted],
                                 offset=(xshift,yshift,zshift))
        order=next(row for row in rows if row[:2]==[1,1])
        self.assertAlmostEqual(complex(*order[6:8]),r*scale)
        self.assertAlmostEqual(complex(*order[12:14]),t*scale)

    def test_yee_defaults_and_validation(self):
        self.assertEqual(yee_boundary({}),((0.,0.,0.),False))
        self.assertEqual(yee_boundary(dict(yee_x=.25,yee_y=-.25,yee_z=-.5,yee_smoothing=True)),((.25,-.25,-.5),True))
        for options in (dict(yee_x=.51),dict(yee_y=-.51),dict(yee_z='0'),dict(yee_x=math.nan),dict(yee_smoothing=1)):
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

    def test_selected_fourier_orders_match_fft(self):
        x,y=np.arange(36)/18-.93,np.arange(30)/20-.67
        d=dict(kx=.125,ky=-.24,phi=36.)
        rng=np.random.default_rng(42)
        field=rng.normal(size=(3,len(x),len(y)))+1j*rng.normal(size=(3,len(x),len(y)))
        demodulate=np.exp(-2j*np.pi*(x[:,None]*d['kx']+y*d['ky']))
        spectrum=np.fft.fft2(field*demodulate)/(len(x)*len(y))
        for count in (4,20):
            m=np.arange(count)%5-2
            n=np.arange(count)//5-2
            phase=np.exp(-2j*np.pi*(m*x[0]/2+n*y[0]/1.5))
            project=floquet._port_projector(x,y,2,1.5,m,n,d)
            np.testing.assert_allclose(project(field),spectrum[:,m,n]*phase,atol=2e-15,rtol=0.)

    def test_folded_carrier_matches_expanded_reference(self):
        x=y=(np.arange(24)+.5)/12-1
        d=dict(kx=.16,ky=.12,phi=math.degrees(math.atan2(.12,.16)))
        carrier=np.array([.81+.02j,.54-.01j,-.2])
        phase=np.exp(2j*np.pi*(x[:,None]*d['kx']+y*d['ky']))
        incident=carrier[:,None,None]*phase
        reflected=incident*(1+.2j+.13*np.exp(-1j*np.pi*x[:,None]))
        transmitted=incident*(.4-.49j+.15*np.exp(1j*np.pi*y))
        sample=[reflected,transmitted]
        folded=[carrier,carrier]
        reference=[incident,incident]
        orders,norm=floquet.amplitudes(x,y,2,2,1,d,'p',reference,sample)
        compact,compact_norm=floquet.amplitudes(x,y,2,2,1,d,'p',None,sample,reference_carrier=folded)
        np.testing.assert_allclose(compact,orders,atol=2e-15,rtol=0.)
        self.assertAlmostEqual(compact_norm,norm)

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
