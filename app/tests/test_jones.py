"""Power-normalized Jones orders, phase references, and reuse of RCWA modes."""
import cmath
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import capacity
import rcwa
from tests.test_volume import model


def patterned(loss=.08,device=None):
    c=model()
    obj=dict(c['objects'][0],z=40,a=340,b=210,h=80,rz=31,n=1.6,k=loss)
    c.update(objects=[obj],px=800,py=720,depth=80,dx=20,theta=14,phi=31,pol='p',
             lab=dict(kind='rcwa',rcwa_geometry='analytic',rcwa_factorization='analytic',
                      rcwa_jones=True,harmonics_x=2,harmonics_y=2,rcwa_gpu=device))
    return c


def solve(c,ws=(600.,)):
    spec=dict(wavelengths=list(ws))
    # Offline installations can launch the self-test in a read-only bundle.
    scheduler=capacity.Scheduler(Path(tempfile.gettempdir()))
    need=capacity.estimate('volume',dict(project=spec,options=c))
    _,ticket=scheduler.check(need,True)
    try:
        return rcwa.solve(spec,c,lambda *_:None)['analysis']
    finally:
        scheduler.release(ticket)


def matrices(sample):
    data=np.asarray(sample['jones'])
    return (data[:,2::2]+1j*data[:,3::2]).reshape(-1,2,2,2)


class JonesTests(unittest.TestCase):
    def test_lossy_film_matches_complex_airy_at_monitors(self):
        film=model()
        film['lab']=dict(kind='rcwa',harmonics_x=0,harmonics_y=0,rcwa_jones=True)
        film.update(theta=37,phi=26,r=123,t=187)
        film['objects'][0].update(n=1.7,k=.12)
        sample=solve(film)['spectra'][0]
        self.assertEqual(len(sample['jones']),1)
        self.assertEqual(sample['planes_nm'],[-123,307])
        eps=(1.7+.12j)**2
        q0=math.cos(math.radians(37))
        q=cmath.sqrt(eps-1+q0*q0)
        k=2*math.pi/600
        phase=cmath.exp(1j*k*q*120)
        # Both p basis vectors have the same tangential orientation.
        contrast=np.array([(q0-q)/(q0+q),(q-eps*q0)/(q+eps*q0)])
        den=1-(contrast*phase)**2
        r=contrast*(1-phase**2)/den*cmath.exp(2j*k*q0*123)
        t=(1-contrast**2)*phase/den*cmath.exp(-1j*k*q0*120)
        np.testing.assert_allclose(matrices(sample)[0],[np.diag(r),np.diag(t)],rtol=0,atol=2.e-13)

    def test_two_columns_one_modal_solve(self):
        c=patterned()
        with patch.object(rcwa,'modal_layer',wraps=rcwa.modal_layer) as modal:
            analysis=solve(c)
            self.assertEqual(modal.call_count,1)
        json.dumps(analysis,allow_nan=False)
        self.assertEqual(analysis['incident_polarization'],'p')
        self.assertEqual(analysis['jones_columns'][:8],
                         ('m','n','Rss_re','Rss_im','Rsp_re','Rsp_im','Rps_re','Rps_im'))
        sample=analysis['spectra'][0]
        self.assertGreater(len(sample['jones']),1)
        self.assertEqual([o[:2] for o in sample['orders']],[r[:2] for r in sample['jones']])
        j=matrices(sample)
        self.assertGreater(abs(j[:,:,0,1]).max(),1.e-4)
        for index,pol in enumerate('sp'):
            single=solve(dict(c,pol=pol,lab=dict(c['lab'],rcwa_jones=False)))
            self.assertNotIn('jones_columns',single)
            regular=single['spectra'][0]
            self.assertNotIn('jones',regular)
            orders=np.asarray(regular['orders'])
            amplitudes=orders[:,6::2]+1j*orders[:,7::2]
            np.testing.assert_allclose(j[:,:,:,index].reshape(-1,4),amplitudes,rtol=0,atol=5.e-13)
            if pol=='p':
                self.assertEqual(regular['row'],sample['row'])
                self.assertEqual(regular['orders'],sample['orders'])

    def test_lossless_all_orders_conserve_any_coherent_input(self):
        c=patterned(loss=0.)
        c.update(axes=[dict(index=-1,key='theta',start=8,end=17,count=2)])
        samples=solve(c,(600.,655.))['spectra']
        self.assertEqual(len(samples),4)
        for sample in samples:
            matrix=matrices(sample).reshape(-1,2)
            np.testing.assert_allclose(matrix.conj().T@matrix,np.eye(2),rtol=0,atol=1.e-11)

    def test_isotropic_normal_incidence_is_basis_independent(self):
        film=model()
        film.update(theta=0,phi=0,axes=[dict(index=-1,key='phi',start=0,end=55,count=2)])
        film['lab']=dict(kind='rcwa',harmonics_x=0,harmonics_y=0,rcwa_jones=True)
        one,two=solve(film)['spectra']
        reference=matrices(one)[0]
        for side in reference:
            np.testing.assert_allclose(side,side[0,0]*np.eye(2),rtol=0,atol=1.e-13)
        np.testing.assert_allclose(matrices(two)[0],reference,rtol=0,atol=1.e-13)

    def test_reservations_and_validation(self):
        c=patterned(device=0)
        def reserve():
            return capacity.estimate('volume',dict(project=dict(wavelengths=[600.]),options=c))
        dual=reserve()
        del c['lab']['rcwa_jones']
        normal=reserve()
        self.assertGreater(dual['ram'],normal['ram'])
        self.assertGreater(dual['disk'],normal['disk'])
        self.assertEqual(dual['vram'],normal['vram'])
        for bad in [1,None,'true']:
            c['lab']['rcwa_jones']=bad
            with self.assertRaisesRegex(ValueError,'Джонса'):
                reserve()

    if os.environ.get('RFE_RCWA_GPU'):
        def test_opencl(self):
            for geometry in ('analytic','voxel'):
                with self.subTest(geometry=geometry):
                    c=patterned()
                    c['lab']['rcwa_geometry']=geometry
                    cpu=solve(c)
                    c['lab']['rcwa_gpu']=int(os.environ['RFE_RCWA_GPU'])
                    gpu=solve(c)
                    a,b=(matrices(s['spectra'][0]) for s in (cpu,gpu))
                    np.testing.assert_allclose(a,b,rtol=0,atol=1.e-10)
                    print(gpu['coefficient_device'],geometry,'Jones orders',len(a),'max |ΔJ|',np.max(abs(a-b)))


if __name__=='__main__':
    unittest.main()
