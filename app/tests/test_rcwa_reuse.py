"""Angle sweeps must reuse Fourier data without mixing dispersive materials."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import capacity
import rcwa
from tests.test_volume import model


def fixture(geometry,device=None):
    c=model()
    block=dict(c['objects'][0],x=-140,y=-90,z=40,a=280,b=220,h=80,rz=18,n=1.6,k=.08)
    island=dict(block,shape='cylinder',x=170,y=120,a=117,b=73,rz=-14,mat='user:island')
    # The island is invisible at 600 nm. Its boundary must enter the normal
    # projector at 660 nm and disappear again when the next angle starts.
    custom={'user:island':dict(id='user:island',rows=[[600,1.,0.],[660,1.38,.03]])}
    axes=[dict(index=-1,key=k,start=a,end=b,count=2) for k,a,b in
          [('theta',5,21),('phi',17,36)]]
    c.update(px=800,py=720,depth=80,dx=20,pol='p',objects=[block,island],custom=custom,
             axes=axes,lab=dict(kind='rcwa',harmonics_x=2,harmonics_y=2,rcwa_gpu=device,
                                rcwa_geometry=geometry,rcwa_factorization='analytic'))
    return dict(wavelengths=[600.,660.]),c


class AngleReuseTests(unittest.TestCase):
    def test_compact_voxel_convolution_matches_dense_differences(self):
        labels=np.array([[0,1],[2,1],[0,2]])
        epsilon=np.array([1.,2.7+.23j,1.9+.08j])
        for mx,my in ((0,3),(3,0),(3,2)):
            m,n=rcwa.harmonics(mx,my)
            dm,dn=m[:,None]-m,n[:,None]-n
            actual=rcwa.convolution(labels,epsilon,m,n,mx,my,{},None)
            compact=rcwa.voxel_coefficients(labels,epsilon,mx,my,{},None)
            for matrix,table,values in zip(actual,compact,(epsilon,1/epsilon)):
                self.assertEqual(table.shape,((4*mx+1)*(4*my+1),))
                np.testing.assert_allclose(matrix,rcwa.fourier(values[labels],dm,dn),
                                           rtol=2.e-15,atol=2.e-15)

    def test_dispersion_two_angles_and_two_azimuths(self):
        for geometry,method in [('analytic','shape_coefficients'),('voxel','voxel_coefficients')]:
            with self.subTest(geometry=geometry):
                p,c=fixture(geometry)
                results=[]
                for limit,calls in [(0,8),(rcwa.MAX_ANGLE_CACHE,2)]:
                    with patch.object(rcwa,'MAX_ANGLE_CACHE',limit), \
                         patch.object(rcwa,method,wraps=getattr(rcwa,method)) as materials, \
                         patch.object(rcwa,'projector_coefficients',wraps=rcwa.projector_coefficients) as normals:
                        progress=[]
                        result=rcwa.solve(p,c,lambda pct,_:progress.append(pct))
                        self.assertEqual(materials.call_count,calls)
                        self.assertEqual(normals.call_count,calls)
                        self.assertEqual(progress,[i*12.5 for i in range(8)])
                        results.append(result)
                rows=results[1]['rows']
                self.assertEqual([(r['values'],r['wavelength']) for r in rows],
                                 [((a,b),w) for a in (5,21) for b in (17,36) for w in (600,660)])
                self.assertEqual(results[0],results[1])

    def test_uniform_exit_layer_and_internal_flux(self):
        p,c=fixture('analytic')
        c.update(depth=120,pol='s',axes=c['axes'][:1])
        c['objects'].append(dict(c['objects'][0],x=0,y=0,z=100,a=800,b=720,h=40,rz=0))
        def solve():
            return rcwa.solve(p,c,lambda *_:None,internal_flux_nm=(80,100,120))
        with patch.object(rcwa,'MAX_ANGLE_CACHE',0):
            reference=solve()
        result=solve()
        self.assertEqual(result,reference)
        for row in result['rows']:
            front,middle,back=(flux for _,flux in row['internal_flux'])
            self.assertAlmostEqual(back,row['T'],places=11)
            self.assertGreater(front,middle)
            self.assertGreater(middle,back)

    def test_table_reservation_and_single_incidence(self):
        p,c=fixture('analytic',0)
        def need():
            return capacity.estimate('volume',dict(project=p,options=c))
        normal=need()
        with patch.object(rcwa,'MAX_ANGLE_CACHE',0):
            without=need()
        tables=rcwa.angle_cache_bytes(2,2,'analytic',5,2,4)
        self.assertAlmostEqual(normal['ram']-without['ram'],1.2*tables,delta=1)
        self.assertEqual(normal['vram'],without['vram'])
        self.assertEqual(normal['disk'],without['disk'])
        c['axes']=[]
        single=need()
        with patch.object(rcwa,'MAX_ANGLE_CACHE',0):
            self.assertEqual(need(),single)

    def _verify_opencl(self):
        import particle_gpu
        scheduler=capacity.Scheduler(Path.cwd())
        device=int(os.environ['RFE_RCWA_GPU'])
        for geometry in ('analytic','voxel'):
            def execute(gpu):
                p,c=fixture(geometry,gpu)
                need=capacity.estimate('volume',dict(project=p,options=c))
                _,ticket=scheduler.check(need,True)
                try:
                    return rcwa.solve(p,c,lambda *_:None)['analysis']
                finally:
                    scheduler.release(ticket)
            cpu=execute(None)
            original=particle_gpu.GPU.run
            with patch.object(particle_gpu.GPU,'run',autospec=True,side_effect=original) as kernels:
                gpu=execute(device)
                self.assertEqual(kernels.call_count,4)
            errors=[]
            for ref,actual in zip(cpu['spectra'],gpu['spectra'],strict=True):
                self.assertAlmostEqual(ref['row']['A'],actual['row']['A'],places=10)
                a,b=(np.asarray(item['orders']) for item in (ref,actual))
                np.testing.assert_array_equal(a[:,:2],b[:,:2])
                delta=a[:,6:]-b[:,6:]
                errors.append(np.max(np.hypot(delta[:,::2],delta[:,1::2])))
            self.assertLess(max(errors),1.e-10)
            print(gpu['coefficient_device'],geometry,'kernels',kernels.call_count,
                  'max |ΔS|',max(errors))

    # The built-in CPU self-test requires all discovered tests to run.
    if os.environ.get('RFE_RCWA_GPU'):
        test_opencl=_verify_opencl


if __name__=='__main__':
    unittest.main()
