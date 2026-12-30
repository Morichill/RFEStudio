import cmath
import math
import unittest

import numpy as np

import rcwa
import rcwa_normals
import rcwa_shapes
import volume
from capacity import estimate
from tests.test_volume import model


class RCWATests(unittest.TestCase):
    def test_expanded_basis_admission_and_ram_estimate(self):
        c=dict(model(),lab=dict(kind='rcwa',harmonics_x=21,harmonics_y=21,rcwa_gpu=0))
        p={'wavelengths':[600.]}
        mx,my,device,_=rcwa.settings(c,p['wavelengths'])
        self.assertEqual(((2*mx+1)*(2*my+1),device),(1849,0))
        high=estimate('volume',dict(project=p,options=c))
        c['lab'].update(harmonics_x=5,harmonics_y=5)
        small=estimate('volume',dict(project=p,options=c))
        self.assertGreater(high['ram'],small['ram']+512*2**20)
        self.assertGreater(high['vram'],small['vram'])
        c['lab'].update(harmonics_x=22,harmonics_y=21)
        with self.assertRaisesRegex(ValueError,'1849'):
            rcwa.settings(c,p['wavelengths'])

    def test_diagonal_propagation_matches_full_scattering_cascade(self):
        rng=np.random.default_rng(42)
        s=tuple(rng.normal(size=(6,6))+1j*rng.normal(size=(6,6)) for _ in range(4))
        kz=np.linspace(.2,1.4,6)+1j*np.linspace(0,2,6)
        distance=.371
        advance=np.diag(np.exp(1j*kz*distance))
        zero=np.zeros_like(advance)
        reference=rcwa.cascade(s,(zero,advance,advance,zero))
        np.testing.assert_allclose(rcwa.propagate(s,kz,distance),reference,atol=5.e-15)

    def test_uniform_interface_reduction_matches_full_matching_system(self):
        kx=np.array([.13,.91,1.31])
        ky=np.array([-.31,.14,.12])
        air=rcwa.homogeneous(kx,ky,1.,.4)
        slab=rcwa.homogeneous(kx,ky,2.1+.08j,.4)
        eps=np.diag([2.1+.1j]*3)+.03
        grating=rcwa.modal_layer(kx,ky,eps,eps,eps,0.)
        for left,right in ((air,slab),(air,grating),(grating,slab)):
            with self.subTest(left=len(left),right=len(right)):
                ref=rcwa.dense_interface(left,right)
                np.testing.assert_allclose(rcwa.interface(left,right),ref,atol=2.e-14)

    def test_exact_indicators_match_independent_quadrature(self):
        m=np.array([0,2,-3,19])
        n=np.array([0,-3,2,-11])
        period=(100.,88.)
        angle=math.radians(31)
        t,w=np.polynomial.legendre.leggauss(48)
        for ellipse in (False,True):
            shape=rcwa_shapes.Shape(1,(-13.,7.),(14.,8.),math.cos(angle),math.sin(angle),ellipse)
            if ellipse:
                phi=np.linspace(0,2*np.pi,256,endpoint=False)
                radius=(t+1)/2
                points=radius[:,None,None]*np.column_stack((np.cos(phi),np.sin(phi)))
                weights=(w*radius/2)[:,None]*np.ones_like(phi)*(2*np.pi/len(phi))
            else:
                points=np.stack(np.meshgrid(t,t,indexing='ij'),axis=-1)
                weights=w[:,None]*w
            coords=(points*shape.half)@shape.rotation.T+shape.center
            k=2*np.pi*np.column_stack((m,n))/period
            integral=np.einsum('ij,ijk->k',weights,np.exp(-1j*coords@k.T))
            integral*=np.prod(shape.half)/np.prod(period)
            np.testing.assert_allclose(shape.indicator(m,n,period),integral,atol=2.e-15)

    def test_exact_material_and_reciprocal_use_the_background_contrast(self):
        c=dict(px=100.,py=88.)
        shape=rcwa_shapes.Shape(2,(-13.,7.),(14.,8.),1.,0.,True)
        epsilon=np.array([1.,2.+.2j,3.+.4j])
        m,n=rcwa.harmonics(1,1)
        a,b=rcwa.shape_convolution(1,(shape,),epsilon,m,n,1,1,c,None)
        fraction=np.pi*14*8/(100*88)
        self.assertAlmostEqual(a[0,0],epsilon[1]+fraction*(epsilon[2]-epsilon[1]))
        self.assertAlmostEqual(b[0,0],1/epsilon[1]+fraction*(1/epsilon[2]-1/epsilon[1]))
        strip=rcwa_shapes.Shape(2,(0.,0.),(50.,8.),1.,0.,False)
        _,normals=strip.boundary(3.,(100.,88.))
        self.assertTrue(np.all(normals[:,0]==0))

    def test_off_grid_exact_layer_and_overlap_fallback(self):
        c=dict(model(),dx=10,depth=120)
        slab=dict(c['objects'][0],shape='box',enabled=True,op='add',x=0,y=0,z=60,
                  a=c['px'],b=c['py'],h=87,rx=0,ry=0,rz=0,n=1.6,k=.12)
        c.update(objects=[slab],lab=dict(kind='rcwa',rcwa_geometry='analytic',
                                         harmonics_x=1,harmonics_y=1))
        p={'wavelengths':[720.]}
        result=rcwa.solve(p,c,lambda *_:None)['analysis']
        self.assertEqual(result['geometry'],'analytic')
        exact,_=rcwa_shapes.stack(c)
        self.assertEqual([height for _,height in exact],[16.5,87.,16.5])
        single=dict(c,depth=87.,r=c['r']+16.5,t=c['t']+16.5)
        _,orders=rcwa.point(single,720.,[(rcwa_shapes.Section(1,()),87.)],
                            np.array([1.,(1.6+.12j)**2]),1,1)
        np.testing.assert_allclose(result['spectra'][0]['orders'],orders,atol=2.e-13)
        island=dict(slab,a=56,b=40,h=80,rz=17)
        c['objects']=[island,dict(island,shape='cylinder',x=20)]
        result=rcwa.solve(p,c,lambda *_:None)
        self.assertEqual(result['analysis']['geometry'],'voxel')
        self.assertTrue(any('пересекаются' in w for w in result['warnings']))
        outside=dict(slab,op='keep',z=300)
        layers,_=rcwa_shapes.stack(dict(c,objects=[slab,outside]))
        self.assertIsNone(layers)

    def test_analytic_crossing_matches_a_tilted_plane_and_an_elliptical_cylinder(self):
        c=dict(px=84.,py=84.,dx=3.)
        faces=np.array([[14.,14.5]])
        z=9.
        center=np.array([0.,1.5,z])
        for shape,local,gradient in (
            ('box',np.array([1.,0.,0.]),np.array([1.,0.,0.])),
            ('cylinder',np.array([.95,math.sqrt(1-.95**2),0.]),
                         np.array([.95,math.sqrt(1-.95**2),0.]))):
            obj=dict(shape=shape,a=24.,b=16.,h=12.,rx=13.,ry=9.,rz=31.)
            rotation=volume.rotation(obj)
            half=np.array([12.,8.,6.])
            obj['x'],obj['y'],obj['z']=center-rotation@(local*half)
            normal=(rotation@(gradient/half))[:2]
            valid,root,actual=rcwa_normals.crossings(faces,0,c,z,obj)
            np.testing.assert_array_equal(valid,[True])
            np.testing.assert_allclose(root,0.,atol=1.e-7)
            np.testing.assert_allclose(actual[0],normal/np.linalg.norm(normal),atol=1.e-7)

    def test_analytical_projector_couples_components_and_conserves_power(self):
        c=dict(model(),px=800,py=720,depth=80,dx=10,theta=14,phi=31)
        obj=dict(shape='box',enabled=True,op='add',x=0,y=0,z=40,
                 a=340,b=210,h=80,rx=0,ry=0,rz=31,n=1.6,k=0,wall=1)
        c['objects']=[obj]
        section=volume.solid(c)[0][:,:,0]
        xx,xy=rcwa_normals.boundary_projector(section,np.arange(2),c,40.)
        self.assertGreater(np.max(abs(xy)),.4)
        self.assertTrue(np.all(xy**2<=xx*(1-xx)+1.e-12))
        c['lab']=dict(rcwa_factorization='analytic')
        row,orders=rcwa.point(c,600.,[(section,8)],np.array([1.,2.56]),2,2)
        self.assertAlmostEqual(row['A'],0.,places=11)
        self.assertTrue(any(abs(complex(*o[12:14]))>1.e-4 for o in orders))

    def test_projector_refinement_preserves_constant_normal_and_reserves_buffers(self):
        points=np.array([[.25,1.], [3.75,2.]])
        normals=np.array([[.6,.8], [-.6,-.8]])
        c=dict(model(),lab=dict(kind='rcwa',harmonics_x=2,harmonics_y=2,rcwa_gpu=0,
                                 rcwa_factorization='analytic'))
        project={'wavelengths':[600.]}
        self.assertEqual(rcwa.projector_refinement(c),2)
        np.testing.assert_array_equal(rcwa_normals.extend_projector(points,normals,4,3),
                                      rcwa_normals.extend_projector(points,normals,4,3,2))
        budgets=[]
        for refinement in (1,2,4,8):
            xx,xy=rcwa_normals.extend_projector(points,normals,4,3,refinement)
            self.assertEqual(xx.shape,(4*refinement,3*refinement))
            np.testing.assert_allclose(xx,.36,atol=2.e-15)
            np.testing.assert_allclose(xy,.48,atol=2.e-15)
            c['lab']['rcwa_projector_refinement']=refinement
            budgets.append(estimate('volume',dict(project=project,options=c)))
        self.assertLess(budgets[0]['vram'],budgets[1]['vram'])
        self.assertLess(budgets[1]['vram'],budgets[2]['vram'])
        self.assertLess(budgets[1]['ram'],budgets[2]['ram'])
        self.assertLess(budgets[2]['vram'],budgets[3]['vram'])
        self.assertLess(budgets[2]['ram'],budgets[3]['ram'])
        c['lab']['rcwa_projector_refinement']=3
        with self.assertRaisesRegex(ValueError,'сетк'):
            rcwa.settings(c,project['wavelengths'])

    def test_lossy_slab_complex_fresnel_airy_s_and_p(self):
        epsilon=(1.61+.17j)**2
        layers=[(np.ones((4,4),int),12)]
        for pol in ('s','p'):
            c=dict(model(),pol=pol,theta=26,phi=20)
            row,orders=rcwa.point(c,600.,layers,np.array([1.,epsilon]),1,1,internal_flux_nm=(0,60,120))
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
            front,middle,back=(flux for _,flux in row['internal_flux'])
            self.assertAlmostEqual(front,1-abs(r)**2)
            self.assertAlmostEqual(back,abs(t)**2)
            self.assertGreater(front,middle)
            self.assertGreater(middle,back)

    def test_asymmetric_2d_lossless_cell_conserves_power(self):
        c=dict(model(),px=800,py=720,depth=80,dx=10,theta=14,phi=31)
        section=np.zeros((80,72),int)
        section[9:43,6:32]=1
        section[44:64,36:58]=2
        outputs=[]
        for method in ('direct','normal'):
            c['lab']=dict(rcwa_factorization=method)
            row,orders=rcwa.point(c,600.,[(section,8)],np.array([1.,2.8,1.44]),2,2)
            self.assertAlmostEqual(row['A'],0.,places=11)
            self.assertTrue(any(abs(complex(*x[12:14]))>1.e-4 for x in orders))
            outputs.append(np.array(orders)[:,6:])
        self.assertGreater(np.max(abs(outputs[0]-outputs[1])),1.e-4)

    def test_normal_projector_respects_periodic_boundary_and_axis_exchange(self):
        section=np.zeros((12,10),int)
        section[9:,:4]=1
        section[:3,:4]=1
        projector=rcwa.normal_projector(section)
        np.testing.assert_allclose(rcwa.normal_projector(section.T).T,1-projector,atol=2.e-15)
        shifted=rcwa.normal_projector(np.roll(section,(2,-3),axis=(0,1)))
        np.testing.assert_array_equal(shifted,np.roll(projector,(4,-6),axis=(0,1)))
        self.assertGreater(projector[6,4],.98)
        self.assertLess(projector[0,8],.02)

    def test_lamellar_normal_mode_preserves_inverse_rule(self):
        c=dict(model(),px=800,py=720,depth=80,dx=10,theta=14,phi=31,pol='p')
        section=np.zeros((80,72),int)
        section[9:43,:]=1
        epsilon=np.array([1.,(1.7+.12j)**2])
        direct=rcwa.point(c,600.,[(section,8)],epsilon,2,2)
        c['lab']=dict(rcwa_factorization='normal')
        normal=rcwa.point(c,600.,[(section,8)],epsilon,2,2)
        self.assertEqual(normal,direct)

    def test_projector_limits_apply_inverse_rule_to_the_normal_component(self):
        epsilon=np.array([[2.5+.2j,.55],[.55,2.5+.2j]])
        reciprocal=np.array([[.46-.02j,-.11],[-.11,.46-.02j]])
        inverse=np.linalg.inv(reciprocal)
        for normal_x in (False,True):
            projection=np.eye(2) if normal_x else np.zeros((2,2))
            ex,ey,exy=rcwa.transverse_permittivity(epsilon,reciprocal,False,False,projection)
            np.testing.assert_allclose(ex,inverse if normal_x else epsilon)
            np.testing.assert_allclose(ey,epsilon if normal_x else inverse)
            self.assertEqual(exy,0.)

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
