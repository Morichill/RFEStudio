import unittest

import numpy as np

import floquet
import lab
import volume


class YeeOriginsTests(unittest.TestCase):
    def test_allowed_offsets(self):
        baseline = (0., -.2, .125)
        options = dict(kind='floquet', yee_origin_axis='z')
        self.assertEqual(floquet.origin_offsets({}, baseline), (baseline,))
        self.assertEqual(floquet.origin_offsets(options, baseline),
                         (baseline, (0., -.2, -.125), (0., -.2, .375)))
        for bad in (dict(kind='heat', yee_origin_axis='z'),
                    dict(kind='floquet', yee_origin_axis='other'),
                    dict(kind='floquet', yee_origin_axis=['z'])):
            with self.assertRaises(ValueError):
                floquet.origin_offsets(bad, baseline)
        with self.assertRaises(ValueError):
            floquet.origin_offsets(options, (0., 0., .3))

    def test_bounds_apply_to_actual_wave_solves(self):
        settings = {'lab': {'kind':'floquet', 'yee_origin_axis':'z'},
                    'axes': [{'index':-1,'key':'theta','count':3}]}
        with self.assertRaisesRegex(ValueError,'128'):
            lab.check(settings,[1000]*15)

    def test_refined_lattice_does_not_change_bricks(self):
        fixture=dict(px=8000,py=8000,depth=4000,dx=2000,r=4000,t=4000,pad=4000,
                     pml=8000,decay=16,lo=12000,hi=12000,pol='s',fixed=False,
                     kx=0,ky=0,theta=17,phi=21,axes=[],
                     objects=[dict(enabled=True,shape='box',op='add',name='Film',
                                   x=0,y=0,z=2000,a=8000,b=8000,h=4000,
                                   rx=0,ry=0,rz=0,wall=1,n=1.5,k=.02)])
        options=dict(kind='floquet',I=1000,floquet_spectra_only=True,yee_smoothing=True)
        coarse=dict(fixture,lab=options)
        refined=dict(fixture,lab=dict(options,yee_refinement=2))
        spec=dict(wavelengths=[12000])
        a=volume.prepare(coarse,spec['wavelengths'],[],{})
        b=volume.prepare(refined,spec['wavelengths'],[],{})
        self.assertEqual(a['bricks'],b['bricks'])
        self.assertEqual(a['dx'],2000)
        self.assertEqual(b['dx'],1000)
        self.assertEqual(volume.estimate(spec,refined)['dx'],1000)
        self.assertEqual(volume.bounds(refined),[4,4,2])
        for value in (0,3,2.,True):
            with self.assertRaises(ValueError):
                volume.estimate(spec,dict(refined,lab=dict(options,yee_refinement=value)))

    def test_spectra_only_accepts_larger_cad_and_rejects_loss_device(self):
        scene=dict(px=40000,py=40000,depth=10000,dx=500,r=4000,t=4000,pad=2000,
                   pml=5000,decay=22,pol='s',fixed=False,theta=0,phi=0,kx=0,ky=0,
                   axes=[],objects=[])
        modes=dict(kind='floquet',I=1000)
        with self.assertRaisesRegex(ValueError,'120 000'):
            lab.check(dict(scene,lab=modes),[12000])
        ports=dict(modes,floquet_spectra_only=True)
        lab.check(dict(scene,lab=ports),[12000])
        with self.assertRaisesRegex(ValueError,'CPU'):
            lab.check(dict(scene,lab=dict(ports,loss_gpu=0)),[12000])

    def test_reorder_channels_before_measuring_complex_difference(self):
        def mode(m, coefficient):
            return [m,0,0.,0.,0.,0.,coefficient.real,coefficient.imag,0.,0.,0.,0.,0.,0.]

        base = [mode(-1,.4j),mode(0,.5)]
        lower = [mode(0,.5),mode(-1,.4j+.03+.04j)]
        upper = [mode(-1,.4j),mode(0,.5j)]
        power = dict(R=.2,T=.7,A=.1)
        variants = [(dict(R=.3,T=.69,A=.01),lower),(dict(R=.1,T=.7,A=.2),upper)]
        result = floquet.origin_sensitivity(power,base,variants)
        self.assertAlmostEqual(result['max_delta'],np.sqrt(.5))
        self.assertAlmostEqual(result['a_span'],.19)
        self.assertEqual(result['worst_order'],[0,0])
        self.assertEqual(result['worst_channel'],'Rs')
        self.assertEqual(result['worst_shift'],1)
        np.testing.assert_allclose(result['variants'][0]['delta'][0], [.03,.04,0,0,0,0,0,0])
        with self.assertRaisesRegex(ValueError,'Порядки'):
            floquet.origin_sensitivity(power,base,[(power,lower[:1])])


if __name__ == '__main__':
    unittest.main()
