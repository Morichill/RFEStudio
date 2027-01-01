"""Reference planes, power-wave normalization and Touchstone round trips."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from rf_network import calibrate,parse_touchstone,solve,touchstone_text
from tests.test_rf_network import example


def analyse(options):
    return solve({},options,lambda *_:None)


def port1(rows,**options):
    return analyse(dict(filename='input.s1p',text='# Hz S RI R 50\n'+rows,**options))


def values(result,key):
    return [row[result['columns'].index(key)] for row in result['rows']]


def matrix_of(result):
    names = ('S11',) if result['ports']==1 else ('S11','S12','S21','S22')
    columns = [np.asarray(values(result,k+'_re'))+1j*np.asarray(values(result,k+'_im')) for k in names]
    return np.column_stack(columns).reshape(-1,result['ports'],result['ports'])


class PortTests(unittest.TestCase):
    def test_matched_line_delay_sign_and_group_delay(self):
        opts = example('rf-matched.s2p')
        original = analyse(opts)
        unchanged = analyse(dict(opts,calibration=dict(delay_ns=[0,0],z0_ohm=[None,50])))
        self.assertIsNone(original['calibration'])
        self.assertEqual(original['rows'],unchanged['rows'])
        shifted = analyse(dict(opts,calibration=dict(delay_ns=[1.,1.5])))
        np.testing.assert_allclose(matrix_of(shifted)[:,1,0],1.,atol=1.e-13,rtol=0.)
        np.testing.assert_allclose(values(shifted,'S21_delay_s'),0.,atol=1.e-21)
        np.testing.assert_allclose(values(shifted,'VSWR'),1.)
        added = analyse(dict(opts,calibration=dict(delay_ns=[-.25,-.25])))
        np.testing.assert_allclose(values(added,'S21_delay_s'),3.e-9,rtol=1.e-11,atol=0.)

    def test_reflection_crosses_single_section_twice(self):
        shifted = port1('1000000000 .25 0',calibration=dict(delay_ns=[.125]))
        self.assertAlmostEqual(matrix_of(shifted)[0,0,0],.25j)
        self.assertAlmostEqual(values(shifted,'S11_phase_deg')[0],90.)
        self.assertAlmostEqual(values(shifted,'R')[0],.0625)

    def test_complex_load_and_vswr(self):
        # A known 50 + 50j ohm load gives Γ=(50j)/(100+50j).
        result = port1('100 .2 .4',calibration=dict(z0_ohm=[75]))
        expected = (-25+50j)/(125+50j)
        self.assertAlmostEqual(matrix_of(result)[0,0,0],expected)
        self.assertAlmostEqual(values(result,'Zin_re_ohm')[0],50.)
        self.assertAlmostEqual(values(result,'Zin_im_ohm')[0],50.)
        self.assertAlmostEqual(values(result,'VSWR')[0],(1+abs(expected))/(1-abs(expected)))

    def test_open_short_active_and_singularity_are_distinguished(self):
        result = port1('0 1 0\n1 -1 0\n2 0 1\n3 2 0\n4 0 0')
        self.assertEqual(values(result,'Zin_re_ohm'),[None,0.,0.,-150.,50.])
        self.assertEqual(values(result,'Zin_im_ohm'),[None,0.,50.,0.,0.])
        self.assertEqual(values(result,'VSWR'),[None,None,None,None,1.])
        self.assertEqual(result['diagnostics']['passivity_violations'],1)
        json.dumps(result,allow_nan=False,default=lambda v:v.tolist())
        with self.assertRaisesRegex(ValueError,'1234 Гц'):
            port1('100 0 0\n1234 2 0',calibration=dict(z0_ohm=[150]))

    def test_perfect_through_has_singular_z_and_finite_renormalization(self):
        # Direct 75 to 25 ohm transition. The matched load at the second port
        # is also the input impedance. S21 and S12 are *power* amplitudes.
        result = analyse(example('rf-matched.s2p',
                                 calibration=dict(delay_ns=[1.,1.5],z0_ohm=[75,25])))
        t = 2*np.sqrt(75*25)/100
        expected = np.array([[-.5,t],[t,.5]])
        s = matrix_of(result)
        np.testing.assert_allclose(s,np.broadcast_to(expected,s.shape),atol=1.e-13,rtol=0.)
        np.testing.assert_allclose(values(result,'R'),.25)
        np.testing.assert_allclose(values(result,'T'),.75)
        np.testing.assert_allclose(values(result,'Zin_re_ohm'),25.)
        np.testing.assert_allclose(values(result,'VSWR'),3.)
        self.assertEqual(result['diagnostics']['passivity_violations'],0)
        self.assertEqual(result['diagnostics']['reciprocity_deviations'],0)

    def test_reference_from_nonsymmetric_impedance_matrix_and_roundtrip(self):
        z = np.array([[63+42j,12-15j],[19+3j,81-15j]])
        old,new = np.array([47.,58.]),np.array([35.,94.])
        def oracle(r):
            w = z/np.sqrt(np.outer(r,r))
            return np.linalg.solve(w+np.eye(2),w-np.eye(2))

        f = np.array([0.,2.85e9,6.03e9])
        delays = np.array([.38,-.045])
        cable = np.exp(-2j*np.pi*f[:,None,None]*np.add.outer(delays,delays)*1.e-9)
        original = oracle(old)*cable
        corrected,r,metadata = calibrate(f,original,old,dict(delay_ns=delays.tolist(),z0_ohm=new.tolist()))
        np.testing.assert_allclose(corrected,np.broadcast_to(oracle(new),corrected.shape),atol=1.e-14,rtol=0.)
        self.assertEqual(metadata['original_z0_ohm'],old.tolist())
        self.assertEqual(metadata['z0_ohm'],new.tolist())
        # The inverse must restore the original basis before adding the cable.
        reverted,r,_ = calibrate(f,corrected,r,dict(z0_ohm=old.tolist()))
        restored,_,_ = calibrate(f,reverted,r,dict(delay_ns=(-delays).tolist()))
        np.testing.assert_allclose(restored,original,atol=1.e-14,rtol=0.)

    def test_corrected_trace_is_used_for_resonance_fit(self):
        result = analyse(example('rf-hanger.s2p',calibration=dict(delay_ns=[.9,.9]),
                         fit=dict(channel='S21',min_hz=9.95e9,max_hz=10.05e9,hanger=True)))
        self.assertIsNone(result['fit_error'])
        self.assertEqual(result['fit']['delay_s'],0.)
        self.assertAlmostEqual(result['fit']['q_loaded'],1000.,places=4)
        self.assertAlmostEqual(result['fit']['q_external'],2500.,places=4)

    def test_invalid_port_data(self):
        for bad in (False,{'z0':[50]},{'z0_ohm':[0]},{'z0_ohm':[-1]},{'z0_ohm':[True]},
                    {'z0_ohm':[float('nan')]},{'z0_ohm':[1.e-300]},{'z0_ohm':[50,60]},
                    {'delay_ns':1.},{'delay_ns':['1']},{'delay_ns':[]},{'delay_ns':[None]},
                    {'delay_ns':[1.e90]},{'delay_ns':[float('inf')]},{'delay_ns':[0,1]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                port1('1000000000 .25 0',calibration=bad)
        with self.assertRaises(ValueError):
            analyse(example('rf-matched.s2p',calibration=dict(delay_ns=[0.])))
        # A version 2 file can be a one-port even with a .ts suffix.
        single = port1('1 0 0',calibration=dict(delay_ns=[0,0],z0_ohm=[None,None]))
        self.assertEqual(single['calibration']['z0_ohm'],[50.])

    def test_full_precision_reimport_preserves_port_order_and_references(self):
        negative = port1('1 -.5 -0')
        self.assertEqual(values(negative,'S11_phase_deg'),[-180.])
        text = touchstone_text(negative,'.s1p')
        self.assertIn('1 -0.5 -0\n',text)
        self.assertTrue(np.signbit(parse_touchstone(text,'export.s1p')[1][0,0,0].imag))
        a = port1('1.0000000000000002 .1 -.2',calibration=dict(z0_ohm=[42.01]))
        opts = dict(filename='raw.s2p',text='# Hz S RI R 50\n1 .01 .02 .3 -.4 -.1 .2 .2 .1')
        b = analyse(opts)
        c = analyse(dict(opts,calibration=dict(delay_ns=[-1.1,2.4],z0_ohm=[60.,42.00000000000001])))
        for result,suffix in ((a,'.s1p'),(a,'.ts'),(b,'.s2p'),(c,'.ts')):
            with self.subTest(suffix=suffix,ports=result['ports']):
                text = touchstone_text(result,suffix)
                self.assertTrue(text.isascii())
                f,s,z = parse_touchstone(text,'export'+suffix)
                np.testing.assert_equal(f,values(result,'frequency_Hz'))
                np.testing.assert_equal(s,matrix_of(result))
                np.testing.assert_equal(z,result['z0_ohm'])
        for result,suffix in ((a,'.s2p'),(b,'.s1p'),(c,'.s2p')):
            with self.assertRaises(ValueError):
                touchstone_text(result,suffix)

    if 'RFE_PORT_GPU' in os.environ:
        def test_opencl_consumes_corrected_amplitudes(self):
            from capacity import Scheduler,estimate
            scheduler = Scheduler(Path.cwd())
            for name,ports in (('rf-matched.s2p',2),('rf-salisbury.s1p',1)):
                fixture = example(name,calibration=dict(delay_ns=[1.,1.5][:ports],z0_ohm=[75.,25.][:ports]))
                results = []
                for gpu in (None,int(os.environ['RFE_PORT_GPU'])):
                    opts = dict(fixture,gpu=gpu)
                    _,token = scheduler.check(estimate('rf_network',dict(options=opts)),True)
                    try:
                        results.append(analyse(opts))
                    finally:
                        scheduler.release(token)
                cpu,device = results
                self.assertNotEqual(device['device'],'CPU')
                np.testing.assert_allclose(np.asarray(device['rows'],dtype=float),
                                           np.asarray(cpu['rows'],dtype=float),rtol=0.,atol=2.e-14,equal_nan=True)
                self.assertEqual(device['diagnostics'],cpu['diagnostics'])


if __name__=='__main__':
    unittest.main()
