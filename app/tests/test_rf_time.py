"""Analytic delayed echoes, window normalization and time-domain limits."""
import json
import unittest

import numpy as np

from rf_network import solve
from rf_time import bandpass_response, gated_response
from tests.test_rf_network import example


def band(f,s,window='rect',padding=1):
    return bandpass_response(f,s[:,None,None],dict(channel='S11',window=window,padding=padding))


class RFTimeTests(unittest.TestCase):
    def test_gate_isolates_first_echo_and_preserves_input_matrix(self):
        opts = example('rf-echo.s1p',time_domain=dict(channel='S11',window='hann',padding=1),
                       time_gate=dict(start_ns=4,stop_ns=12,taper_ns=1))
        solved = solve({},opts,lambda *_:None)
        raw = solve({},example('rf-echo.s1p'),lambda *_:None)
        self.assertIsNone(solved['gate_error'])
        self.assertEqual(raw['rows'],solved['rows'])
        self.assertEqual(solved['time_domain']['window'],'hann')
        gate = np.asarray(solved['time_gate']['rows'])
        expect = .4*np.exp(-2j*np.pi*gate[:,0]*7.8125e-9)
        before = gate[:,1]+1j*gate[:,2]
        after = gate[:,3]+1j*gate[:,4]
        np.testing.assert_allclose(abs(before-expect),.15,atol=5.e-14,rtol=0.)
        np.testing.assert_allclose(after,expect,atol=5.e-14,rtol=0.)

    def test_gate_full_period_is_identity_at_all_padding_factors(self):
        freq=1.e9+10.e6*np.arange(32)
        trace=.17*np.exp(-2j*np.pi*freq*7.7e-9)+.9j*np.exp(-2j*np.pi*freq*12.01e-9)
        for pad in (1,2,4):
            envelope=band(freq,trace,'hann',pad)
            gate=gated_response(freq,trace[:,None,None],envelope,dict(start_ns=0,stop_ns=100,taper_ns=0))
            samples=np.asarray(gate['rows'])
            self.assertEqual(gate['samples'],len(freq)*pad)
            np.testing.assert_allclose(samples[:,3]+1j*samples[:,4],trace,atol=5.e-15,rtol=0.)

    def test_invalid_gate_preserves_time_domain_and_spectrum(self):
        options = example('rf-echo.s1p',time_domain=dict(channel='S11'))
        for start,stop,taper in ((-1,12,0),(90,110,0),(5,5,0),(4,12,5),(100,101,0),
                                  (4,4.01,0),(4,12,float('nan'))):
            with self.subTest(start=start,stop=stop,taper=taper):
                result=solve({},dict(options,time_gate=dict(start_ns=start,stop_ns=stop,taper_ns=taper)),
                             lambda *_:None)
                self.assertIsNotNone(result['time_domain'])
                self.assertIsNone(result['time_gate'])
                self.assertTrue(result['gate_error'])

    def test_builtin_echoes_after_reference_plane_removal(self):
        opts = example('rf-echo.s1p',time_domain=dict(channel='S11',window='rect',padding=4))
        for tau,shift in ((0.,0),(.9765625,20)):
            # At 10 MHz spacing and M=1024 each one-way correction shifts
            # reflection by twice its duration (20 bins for 0.9765625 ns).
            opts['calibration'] = dict(delay_ns=[tau])
            result = solve({},opts,lambda *_:None)
            self.assertIsNone(result['time_error'])
            td = result['time_domain']
            self.assertEqual(td['nfft'],1024)
            self.assertAlmostEqual(td['peak_time_s'],(7.8125-2*tau)*1.e-9,delta=1.e-22)
            self.assertAlmostEqual(td['rows'][80-shift][3],.4,places=12)
            self.assertAlmostEqual(td['rows'][320-shift][3],.15,places=12)

    def test_on_grid_echo_with_nonzero_carrier(self):
        n,df = 96,5.e6
        f = 1.003e9+np.arange(n)*df
        delay = 13/(n*df)
        amplitude = .3-.4j
        s = amplitude*np.exp(-2j*np.pi*f*delay)
        for window in ('rect','hann'):
            for padding in (1,2,4):
                result = band(f,s,window,padding)
                self.assertEqual(result['columns'],('time_s','envelope_re','envelope_im','magnitude'))
                self.assertEqual(result['nfft'],n*padding)
                self.assertEqual(result['df_hz'],df)
                self.assertEqual(result['span_hz'],(n-1)*df)
                self.assertEqual(result['period_s'],1/df)
                self.assertAlmostEqual(result['dt_s'],1/(n*padding*df),delta=1.e-23)
                self.assertAlmostEqual(result['peak_time_s'],delay,delta=1.e-22)
                self.assertAlmostEqual(result['peak_magnitude'],abs(amplitude),places=13)
                t,x,y,magnitude = result['rows'][13*padding]
                self.assertAlmostEqual(t,delay,delta=1.e-22)
                self.assertAlmostEqual(x+1j*y,amplitude*np.exp(-2j*np.pi*f[0]*delay),places=12)
                self.assertAlmostEqual(magnitude,.5,places=13)
                self.assertLess(result['rows'][-1][0],result['period_s'])

    def test_two_independent_echoes_and_direct_complex_sum(self):
        f = 1.e9+10.e6*np.arange(256)
        s = .4*np.exp(-2j*np.pi*f*7.8125e-9)+.15*np.exp(-2j*np.pi*f*31.25e-9)
        result = band(f,s)
        expected = np.zeros(256)
        expected[[20,80]] = [.4,.15]
        np.testing.assert_allclose(np.asarray(result['rows'])[:,3],expected,atol=5.e-14,rtol=0.)
        for window in ('rect','hann'):
            w = np.ones(256) if window=='rect' else np.sin(np.pi*np.arange(256)/255)**2
            result = band(f,s,window,4)
            for k in (0,1,80,81,320,631,1023):
                t,x,y,_ = result['rows'][k]
                direct = np.sum(w*s*np.exp(2j*np.pi*(f-f[0])*t))/np.sum(w)
                self.assertAlmostEqual(x+1j*y,direct,places=12)

    def test_padding_refines_sampling_but_preserves_the_main_lobe(self):
        n,df = 64,1.e6
        f = 1.e6+df*np.arange(n)
        delay = 7.25/(n*df)
        s = np.exp(-2j*np.pi*f*delay)
        coarse,fine = band(f,s),band(f,s,padding=4)
        self.assertLess(coarse['peak_magnitude'],.95)
        self.assertAlmostEqual(fine['peak_magnitude'],1.,places=13)
        self.assertAlmostEqual(fine['peak_time_s'],delay,delta=1.e-21)
        self.assertEqual(fine['first_null_s'],coarse['first_null_s'])
        np.testing.assert_allclose(fine['rows'][::4],coarse['rows'],atol=1.e-14,rtol=0.)

    def test_windows_first_null_and_far_sidelobes(self):
        for n in (4,5,64):
            f = 1.e6*np.arange(n)
            s = np.ones(n)
            rect,hann = band(f,s,'rect',4),band(f,s,'hann',4)
            self.assertGreater(hann['first_null_s'],rect['first_null_s'])
            for result,weights in ((rect,np.ones(n)),(hann,np.sin(np.pi*np.arange(n)/(n-1))**2)):
                zero = np.sum(weights*np.exp(2j*np.pi*f*result['first_null_s']))
                self.assertAlmostEqual(zero,0.,places=12)
                self.assertAlmostEqual(result['peak_magnitude'],1.,places=13)
        self.assertLess(hann['rows'][14][3],.02)
        self.assertGreater(rect['rows'][14][3],.08)

    def test_negative_and_late_arrivals_wrap_in_the_same_period(self):
        f = 2.e6*np.arange(32)
        for k in (-5,27,59):
            result = band(f,np.exp(-2j*np.pi*f*k/(32*2.e6)))
            self.assertAlmostEqual(result['peak_time_s'],27/(32*2.e6),delta=1.e-21)

    def test_all_channel_indices_and_zero_trace(self):
        f = 1.e6*np.arange(8)
        matrix = np.broadcast_to(np.array([[.1,.2j],[-.3,0.]]),(8,2,2))
        for name,value in (('S11',.1),('S12',.2j),('S21',-.3),('S22',0.)):
            result = bandpass_response(f,matrix,dict(channel=name))
            self.assertAlmostEqual(result['rows'][0][1]+1j*result['rows'][0][2],value)
            self.assertEqual(result['peak_time_s'],0. if value else None)
            json.dumps(result,allow_nan=False)

    def test_uses_calibrated_channel(self):
        opts = example('rf-matched.s2p',calibration=dict(delay_ns=[1.,1.5],z0_ohm=[75,25]),
                       time_domain=dict(channel='S12',window='rect',padding=1))
        result = solve({},opts,lambda *_:None)
        self.assertIsNone(result['time_error'])
        td = result['time_domain']
        self.assertEqual(td['peak_time_s'],0.)
        self.assertAlmostEqual(td['peak_magnitude'],np.sqrt(.75),places=12)
        np.testing.assert_allclose(np.asarray(td['rows'])[1:,3],0.,atol=1.e-13)

    def test_time_error_keeps_frequency_results(self):
        for last,options in ((4,dict(channel='S21')),(4.1,dict(channel='S11')),(4,False)):
            opts = dict(filename='raw.s1p',text=f'# Hz S RI R 50\n1 .5 0\n2 .5 0\n3 .5 0\n{last} .5 0')
            raw = solve({},opts,lambda *_:None)
            self.assertIsNone(raw['time_domain'])
            self.assertIsNone(raw['time_error'])
            result = solve({},dict(opts,time_domain=options),lambda *_:None)
            self.assertIsNone(result['time_domain'])
            self.assertTrue(result['time_error'])
            self.assertEqual(result['rows'],raw['rows'])

    def test_invalid_frequency_grid_and_fft_limits(self):
        for f in (np.arange(3.),np.array([0.,1.,1.,3.]),np.array([0.,1.,np.inf,3.]),
                  np.arange(4.)*1.e-315,np.arange(100_001.)):
            with self.assertRaises(ValueError):
                band(f,np.ones(len(f)))
        for n,padding in ((32769,4),(65537,2)):
            with self.assertRaisesRegex(ValueError,'131 072'):
                band(np.arange(n),np.ones(n),padding=padding)
        for options in (dict(channel='S33'),dict(window='blackman'),dict(padding=True),
                        dict(padding=3),dict(padding=1.5),dict(extra=1)):
            with self.assertRaises(ValueError):
                bandpass_response(np.arange(4.),np.ones((4,2,2)),options)

    def test_decimal_roundoff_is_allowed_but_sweep_drift_is_rejected(self):
        f = np.linspace(.123,1.023,91)*1.e9
        f[42] += 1.e-4
        result = band(f,np.ones(len(f)))
        self.assertAlmostEqual(result['df_hz'],1.e7)
        f[42] += 10.
        with self.assertRaisesRegex(ValueError,'равномерная'):
            band(f,np.ones(len(f)))


if __name__=='__main__':
    unittest.main()
