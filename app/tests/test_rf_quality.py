"""Power-wave checks against analytic one- and two-port networks."""
import json
from pathlib import Path
import unittest

import numpy as np

from rf_network import solve


def analyse(data,ports=2):
    options = dict(filename=f'network.s{ports}p',text='# GHz S RI R 50\n'+data)
    result = solve({},options,lambda *_:None)
    rows = [dict(zip(result['columns'],row,strict=True)) for row in result['rows']]
    return result['diagnostics'],rows


class ScatteringTests(unittest.TestCase):
    def test_builtin_diagnostic_example(self):
        path = Path(__file__).resolve().parents[2]/'examples'/'rf-diagnostic.s2p'
        result = solve({},dict(filename=path.name,text=path.read_text('utf-8')),lambda *_:None)
        rows = np.array(result['rows'],dtype=float)
        np.testing.assert_allclose(rows[:,[7,16,17]],[[.26,-.44,.96],[0,0,0],[.5,0,1]],atol=1.e-14)
        np.testing.assert_array_equal(rows[:,19:21],[[1,0],[0,1],[0,0]])
        summary = result['diagnostics']
        self.assertEqual(summary['max_frequency_hz'],3e9)
        self.assertAlmostEqual(summary['optimum']['port2_power_share'],.5)
        self.assertAlmostEqual(summary['optimum']['phase_2_minus_1_deg'],0.)

    def test_coherent_violation_invisible_from_either_port_alone(self):
        # A matrix of 0.6 has singular values 1.2 and 0.
        summary,rows = analyse('1 .5 0 .5 0 .5 0 .5 0\n2 .6 0 .6 0 .6 0 .6 0')
        self.assertAlmostEqual(rows[1]['unobserved_power'],.28)
        self.assertAlmostEqual(rows[1]['min_unobserved_power'],-.44)
        self.assertAlmostEqual(rows[1]['max_unobserved_power'],1.)
        self.assertEqual([r['passivity_violation'] for r in rows],[0,1])
        self.assertEqual(summary['passivity_violations'],1)
        self.assertEqual(summary['min_frequency_hz'],2e9)
        self.assertEqual(summary['reciprocity_deviations'],0)
        self.assertEqual(rows[1]['reciprocity_error'],0.)

    def test_lossless_gyrator_is_passive_but_nonreciprocal(self):
        summary,rows = analyse('1 0 0 1 0 1 0 0 0\n2 0 0 1 0 -1 0 0 0')
        self.assertEqual(summary['passivity_violations'],0)
        self.assertEqual(summary['reciprocity_deviations'],1)
        self.assertEqual(summary['reciprocity_frequency_hz'],2e9)
        self.assertEqual(rows[1]['reciprocity_error'],2.)
        self.assertEqual(rows[1]['reciprocity_deviation'],1)
        self.assertEqual(summary['max_unobserved_power'],0.)
        self.assertIsNone(summary['optimum'])

    def test_optimum_reconstructs_null_input_of_asymmetric_complex_matrix(self):
        # 0.6*a1 + 0.8i*a2 = 0 for (0.8, 0.6i). Eigenvalues of S
        # alone would incorrectly give a strictly positive minimum loss.
        summary,rows = analyse('4 .6 0 0 0 0 .8 0 0')
        row = rows[0]
        self.assertAlmostEqual(row['min_unobserved_power'],0.)
        self.assertAlmostEqual(row['max_unobserved_power'],1.)
        self.assertEqual(row['S12_im'],.8)
        self.assertEqual(row['S21_im'],0.)
        optimum = summary['optimum']
        self.assertAlmostEqual(optimum['port2_power_share'],.36)
        self.assertAlmostEqual(optimum['phase_2_minus_1_deg'],90.)
        w = optimum['port2_power_share']
        phasor = np.exp(1j*np.deg2rad(optimum['phase_2_minus_1_deg']))
        self.assertAlmostEqual(abs(.6*np.sqrt(1-w)+.8j*np.sqrt(w)*phasor),0.)
        json.dumps(summary,allow_nan=False)

    def test_gain_only_from_reverse_side_and_undefined_phase(self):
        summary,rows = analyse('4 .3 0 0 0 0 0 0 1.1')
        self.assertAlmostEqual(rows[0]['S22_im'],1.1)
        self.assertAlmostEqual(summary['min_unobserved_power'],-.21)
        self.assertEqual(summary['passivity_violations'],1)
        self.assertEqual(summary['optimum']['port2_power_share'],0.)
        self.assertIsNone(summary['optimum']['phase_2_minus_1_deg'])

    def test_one_port_has_no_fictitious_reverse_channel(self):
        summary,rows = analyse('1 1.00000000025 0\n2 1.000000001 0',ports=1)
        self.assertEqual(summary['passivity_violations'],1)
        self.assertEqual(summary['min_frequency_hz'],2e9)
        self.assertIsNone(summary['reciprocity_deviations'])
        self.assertIsNone(summary['optimum'])
        for row in rows:
            for key in ('S12_re','S12_im','S22_re','S22_im','reciprocity_error','reciprocity_deviation'):
                self.assertIsNone(row[key])
            self.assertEqual(row['unobserved_power'],row['max_unobserved_power'])
            self.assertEqual(row['unobserved_power'],row['min_unobserved_power'])

    def test_reverse_channel_overflow_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'Мощность'):
            analyse('1 0 0 .1 0 1e200 0 0 0')


if __name__=='__main__':
    unittest.main()
