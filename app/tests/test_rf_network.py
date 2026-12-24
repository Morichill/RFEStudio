import unittest
from pathlib import Path

import numpy as np

from rf_network import fit_resonance,parse_touchstone,solve


EXAMPLES = Path(__file__).resolve().parents[2]/'examples'


def example(name,**options):
    return dict(filename=name,text=(EXAMPLES/name).read_text('utf-8'),**options)


class TouchstoneTests(unittest.TestCase):
    def test_v1_matrix_order_magnitude_and_phase(self):
        f,s,z = parse_touchstone('# MHz S MA R 75 ! comment\n1000 .2 90 .6 -90 .3 180 .1 0','test.s2p')
        np.testing.assert_equal(f,[1.e9])
        np.testing.assert_equal(z,[75,75])
        np.testing.assert_allclose(s[0],[[.2j,-.3],[-.6j,.1]],atol=1.e-14)
        _,_,z = parse_touchstone('# GHz S RI R 25 75\n8 0 0 1 0 1 0 0 0','legacy.ts')
        np.testing.assert_equal(z,[25,75])

    def test_v2_matrix_and_per_port_reference(self):
        content = """[Version] 2.0
# kHz S DB R 50
[Number of Ports] 2
[Two-Port Data Order] 12_21
[Number of Frequencies] 2
[Reference] 45
70
[Network Data]
0 -20 0 -12 90
 -6 180 -30 0
1000 -20 0 -12 90 -6 180 -30 0
[End]"""
        f,s,z = parse_touchstone(content,'fixture.ts')
        np.testing.assert_equal(f,[0,1.e6])
        np.testing.assert_equal(z,[45,70])
        np.testing.assert_allclose(s[:,0,1],1j*10**(-12/20))
        np.testing.assert_allclose(s[:,1,0],-10**(-6/20))

    def test_incomplete_or_incompatible_dataset_is_rejected(self):
        for source in ('# GHz Z RI R 50\n1 0 0','# Hz S RI\n1 0',
                       '# Hz S RI\n3 0 0\n2 0 0','# Hz S MA\n1 -.1 0',
                       '# Hz S RI R 0\n1 0 0','# Hz S RI\n1 nan 0'):
            with self.subTest(source=source), self.assertRaises(ValueError):
                parse_touchstone(source,'fixture.s1p')

    def test_matched_line_power_and_delay(self):
        result = solve({},example('rf-matched.s2p'),lambda *_:None)
        rows = np.array(result['rows'],dtype=float)
        np.testing.assert_allclose(rows[:,1:3],0.,atol=1.e-14)
        np.testing.assert_allclose(rows[:,6],1.,atol=1.e-13)
        np.testing.assert_allclose(rows[:,7],0.,atol=1.e-13)
        np.testing.assert_allclose(rows[:,11],2.5e-9,rtol=1.e-11,atol=0.)
        self.assertIsNone(result['rows'][0][10])
        with self.assertRaises(ValueError):
            fit_resonance(rows[:,0],rows[:,3]+1j*rows[:,4],delay_s=2.5e-9)

    def test_complex_hanger_recovers_q_and_reflection_resonance(self):
        options = example('rf-hanger.s2p')
        f,s,_ = parse_touchstone(options['text'],options['filename'])
        q = fit_resonance(f,s[:,1,0],delay_s=1.8e-9,hanger=True)
        np.testing.assert_allclose([q[k] for k in ('f0_hz','fwhm_hz','q_loaded','q_internal','q_external')],
                                   [1.e10,1.e7,1000,1000/.6,2500],rtol=1.e-8)
        self.assertLess(q['rms_residual'],1.e-8)
        self.assertAlmostEqual(fit_resonance(f,s[:,0,0])['q_loaded'],1000.,places=4)

    def test_salisbury_balance_against_sheet_dissipation(self):
        options = example('rf-salisbury.s1p')
        normal = solve({},options,lambda *_:None)
        self.assertIsNone(normal['rows'][0][6])
        self.assertIsNone(normal['rows'][0][3])
        result = solve({},dict(options,backed=True),lambda *_:None)
        rows = np.array(result['rows'],dtype=float)
        reflection = rows[:,1]+1j*rows[:,2]
        np.testing.assert_allclose(rows[:,7],np.abs(1+reflection)**2,atol=2.e-13)
        np.testing.assert_allclose(rows[:,6],0.)
        self.assertAlmostEqual(rows[20,7],1.,places=14)
        self.assertEqual(rows[20,0],1.e10)


if __name__=='__main__':
    unittest.main()
