import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from resonance_width import measure


class WidthTests(unittest.TestCase):
    def test_lorentzian(self):
        for dip in (False, True):
            for axis in ('frequency_Hz', 'lambda_nm'):
                f0 = 10e9 if axis == 'frequency_Hz' else 200e12
                rows = []
                for i in range(-60, 61):
                    f = f0*(1+i/40000)
                    peak = .75/(1+(i/20)**2)
                    rows.append((f if axis == 'frequency_Hz' else 299792458e9/f,
                                 1-peak if dip else peak))
                r = measure(reversed(rows), axis, float(dip), dip)
                self.assertAlmostEqual(r['Q_loaded'], 1000., places=7)

    def test_interpolation(self):
        result = measure([(i+1, v) for i, v in enumerate([0, .75, 1, .75, 0])], 'frequency_Hz', 0)
        self.assertAlmostEqual(result['FWHM_Hz'], 8/3)

    def test_invalid(self):
        for vals in ([0, 0, 0, 0, 0], [1, .5, .1, 0, 0], [0, 1, 0, .9, 0],
                     [0, 1, 1, 0, 0], [0, .1, 1, .1, 0], [0, .6, float('nan'), .6, 0]):
            with self.assertRaises(ValueError):
                measure(enumerate(vals, 1), 'frequency_Hz', 0)


if __name__ == '__main__':
    unittest.main()
