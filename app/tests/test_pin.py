"""Small-signal Si PIN detector, independent limiting cases and regressions."""
import json
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import photodiode as pd
from catalog_src import ri


class TestPin(unittest.TestCase):
    def test_collection_against_quadrature(self):
        # Direct integral of the hyperbolic solution (independent of scaled
        # exponential evaluation), including the removable pole at alpha L=1.
        H, L, D = 90e-6, 40e-6, .003
        n = 4000
        for alpha in (1/L, 4e3, 5e4):
            for S in (0., 1e4):
                for front in (False, True):
                    def f(y):
                        return math.cosh(y/L) + S*L/D * math.sinh(y/L)
                    def g(x):
                        return f(x if front else H-x) * alpha * math.exp(-alpha*x) / f(H)
                    expected = sum(g(H*(j+.5)/n) for j in range(n))*H/n
                    actual = pd._diffusion(alpha, H, L, D, S, front)
                    self.assertAlmostEqual(expected, actual, delta=1.5e-7)

    def test_photo_balance(self):
        result = pd.run({"count":1001, "steps":501, "lo":250, "hi":1450,
                         "front_b":1e7, "rear_b":1e7, "tau_b":.001, "shade":18})
        json.dumps(result, allow_nan=False)
        for s in result["states"]:
            self.assertEqual(len(s["sweep"]),501)
            self.assertEqual(len(s["spectrum"]),1001)
            for w, resp, eqe, absorbed, R, emit, drift, rest, alpha in s["spectrum"]:
                self.assertTrue(0 <= eqe <= absorbed <= .82 * (1 - R) + 1e-14)
                self.assertAlmostEqual(eqe, emit+drift+rest, places=12)
                self.assertAlmostEqual(resp, w * eqe / 1239.841984332, places=11)
                self.assertGreaterEqual(alpha, 0)
        shaded = pd.run({"shade":100})["states"][0]
        self.assertEqual(shaded["probe"][1:4], [0.,0.,0.])

    def test_bare_fresnel_and_quarter_wave(self):
        w = 905
        n, k = ri.nk(pd.OPTICS, .905)
        bare = pd.run({"probe":w})["states"][0]
        coat = pd.run({"probe":w, "index":math.sqrt(n), "coat":w/(4*math.sqrt(n))})["states"][0]
        self.assertAlmostEqual(bare["probe"][4],((n-1)**2+k*k)/((n+1)**2+k*k))
        self.assertLess(coat["probe"][4],1e-5)
        self.assertGreater(coat["probe"][1], bare["probe"][1])

    def test_cv_area_and_linearization(self):
        x=pd.run({"steps":5, "compare":False})
        rows=x["states"][0]["sweep"]
        self.assertEqual(len(x["states"]),1)
        for u, c, w, dark, gen, diff in rows:
            self.assertAlmostEqual(c*w, 11.7*8.8541878128)
            self.assertAlmostEqual((rows[0][1]/c)**2, 1 + u/x["vbi"])
            self.assertAlmostEqual(dark, gen+diff)
        self.assertEqual(rows[0][3:], [0.,0.,0.])
        double=pd.run({"area":2})["states"][0]["work"]
        self.assertAlmostEqual(double[1], 2*rows[1][1])
        self.assertAlmostEqual(double[3], 2*rows[1][3])

    def test_full_depletion(self):
        x=pd.run({"base":15,"steps":21,"vmax":20,"compare":False})
        a=x["states"][0]
        self.assertGreater(a["vfd"],0)
        self.assertLess(a["vfd"],5)
        for row in a["sweep"][5:]:
            self.assertAlmostEqual(row[2],15)
            self.assertAlmostEqual(row[1],a["work"][1])
        self.assertEqual(a["probe"][7],0)
        self.assertTrue(x["warnings"])

    def test_independent_lifetimes(self):
        a,b = pd.run({"tau_b":10,"tau_g_b":40})["states"]
        self.assertEqual(a["spectrum"],b["spectrum"])
        self.assertAlmostEqual(a["work"][4],2*b["work"][4])
        self.assertEqual(a["work"][5],b["work"][5])
        a,b = pd.run({"tau_g_b":20})["states"]
        self.assertEqual(a["work"][4],b["work"][4])
        self.assertGreater(b["probe"][2],a["probe"][2])
        self.assertLess(b["work"][5],a["work"][5])

    def test_surfaces_and_thickness(self):
        a,b=pd.run({"tau_b":10,"tau_g_b":20,"front_b":1e6,"rear_b":1e6})["states"]
        self.assertGreater(a["probe"][5], b["probe"][5])
        self.assertGreater(a["probe"][7], b["probe"][7])
        self.assertLess(a["work"][5], b["work"][5])
        a,b=pd.run({"base_b":100,"tau_b":10})["states"]
        self.assertGreater(a["probe"][3],b["probe"][3])
        self.assertGreater(a["vfd"],b["vfd"])

    def test_invalid_inputs(self):
        for d in ([], {"count":1002}, {"steps":502}, {"steps":2.5}, {"front":-1},
                  {"compare":"no"}, {"lo":200}, {"hi":1500}, {"bias":21}, {"tau":0},
                  {"vmax":math.inf}, {"area":math.nan}, {"power":True}, {"id":"wrong"}):
            with self.subTest(d=d), self.assertRaises(ValueError):
                pd.run(d)

    def test_demo(self):
        path=Path(__file__).resolve().parents[2]/"examples"/"pin_si.optics.json"
        x=pd.run({})
        # Packaged self-test can also run on just the application directory.
        if path.is_file():
            demo=json.loads(path.read_text(encoding="utf-8"))["settings"]["pin"]
            self.assertEqual(pd.run(demo),x)
        a,b=x["states"]
        self.assertAlmostEqual(a["current_uA"],.46000092,places=7)
        self.assertAlmostEqual(a["work"][3],1.85105092,places=7)
        self.assertAlmostEqual(b["work"][3],.46833208,places=7)
        self.assertEqual(a["work"][1],b["work"][1])


if __name__ == "__main__":
    unittest.main()
