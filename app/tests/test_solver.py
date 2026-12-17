"""Run with the serial Meep Python: python tests/test_solver.py -v"""
import cmath
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import solver
try:
    import meep as mp
    mp.verbosity(0)
except (ImportError,AttributeError):
    mp = None


def job(shape="film", dx=20, nk=(1.5,0), pol="Ex"):
    return dict(wavelengths=[600], layers=[dict(name="Sample",thickness=120,
        x=120,y=80,nk=[list(nk)],shape=shape)], px=240,py=240,r=200,t=200,
        pad=180,pml=420,pol=pol,dx=dx)


def fresnel(nk, thickness=120, wavelength=600):
    n = complex(*nk)
    r = (1-n)/(1+n)
    q = cmath.exp(2j*math.pi*n*thickness/wavelength)
    R = abs(r*(1-q*q)/(1-r*r*q*q))**2
    T = abs((1-r*r)*q/(1-r*r*q*q))**2
    return R,T,1-R-T


class Validation(unittest.TestCase):
    def test_bad_values(self):
        for kwargs in (dict(dx=0),dict(dx=300),dict(pol="Hz"),dict(wavelengths=[-5]),
                dict(r=0),dict(t=20),dict(pad=0),dict(pml=20),dict(layers=[])):
            with self.assertRaises(ValueError):
                solver.validate(dict(job(),**kwargs))
        for spec in (job("sphere",dx=17), job("unknown"),job(nk=(1,-0.01)),
                     job(nk=(1,math.nan)),job(nk=(0,0))):
            with self.assertRaises(ValueError):
                solver.validate(spec)

    def test_json_error(self):
        with tempfile.TemporaryDirectory() as d:
            src,dst=Path(d)/"in.json",Path(d)/"out.json"
            src.write_text("{}",encoding="utf-8")
            self.assertEqual(solver.run(src,dst),1)
            obj=json.loads(dst.read_text(encoding="utf-8"))
            self.assertTrue(obj["error"] and obj["done"])
            src.write_text(json.dumps(job()),encoding="utf-8")
            Path(str(dst)+".cancel").touch()
            self.assertEqual(solver.run(src,dst),1)
            self.assertIn("остановлен",json.loads(dst.read_text(encoding="utf-8"))["error"])


@unittest.skipUnless(mp,"PyMeep unavailable")
class FDTD(unittest.TestCase):
    def run_point(self, spec):
        solver.validate(spec)
        row, notes=solver._point(mp,spec,0,lambda *_:None)
        self.assertFalse(notes)
        return row

    def test_fresnel(self):
        for nk in [(1,0),(1.5,0),(1.7,.15),(.4,2)]:
            with self.subTest(nk=nk):
                row=self.run_point(job(dx=2,nk=nk))
                for key,value in zip("RTA",fresnel(nk)):
                    self.assertAlmostEqual(row[key],value,delta=.005)

    def test_islands(self):
        reflected={}
        for shape in solver.SHAPES[1:]:
            with self.subTest(shape=shape):
                row=self.run_point(job(shape))
                self.assertLess(abs(row["A"]),.002)
                self.assertGreater(row["R"],.0005)
                reflected[shape]=row["R"]
        self.assertAlmostEqual(reflected["circle"],self.run_point(job("circle",pol="Ey"))["R"],delta=.00005)
        self.assertGreater(abs(reflected["ellipse"]-self.run_point(job("ellipse",pol="Ey"))["R"]),.0001)

    def test_multilayer(self):
        spec = job(dx=5)
        spec["layers"] *= 2
        row = self.run_point(spec)
        self.assertAlmostEqual(row["R"],fresnel((1.5,0),240)[0],delta=.001)


if __name__ == "__main__":
    unittest.main()
