"""Placement tests in nm, including point queries on Meep's actual solids."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import optics
import solver
try:
    import meep as mp
    mp.verbosity(0)
except (ImportError, AttributeError):
    mp = None


def job(shape="ellipse", **kwargs):
    layer = dict(name="Test", shape=shape, x=120, y=60, thickness=120,
                 mat=dict(id="constant", n=1.7, k=0), nk=[[1.7, 0]])
    layer.update(kwargs)
    return dict(wavelengths=[600], layers=[layer], px=240, py=240,
                dx=20, r=200, t=200, pad=180, pml=420, pol="Ex", decay=18)


class Placement(unittest.TestCase):
    def test_project_to_solver(self):
        project = job(cx=12.5, cy=-38, angle=71)
        converted, _ = optics.spec(project, {})
        layer = converted["layers"][0]
        self.assertEqual((layer["cx"], layer["cy"], layer["angle"]), (12.5, -38, 71))
        self.assertFalse(solver._mirrored(converted))
        old, _ = optics.spec(job(), {})
        self.assertTrue(solver._mirrored(old))
        self.assertEqual(solver._frame(old["layers"][0]), (0, 0, 1, 0))
        for key in ("cx", "cy", "angle"):
            self.assertFalse(solver._mirrored(job(**{key: -1})))

    def test_invalid_parameters(self):
        for key in ("cx", "cy", "angle"):
            for value in (True, "1", None, math.nan, math.inf, -math.inf):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    solver.validate(job(**{key: value}))
        with self.assertRaises(ValueError):
            solver.validate(job("sphere", x=100))

    def test_rotated_footprint(self):
        # A long ellipse can fit when rotated, even if its local axis X
        # is longer than the width of the rectangular computational cell.
        spec = job(angle=-90, x=280, y=60)
        spec["py"] = 320
        solver.validate(spec)
        self.assertEqual(solver._footprint(spec["layers"][0]), (60, 280))
        spec["layers"][0]["angle"] = 0
        with self.assertRaises(ValueError):
            solver.validate(spec)
        w, h = solver._footprint(job(angle=45)["layers"][0])
        self.assertAlmostEqual(w, math.sqrt((120**2 + 60**2)/2))
        self.assertAlmostEqual(h, w)
        for shape in ("square", "pyramid"):
            solver.validate(job(shape, cx=40))
            with self.assertRaises(ValueError):
                solver.validate(job(shape, angle=45, cx=40))

    def test_tangent_and_outside(self):
        for shape in solver.SHAPES[1:]:
            spec = job(shape, angle=32)
            layer = spec["layers"][0]
            for key, width in zip(("cx", "cy"), solver._footprint(layer)):
                for sign in (-1, 1):
                    with self.subTest(shape=shape, key=key, sign=sign):
                        layer[key] = sign*(120 - width/2)
                        solver.validate(spec)
                        layer[key] += sign*1e-4
                        with self.assertRaises(ValueError):
                            solver.validate(spec)
                        layer[key] = 0


@unittest.skipUnless(mp, "PyMeep unavailable")
class MeepPlacement(unittest.TestCase):
    def test_positions_and_orientation(self):
        # +30° puts the local long axis in the (+x,+y) quadrant.
        angle = math.pi/6
        c, s = math.cos(angle), math.sin(angle)
        def point(u, v, depth):
            return mp.Vector3((20 + c*u - s*v)/1000, (-20 + s*u + c*v)/1000,
                              (17 + depth)/1000)
        for shape in solver.SHAPES[1:]:
            with self.subTest(shape=shape):
                spec = job(shape, cx=20, cy=-20, angle=30)
                solver.validate(spec)
                solid, = solver._geometry(mp, spec, 0, .017)
                for got, expected in zip(solid.center, (.02, -.02, .077)):
                    self.assertAlmostEqual(got, expected)
                self.assertIn(point(0, 0, 60), solid)
                self.assertNotIn(point(92, 0, 60), solid)
                self.assertNotIn(point(0, 0, -3), solid)
                self.assertNotIn(point(0, 0, 125), solid)
                if shape in ("cone", "pyramid"):
                    self.assertIn(point(42, 0, 104), solid)
                    self.assertNotIn(point(42, 0, 16), solid)
                if shape in ("square", "pyramid"):
                    # A corner projects outside an unrotated square of equal size.
                    self.assertIn(point(49, 49, 108), solid)
                    self.assertNotIn(point(64, 0, 108), solid)
                if shape == "ellipse":
                    self.assertIn(point(50, 0, 60), solid)
                    self.assertNotIn(point(0, 50, 60), solid)
                if shape == "sphere":
                    self.assertIn(point(55, 0, 60), solid)
                    self.assertNotIn(point(55, 0, 10), solid)

    def test_independent_offsets_and_depths(self):
        spec = job("circle", cx=30, cy=-50)
        spec["layers"].extend([job("film")["layers"][0],
                               job("square", cx=-20, cy=25, angle=8)["layers"][0]])
        solver.validate(spec)
        solids = solver._geometry(mp, spec, 0, -.18)
        for solid, expected in zip(solids, ((.03,-.05,-.12), (0,0,0), (-.02,.025,.12))):
            for got, target in zip(solid.center, expected):
                self.assertAlmostEqual(got, target)

    def compare_power(self, first, second, tolerance):
        rows = []
        for spec in (first, second):
            solver.validate(spec)
            row, _ = solver._point(mp, spec, 0, lambda *_: None)
            self.assertGreater(row["R"], .0005)
            self.assertLess(abs(row["A"]), .0002)
            rows.append(row)
        for key in "RTA":
            self.assertAlmostEqual(rows[0][key], rows[1][key], delta=tolerance)

    def test_translation_keeps_power(self):
        self.compare_power(job("circle"), job("circle", cx=20, cy=-40), 1e-5)

    def test_rotating_ellipse_exchanges_axes(self):
        self.compare_power(dict(job(), pol="Ey"), job(cx=20, cy=-40, angle=90), 1e-4)


if __name__ == "__main__":
    unittest.main()
