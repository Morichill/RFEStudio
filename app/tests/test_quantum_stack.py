"""Physical and file-format checks for the quantum device → planar TMM bridge."""
import json
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import optics
from quantum_stack import run


def rtd(**kwargs):
    return run(dict({'kind':'rtd', 'a':5, 'b':2.26, 'x':1}, **kwargs))


def qfet(rows):
    return run(dict(kind='qfet', profile=rows))


def nk(model, layer, wavelength):
    key = model['project']['layers'][layer]['mat']
    return complex(*optics.sample(model['materials'][key], [wavelength])[0])


def spectrum(model, waves):
    project = dict(model['project'], wavelengths=waves)
    spec, warnings = optics.spec(project, model['materials'])
    return optics.tmm(spec, warnings)['rows']


class QuantumStackTests(unittest.TestCase):
    def test_import_format_and_double_barrier(self):
        obj = json.loads(json.dumps(rtd(), allow_nan=False))
        self.assertNotIn('settings', obj)
        self.assertEqual(obj['version'], 2)
        p = obj['project']
        self.assertEqual((p['mode'], p['lo'], p['hi'], p['count']), ('tmm', 400, 820, 421))
        ls = p['layers']
        self.assertEqual([l['thickness'] for l in ls], [2.26,5,2.26])
        self.assertEqual([l['alFraction'] for l in ls], [1,0,1])
        self.assertEqual(ls[0]['mat'], ls[2]['mat'])
        self.assertEqual(len(obj['materials']), 2)
        for l in ls:
            self.assertEqual(l['shape'], 'film')
            self.assertFalse(l['incoherent'])
            self.assertRegex(l['color'], '^#[0-9a-f]{6}$')
            self.assertRegex(l['mat'], '^user:[a-z0-9-]+$')
            m = obj['materials'][l['mat']]
            self.assertEqual(m['id'], l['mat'])
            self.assertIn(m['group'], obj['groups'])
            self.assertIn('DOI', m['source'])
            self.assertEqual([r[0] for r in m['rows']], list(range(400,821)))

    def test_exact_tabulations(self):
        for x, key in [(0,'other/AlAs-GaAs/Aspnes-0'),(.315,'other/AlAs-GaAs/Aspnes-31.5'),
                       (.590,'other/AlAs-GaAs/Aspnes-59.0'),(1,'main/AlAs/Rakic')]:
            obj = rtd(x=x or 1)
            for w in (400,501,820):
                self.assertEqual(nk(obj, 0 if x else 1, w), complex(*optics.sample({'id':key},[w])[0]))

    def test_dielectric_interpolation(self):
        for x, xa, xb in [(.1575,.099,.198), (.902,.804,1.)]:
            a, b, m = rtd(x=xa), rtd(x=xb), rtd(x=x)
            for w in (400,550,820):
                ref = ((xb-x)*nk(a,0,w)**2 + (x-xa)*nk(b,0,w)**2)/(xb-xa)
                self.assertAlmostEqual(nk(m,0,w)**2, ref, places=12)
            if xb == 1:
                src = m['materials'][m['project']['layers'][0]['mat']]['source']
                self.assertIn('1.337426', src)
                self.assertIn('1.363586', src)

    def test_linear_profile_and_columns(self):
        # The transport solution and potentials must have no optical effect.
        r = [[i/4, i/80, 120+i, -5, .15, .87] for i in range(81)]
        obj = qfet(r)
        self.assertEqual(len(obj['project']['layers']), 20)
        for j, l in enumerate(obj['project']['layers']):
            self.assertAlmostEqual(l['thickness'], 1)
            self.assertAlmostEqual(l['alFraction'], (j+.5)/20)
        self.assertEqual(spectrum(obj,[450,820]), spectrum(qfet([row[:2] for row in r]),[450,820]))

    def test_off_grid_conservation(self):
        # Irregular sampling, short peaks crossing slice boundaries.
        z = [79.89*(i/320)**2 for i in range(321)]
        x = [.5+.49*math.sin(11*t) for t in z]
        area = math.fsum((b-a)*(u+v)/2 for a,b,u,v in zip(z,z[1:],x,x[1:]))
        ls = qfet([[a,u] for a,u in zip(z,x)])['project']['layers']
        self.assertLessEqual(len(ls),20)
        self.assertAlmostEqual(sum(l['thickness'] for l in ls), z[-1], places=12)
        self.assertAlmostEqual(sum(l['thickness']*l['alFraction'] for l in ls),area,places=12)

    def test_constant_profile_against_airy(self):
        obj = qfet([[i, .419] for i in range(81)])
        self.assertEqual(len(obj['project']['layers']),1)
        import cmath
        for row in spectrum(obj,[400,619,820]):
            w = row['wavelength']
            n = complex(*optics.sample({'id':'other/AlAs-GaAs/Aspnes-41.9'},[w])[0])
            r = (1-n)/(1+n)
            u = cmath.exp(2j*math.pi*n*80/w)
            self.assertAlmostEqual(row['R'],abs(r*(1-u*u)/(1-r*r*u*u))**2,places=12)
            self.assertAlmostEqual(row['T'],abs((1-r*r)*u/(1-r*r*u*u))**2,places=12)

    def test_passive_tmm(self):
        for obj in [rtd(a=15,b=5,x=.05), rtd(a=2,b=.5),qfet([[i/2,i/160] for i in range(161)])]:
            for row in spectrum(obj, list(range(400,821))):
                self.assertAlmostEqual(sum(row[k] for k in 'RTA'),1,places=13)
                self.assertGreaterEqual(min(row[k] for k in 'RTA'),-1e-12)

    def test_bad_geometry(self):
        for item in [None, {}, {'kind':'other'}, {'kind':'rtd'}]:
            with self.assertRaises(ValueError):
                run(item)
        for kw in [dict(a=0),dict(b=.49),dict(b=5.1),dict(x=.049),dict(x=True),
                   dict(x=float('inf')),dict(a=float('nan')),dict(x='0.5')]:
            with self.assertRaises(ValueError):
                rtd(**kw)

    def test_bad_profile(self):
        rows = [[i/2,.2] for i in range(81)]
        for r in [None, rows[1:], rows*4, [[1,.2]]+rows[1:], rows[:-1]+[[39.5,0]],
                  rows[:-1]+[[81,1]], [[i/10,.5] for i in range(81)]]:
            with self.assertRaises(ValueError):
                qfet(r)
        for bad in ([2], [40,1.1], [float('nan'),.3], [40,-1], [40,True], [40,'0']):
            with self.assertRaises(ValueError):
                qfet(rows[:-1]+[bad])


if __name__ == '__main__':
    unittest.main()
