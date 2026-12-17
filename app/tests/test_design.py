"""Integration with serial PyMeep and the same TMM model as the editor."""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import design, optics
try:
    import meep
except ImportError:
    meep = None


def sample(shape='film', mode='tmm'):
    return dict(mode=mode,px=240,py=240,r=200,t=200,pad=180,pml=420,dx=20,pol='Ex',decay=18,
                wavelengths=[600],layers=[dict(name='Film',shape=shape,thickness=120,
                x=120,y=80,nk=[[1.5,0]],incoherent=False)])


def options(**kw):
    d=dict(metric='R',goal='max',budget=50,variables=[dict(layer=0,field='thickness',lo=40,hi=180)])
    return dict(d,**kw)


def silent(*args):
    pass


class DesignTests(unittest.TestCase):
    def test_quarter_wave(self):
        obj=sample()
        unchanged=deepcopy(obj)
        reports=[]
        r=design.solve(obj,options(),lambda *args:reports.append(args))
        self.assertEqual(obj,unchanged)
        self.assertAlmostEqual(r['best']['values'][0],100,delta=.003)
        self.assertAlmostEqual(r['best']['score'],((1.5**2-1)/(1.5**2+1))**2,places=9)
        self.assertLessEqual(r['evaluations'],50)
        self.assertEqual(len(set(tuple(v['values']) for v in r['history'])),r['evaluations'])
        self.assertEqual([x[0] for x in reports],sorted(x[0] for x in reports))
        self.assertEqual(reports[-1][0],100)
        self.assertEqual(reports[-1][-1]['score'],r['best']['score'])
        json.dumps(r,allow_nan=False)

    def test_lossy_agreement(self):
        s=sample()
        s['layers'][0]['nk']=[[1.7,.1]]*3
        s['wavelengths']=[480,530,600]
        o=options(metric='A',goal='max',aggregate='worst')
        r=design.solve(s,o,silent)
        s['layers'][0]['thickness']=r['best']['values'][0]
        self.assertEqual(optics.tmm(s,[])['rows'],r['best']['rows'])
        self.assertEqual(r['best']['score'],min(v['A'] for v in r['best']['rows']))
        self.assertGreater(r['best']['score'],r['initial']['score'])

    def test_multi_and_match(self):
        s=sample()
        s['layers'].append(dict(s['layers'][0],nk=[[2.45,0]],thickness=86))
        o=options(goal='match',target=.2,budget=110)
        o['variables'].append(dict(layer=1,field='thickness',lo=20,hi=130))
        r=design.solve(s,o,silent)
        self.assertAlmostEqual(r['best']['rows'][0]['R'],.2,delta=.0001)
        self.assertLess(r['best']['score'],r['initial']['score'])
        self.assertEqual(design.solve(s,o,silent),r)
        self.assertEqual(len(r['best']['values']),2)
        for key in ('initial','best'):
            self.assertAlmostEqual(r[key]['score'],abs(.2-r[key]['rows'][0]['R']))

    def test_aggregate(self):
        rows=[dict(T=.2),dict(T=.6)]
        self.assertAlmostEqual(design._quality(rows,options(metric='T',goal='match',target=.6,aggregate='mean')),.4/math.sqrt(2))
        self.assertEqual(design._quality(rows,options(metric='T',goal='min',aggregate='worst')),.6)

    def test_cancel_and_bounds(self):
        def stop(*args):
            if args[0]>0:raise InterruptedError()
        with self.assertRaises(InterruptedError):design.solve(sample(),options(),stop)
        for kw in [dict(metric='B'),dict(metric='A'),dict(goal='match',target=2),dict(budget=True),
                   dict(budget=601),dict(variables=[]),dict(variables=options()['variables']*2),
                   dict(variables=[dict(layer=0,field='x',lo=20,hi=150)]),
                   dict(variables=[dict(layer=0,field='thickness',lo=10,hi=119)])]:
            with self.assertRaises(ValueError):design.solve(sample(),options(**kw),silent)
        with self.assertRaises(ValueError):design.estimate(sample('circle'),options())
        with self.assertRaises(ValueError):design.estimate(sample('circle','meep'),options())

    def test_estimate_before_nk(self):
        s=sample('sphere','meep')
        del s['layers'][0]['nk']
        o=options(budget=6,variables=[dict(layer=0,field='x',lo=80,hi=190)])
        p=design.estimate(s,o)
        self.assertEqual(p['layers'][0]['thickness'],190)
        self.assertEqual(p['layers'][0]['x'],190)
        self.assertEqual(s['layers'][0]['thickness'],120)
        s['layers'][0].update(cx=30)
        with self.assertRaises(ValueError):design.estimate(s,o)

    def test_rotated_bounds(self):
        s=sample('ellipse','meep')
        s['px']=100
        s['layers'][0]['angle']=90
        o=options(budget=4,variables=[dict(layer=0,field='x',lo=40,hi=230)])
        self.assertEqual(design.estimate(s,o)['layers'][0]['x'],230)
        s['layers'][0]['angle']=45
        with self.assertRaises(ValueError):design.estimate(s,o)


@unittest.skipUnless(meep,'PyMeep unavailable')
class MeepDesignTests(unittest.TestCase):
    def test_meep_1d(self):
        s=sample(mode='meep')
        s['dx']=5
        r=design.solve(s,options(budget=10),silent)
        self.assertGreater(r['best']['score'],r['initial']['score'])
        self.assertAlmostEqual(r['best']['score'],((1.5**2-1)/(1.5**2+1))**2,delta=.004)
        self.assertAlmostEqual(r['best']['values'][0],100,delta=6)

    def test_meep_3d(self):
        s=sample('ellipse','meep')
        s.update(px=160,py=160,dx=20,decay=10)
        o=options(budget=4,variables=[dict(layer=0,field='x',lo=80,hi=160),
                                     dict(layer=0,field='y',lo=40,hi=120)])
        r=design.solve(s,o,silent)
        self.assertGreater(r['best']['score'],r['initial']['score'])
        self.assertEqual(r['evaluations'],4)
        self.assertGreater(r['best']['values'][1],80)
        self.assertGreater(r['best']['values'][0],120)


if __name__=='__main__':unittest.main()
