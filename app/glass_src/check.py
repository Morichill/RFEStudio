"""Offline smoke tests for the shipped glazing catalog. Run python glass_src/check.py."""
import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from glass_src import glass


class CatalogTests(unittest.TestCase):
    def test_inventory(self):
        expected={'glass':62,'unit':207,'window':35,'spectral':17,'model':144}
        self.assertEqual({s:glass.count(shelf=s) for s in glass.shelves()},expected)
        items=glass.search(limit=999)
        self.assertEqual(len(items),glass.count())
        self.assertEqual(len(items),len(set(d['id'] for d in items)))
        self.assertEqual(glass.search('CLEAR',limit=9,offset=1),glass.search('clear',limit=10)[1:])
        self.assertGreater(glass.count('АРГОН двухкамерный'),0)
        self.assertEqual(glass.count("Xx7Y8' OR 1 = 1"),0)
        with self.assertRaises(ValueError):
            glass.details('gl:absent')

    def test_data(self):
        for d in glass.search(limit=999):
            with self.subTest(id=d['id']):
                entry=glass.details(d['id'])
                self.assertEqual(d,{k:entry[k] for k in d})
                self.assertTrue(entry['source'] and entry['comments'])
                layers=entry['layer_data']
                if d['thickness_mm'] is not None:
                    self.assertAlmostEqual(d['thickness_mm'],sum(layer['thickness_mm'] for layer in layers))
                for band in ['solar','visible']:
                    for s in ['_r','_rb']:
                        a,b=d[band+'_t'],d[band+s]
                        if a is not None and b is not None:
                            tol=.009 if d['id']=='gl:nfrc-21515' else .00001
                            self.assertTrue(0<=a<=1 and 0<=b<=1 and a+b<=1+tol)
                spec=entry['spectrum']
                if spec:
                    self.assertEqual([d['lo'],d['hi']],[spec[0][0],spec[-1][0]])
                    last=0
                    for w,t,r,b in spec:
                        self.assertGreater(w,last)
                        last=w
                        tol=.009 if d['id']=='gl:nfrc-21515' else .00001
                        self.assertTrue(min(t,r,b)>=0 and t+max(r,b)<=1+tol)

    def test_rubin(self):
        from optics import spec, tmm
        grid=list(range(320,2501,10))
        presets=[d for d in (glass.details(r['id']) for r in glass.search(limit=500)) if 'preset' in d]
        self.assertEqual(len(presets),59)
        for d in presets:
            with self.subTest(id=d['id']):
                p=dict(layers=d['preset'],wavelengths=grid,px=100,py=100,dx=10,
                       r=200,t=200,pol='Ex',pad=300,pml=500)
                total=sum(layer['thickness'] for layer in p['layers'])
                self.assertAlmostEqual(total/1e6,d['thickness_mm'])
                result=tmm(*spec(p,{}))
                self.assertEqual(result['warnings'],[])
                for row in result['rows']:
                    self.assertTrue(all(0<=row[k]<=1 for k in ('T','R','A')))

    def test_reciprocity_and_sidedness(self):
        def sample(key):
            row=glass.details('gl:nfrc-'+key)
            return next(t for t in row['spectrum'] if t[0]==.55)
        def model(key):
            row=glass.details('gl:stack-'+key)
            return next(t for t in row['spectrum'] if t[0]==.55)
        for a,b in itertools.product(('102','103','9803','1042','9923','229'),repeat=2):
            _,ta,fa,ba=sample(a)
            _,tb,fb,bb=sample(b)
            if a=='9923':
                fa,ba=ba,fa
            if b in ('1042','229'):
                fb,bb=bb,fb
            _,t,r,s=model(a+'-'+b)
            self.assertAlmostEqual(t,ta*tb/(1-ba*fb),places=8)
            self.assertAlmostEqual(r,fa+ta**2*fb/(1-ba*fb),places=8)
            self.assertAlmostEqual(s,bb+tb**2*ba/(1-ba*fb),places=8)
        self.assertIsNone(glass.details('gl:nfrc-913')['solar_t'])
        self.assertAlmostEqual(glass.details('gl:nfrc-102')['visible_t'],.899,places=3)


if __name__=='__main__':
    unittest.main()
