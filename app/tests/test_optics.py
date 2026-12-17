"""Small analytical and integration checks without Meep."""
import unittest
import sys
import json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import optics as o
from glass_src import glass

class OpticalChecks(unittest.TestCase):
    def test_interpolation(self):
        m={'id':'user:test','rows':[[400,1.4,0],[600,1.6,.02]]}
        self.assertEqual(o.sample(m,[500]),[[1.5,.01]])
        with self.assertRaises(ValueError):o.sample(m,[399])
        self.assertIsNone(o.sample(m,[399],False)[0])

    def test_air_glass(self):
        s=dict(wavelengths=[600],layers=[dict(thickness=100,incoherent=False,nk=[[1.5,0]],shape='film')])
        r=o.tmm(s,[])['rows'][0]
        self.assertAlmostEqual(r['R'],4*.04/1.04**2)
        self.assertAlmostEqual(r['A'],0)
        s['layers'][0].update(thickness=4e6,incoherent=True)
        r=o.tmm(s,[])['rows'][0]
        self.assertAlmostEqual(r['R'],2*.04/1.04)
        self.assertAlmostEqual(r['A'],0)

    def test_catalogue(self):
        self.assertEqual(len(o.ri.n2_references()),240)
        self.assertAlmostEqual(o.sample({'id':'main/SiO2/Malitson'},[550])[0][0],1.45991,places=5)
        self.assertEqual(o.sample({'id':'ec:ito'},[400])[0][0],2.1814866)

    def test_windows(self):
        p=json.loads((o.BASE/'ui/demo.json').read_text('utf8'))
        p['wavelengths']=list(range(320,2501,10))
        n=0
        for item in glass.search(limit=999):
            preset=glass.details(item['id']).get('preset')
            if not preset: continue
            n+=1
            p['layers']=preset
            rows=o.tmm(*o.spec(p,{}))['rows']
            for row in rows:
                for k in 'RTA':self.assertTrue(-1e-8<=row[k]<=1.00000001)
        self.assertEqual(n,59)
if __name__=='__main__':unittest.main()
