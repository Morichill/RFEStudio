from pathlib import Path
import math,unittest,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import impedance

class Impedance(unittest.TestCase):
    def setUp(self):
        self.layer=dict(shape='film',thickness=1000,sigma=.01,eps_r=10)
        self.d=dict(length=1,width=1,contacts=0,start=100,end=1e5,count=60,
                    direction='across',layers=[self.layer,self.layer])
    def test_stack(self):
        out=impedance.run(self.d)
        self.assertAlmostEqual(out['Rdc'],200)
        self.assertAlmostEqual(out['Cgeom']*1e12,44.270939064)
        self.assertAlmostEqual(out['rows'][2][-1]*1e12,44.270939064)
        self.d['direction']='along'
        self.assertAlmostEqual(impedance.run(self.d)['Rdc']/1e6,50)
    def test_insulator(self):
        self.layer['sigma']=None
        with self.assertRaises(ValueError):impedance.run(self.d)
        self.d['insulator']=True
        a=impedance.run(self.d)
        self.assertIsNone(a['Rdc'])
        self.assertAlmostEqual(a['rows'][0][4],-90)
        self.assertAlmostEqual(a['rows'][0][3]*2*math.pi*self.d['start']*a['Cgeom'],1)
    def test_reject_island(self):
        self.layer['shape']='sphere'
        with self.assertRaises(ValueError):impedance.run(self.d)

if __name__=='__main__':unittest.main()
