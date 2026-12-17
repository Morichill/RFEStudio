"""Conservation, thermal cycle, complex Fresnel amplitudes and TMM export."""
import math
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import optics
import profile_si as f


class ProfileTests(unittest.TestCase):
    def test_gaussian_and_activation(self):
        r=f.run({})
        x=np.array(r['depth'])
        b=r['stats']
        self.assertAlmostEqual(b['integrated']/1e15,1,places=11)
        self.assertAlmostEqual(b['active']/1e15,.8,places=11)
        self.assertAlmostEqual(b['diffusion'],8.400691826,places=8)
        self.assertAlmostEqual(np.average(x[:,0]**2,weights=x[:,2])-np.average(x[:,0]**2,weights=x[:,1]),b['diffusion']**2,places=7)
        self.assertEqual((b['rp'],b['sd']),(190.3,55.6))
        self.assertLess(b['sheet'],b['sheetBefore'])
        self.assertTrue(np.all(x[:,12]>=0))

    def test_diffusion_budget(self):
        for t in (1150,1200):
            p=dict(preTemp=850,preTime=1800,temp=t,time=14400,dose=1e16,depth=13000,cells=800,count=2)
            stat=f.run(p)['stats']
            d=10.5*(1800*math.exp(-42800/1123.15)+14400*math.exp(-42800/(273.15+t)))
            self.assertAlmostEqual(stat['budget']/d,1)
            self.assertAlmostEqual(stat['integrated']/p['dose'],1,places=5)
            self.assertGreater(f.thermal(f.settings(dict(p,rampDown=40)))[1],d)

    def test_import_neumann_and_sheet(self):
        p=dict(rawProfile=[[0,0],[25,8e19],[40,0],[800,0]],mu=100,activeAfter=.5,temp=1150,time=130)
        r=f.run(p)
        d=40e-7*8e19/2
        self.assertAlmostEqual(r['stats']['dose']/d,1)
        self.assertAlmostEqual(r['stats']['integrated']/d,1)
        self.assertAlmostEqual(r['stats']['sheet'],1/(d*.5*f.QE*100))
        self.assertLess(r['stats']['peak'],8e19)
        self.assertGreaterEqual(min(v[2] for v in r['depth']),0)

    def test_zero_time_and_cap(self):
        r=f.run(dict(time=0,cap=1e18,activeBefore=.7,activeAfter=.7))
        y=np.array(r['depth'])
        np.testing.assert_array_equal(y[:,1],y[:,2])
        self.assertLessEqual(max(y[:,6]),1.001e18)
        spec=np.array(r['spectrum'])
        np.testing.assert_array_equal(spec[:,1:8],spec[:,8:])

    def test_fresnel_and_ellipsometry(self):
        w=np.array([550.])
        n=3.65+.13j
        a=math.radians(70)
        ct=np.sqrt(1-(math.sin(a)/n)**2)
        rs=(math.cos(a)-n*ct)/(math.cos(a)+n*ct)
        rp=(n*math.cos(a)-ct)/(n*math.cos(a)+ct)
        v=f.optical(w,70,[],np.array([n]),0,0,1)[0]
        np.testing.assert_allclose(v,[abs(rs)**2,abs(rp)**2,1-abs(rs)**2,1-abs(rp)**2,
            0,np.degrees(np.arctan(abs(rp/rs))),np.angle(rp/rs,deg=True)%360],atol=1e-12)

    def test_export_agrees_tmm(self):
        r=f.run(dict(angle=0,pack=True,cells=40,rear=True,oxide=3))
        p=r['pack']
        w=[x[0] for x in r['spectrum']]
        def layer(nk,d,inc=False):
            return dict(shape='film',thickness=d,nk=nk,incoherent=inc)
        ls=[layer(optics.sample({'id':f.OX},w),3)]
        ls.extend(layer(nk,p['step']) for nk in p['layers'])
        ls.append(layer(p['bulk'],500000-800,True))
        y=optics.tmm(dict(wavelengths=w,layers=ls),[])['rows']
        np.testing.assert_allclose([[v['R'],v['T'],v['A']] for v in y],np.array(r['spectrum'])[:,[8,10,12]],atol=1e-11)

    def test_sheet_conductance_in_reduced_stack(self):
        r=f.run(dict(pack=True,cells=173,depth=824,mu=215))
        a=r['pack']
        sig=np.array(a['electrical'])[:,1]
        conductance=(sig-a['substrate'][1]).sum()*a['step']*1e-9
        self.assertAlmostEqual(1./conductance,r['stats']['sheet'],places=6)
        np.testing.assert_allclose(np.array(a['electrical'])[:,2],.0215,rtol=1.e-6)

    def test_kdb_layers(self):
        p=dict(kdb=True,lo=403.8,hi=742.4,dose=0,depth=71.4,cells=714,at=12,pack=True)
        r=f.run(p)
        self.assertAlmostEqual(sum(r['pack']['widths']),71.4)
        self.assertAlmostEqual(r['depth'][0][9],3.865)
        self.assertAlmostEqual(r['depth'][0][11],optics.sample({'id':f.SI},[632.8])[0][0])
        self.assertEqual([r['fractions'].count(v) for v in f.FRACTIONS],[4,236,252,222])
        self.assertAlmostEqual(r['pack']['bulk'][0][0],5.567)
        np.testing.assert_allclose(np.array(r['local'])[:,1:],r['pack']['layers'][1])
        self.assertGreater(np.ptp(np.array(r['depth'])[:,11]),1e-4)

    def test_custom_source(self):
        base={'id':'user:test','rows':[[400,3.8,.1],[1600,3.6,.01]]}
        r=f.run(dict(base=base,dose=0))
        self.assertIsNone(r['stats']['sheet'])
        self.assertAlmostEqual(r['local'][0][1],3.8,places=5)
        self.assertGreater(r['local'][0][2],.01)

    def test_limits(self):
        for p in (dict(depth=200),dict(boost=float('nan')),dict(kdb=True),dict(cells=801),
                  dict(rawProfile=[[1,0],[800,0]]),dict(rawProfile=[[0,1],[0,2],[800,1]]),
                  dict(activeAfter=1.1),dict(count=802),dict(wafer=.5),dict(angle=90)):
            with self.assertRaises(ValueError):f.run(p)


if __name__=='__main__':unittest.main()
