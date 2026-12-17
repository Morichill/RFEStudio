"""Convergence policy, preflight and an independent Fresnel check in PyMeep."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import refine
import solver


def slab():
    return dict(mode='meep', layers=[dict(shape='film',name='Плёнка',thickness=120,nk=[[1.5,0]]*3)],
                wavelengths=[500,600,700], dx=15, pml=500, pad=300, r=200,t=200,
                pol='Ex',decay=24)


def scripted(p,options,values,report=lambda *a:None):
    it=iter(values)
    def point(mp,s,i,update):
        update(i,0,.5)
        update(i,1,0.)
        r,t=next(it)
        return dict(wavelength=s['wavelengths'][i],R=r,T=t,A=1-r-t),[]
    with patch.object(refine,'_meep',return_value=None),patch.object(solver,'_point',side_effect=point):
        return refine.solve(p,options,report)


class RefineTests(unittest.TestCase):
    def test_preflight_raw_plan(self):
        s=slab()
        del s['layers'][0]['nk']
        s.update(mode='tmm',dx=80, pml=120)
        original=copy.deepcopy(s)
        last=refine.estimate(s,dict(levels=3,factor=2))
        self.assertEqual(last['dx'],7.5)
        self.assertEqual(last['mode'],'meep')
        self.assertEqual(s,original)

    def test_periodic_alignment(self):
        s=slab()
        s.update(px=337.5,py=225,dx=26)
        s['layers'][0].update(shape='ellipse',x=120,y=19.5)
        _,steps,geometry=refine._plan(s,{'levels':5})
        self.assertEqual(steps[0],18.75)
        self.assertEqual(geometry['axis'],'Y')
        self.assertEqual(steps[-1],refine.estimate(s,{'levels':5})['dx'])
        counts=[]
        for dx in steps:
            job=dict(s,dx=dx)
            solver.validate(job)
            counts.append(math.prod(refine._grid(job)))
        self.assertTrue(all(b>a for a,b in zip(counts,counts[1:])))
        # A long axis can fit the other dimension after rotation.
        s.update(px=225,py=337.5)
        s['layers'][0].update(x=300,angle=90)
        solver.validate(refine.estimate(s,{}))
        s['layers'][0].update(cy=25)
        with self.assertRaises(ValueError):
            refine.estimate(s,{})

    def test_limits(self):
        for opts in ({'factor':1},{'factor':math.inf},{'start':0},{'start':True},
                     {'tol':math.nan},{'tol':1},{'levels':7},{'levels':2,'stable':2},
                     {'levels':3.5},{'stable':0},{'other':4}):
            with self.subTest(opts=opts),self.assertRaises(ValueError):
                refine.estimate(slab(),opts)
        island=slab()
        island.update(px=300,py=250)
        island['layers'][0].update(shape='circle',x=110)
        for job in [dict(slab(),wavelengths=[]),dict(slab(),wavelengths=[500,500]),
                    dict(slab(),wavelengths=list(range(400,432))),
                    dict(island,wavelengths=list(range(400,410))),
                    dict(island,px=321.123451),dict(island,py=100),
                    dict(slab(),layers=[{'incoherent':True,'thickness':100}])]:
            with self.assertRaises(ValueError):
                refine.estimate(job,{})
        with self.assertRaisesRegex(ValueError,'предел'):
            refine.solve(island,{'start':.1},lambda *a:None)

    def test_worst_absorption_over_all_wavelengths(self):
        low=[dict(wavelength=w,R=.3,T=.5,A=.2) for w in [500,600,700]]
        high=copy.deepcopy(low)
        high[0].update(R=.32,T=.48)
        high[1].update(R=.32,T=.53,A=.15)
        diff=refine._difference(low,high)
        self.assertAlmostEqual(diff['delta'],.05)
        self.assertEqual((diff['worst'],diff['wavelength']),('A',600))
        self.assertAlmostEqual(diff['channels']['T'],.03)
        high[2]['wavelength']=710
        with self.assertRaises(ValueError):
            refine._difference(low,high)

    def test_confirmation_resets_and_stops_early(self):
        s=slab()
        old=copy.deepcopy(s)
        snapshots=[]
        progress=[]
        def report(pc,text,partial=None):
            progress.append(pc)
            if partial:
                snapshots.append(partial)
        values=[(r,.5) for r in [.2,.201,.24,.241,.242] for _ in range(3)]
        result=scripted(s,dict(levels=6),values,report)
        self.assertEqual(progress,sorted(progress))
        self.assertEqual((progress[0],progress[-1]),(0,100))
        self.assertEqual([len(x['levels']) for x in snapshots],[1,2,3,4,5])
        self.assertEqual([x['stable'] for x in snapshots],[0,1,0,1,2])
        self.assertTrue(result['converged'])
        self.assertIsNone(snapshots[0]['delta'])
        self.assertEqual(s,old)
        json.dumps(result,allow_nan=False)

    def test_nonconvergence(self):
        out=scripted(slab(),dict(levels=2),[(.2,.7)]*3+[(.1,.8)]*3)
        self.assertTrue(out['done'])
        self.assertFalse(out['converged'])
        self.assertIn('Не сошлось',out['status'])
        self.assertAlmostEqual(out['delta'],.1)
        self.assertEqual(len(out['rows']),3)

    def test_invalid_flux_not_converged(self):
        out=scripted(slab(),dict(levels=2),[(.8,.4)]*6)
        self.assertEqual(out['delta'],0)
        self.assertFalse(out['converged'])
        self.assertFalse(out['levels'][-1]['physical'])
        self.assertTrue(out['warnings'])

    def test_cancel(self):
        def stop(pc,label,partial=None):
            if pc>0:
                raise InterruptedError('Стоп')
        with self.assertRaises(InterruptedError):
            scripted(slab(),{},[(.1,.9)],stop)

    @unittest.skipUnless(importlib.util.find_spec('meep') is not None, 'PyMeep unavailable')
    def test_real_meep_matches_slab(self):
        s=slab()
        s['wavelengths']=[600]
        s['layers'][0]['nk']=[[1.5,0]]
        out=refine.solve(s,dict(levels=3,stable=1,tol=.005),lambda *a:None)
        self.assertTrue(out['converged'])
        self.assertEqual(len(out['levels']),2)
        r=(1-1.5)/(1+1.5)
        f=4*r*r/(1-r*r)**2*math.sin(2*math.pi*120*1.5/600)**2
        expected=f/(1+f)
        self.assertAlmostEqual(out['rows'][0]['R'],expected,delta=.003)
        self.assertLess(abs(out['rows'][0]['A']),.001)


if __name__=='__main__':
    unittest.main()
