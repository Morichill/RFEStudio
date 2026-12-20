"""Independent limits for spatially separate neutral reservoirs and PIC–CR."""
from pathlib import Path
from types import SimpleNamespace
import sys,unittest
import numpy as np
from scipy.constants import e,m_e
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tests.test_neutral_gas import options
from tests.test_kinetic_pic import plasma,grid
import multifluid,neutral_gas


def case():
    s = dict(options(),mcc=True,pic_heat=True,gas_velocity=[[0.,0.,0.],[0.,0.,0.]],
             gas_lines=[[1,0,8000,1,3,1.e8,100],[1,0,12000,1,5,2.e8,150],
                        [2,0,8000,1,3,1.e8,200],[2,8000,12000,3,5,3.e8,300]])
    for row in s['neutral_gases']:
        row[8] = .25
    return s


def state():
    return SimpleNamespace(cr_counts=np.zeros(2),cr_J=0.)


class Components(unittest.TestCase):
    def test_static_split(self):
        g = grid(3)
        g.build(np.arange(g.parents)==13)
        f = plasma(g,**case()).fluids
        before = np.column_stack(f.q)
        f.advance(1.e-10,None)
        f.finish(state())
        np.testing.assert_allclose(np.column_stack(f.q)[:,0:5],before[:,0:5],atol=1.e-13)
        for row in f.summary()['components']:
            self.assertAlmostEqual(sum(row['populations'])/row['atoms'],1.)

    def test_separate_transport(self):
        s = case()
        s['gas_velocity'][0][0] = 400.
        f = plasma(grid(3),**s).fluids
        before = f.totals()
        f.advance(2.e-10,None)
        f.finish(state())
        self.assertGreater(np.ptp(f.q[0][:,0]),0.)
        self.assertAlmostEqual(np.ptp(f.q[1][:,0]),0.)
        self.assertAlmostEqual(f.totals()[0]/before[0],1.)
        for x in f.summary()['components']:
            self.assertAlmostEqual(x['atoms']/(27.e-18*1.e23),1.)

    def test_relaxation(self):
        s = case()
        s['gas_velocity'][0][0] = 200.
        for row,T in zip(s['neutral_gases'],[800.,300.]):
            row.extend([T,1.e-18,1.e-19,.02])
        f = plasma(grid(3),**s).fluids
        before = np.sum(f.q[0][:,1:4]+f.q[1][:,1:4],axis=0)
        f.exchange(1.e-9)
        after = f.summary()
        np.testing.assert_allclose(np.sum(f.q[0][:,1:4]+f.q[1][:,1:4],axis=0),before)
        self.assertLess(after['components'][0]['fields'][0][1],200.)
        self.assertGreater(after['components'][1]['fields'][0][4],300.)
        self.assertGreater(f.unresolved,0.)
        self.assertLess(abs(after['thermal_change_J']+f.unresolved),1.e-12*f.start[0])

    def test_decay(self):
        f = plasma(grid(3),**case()).fluids
        dt = 1.e-10
        f.advance(dt,None)
        f.finish(state())
        np.testing.assert_allclose(f.q[0][:,6],.25e23*np.exp(-1.e8*dt),rtol=1.e-13)
        self.assertAlmostEqual((f.start[1]-f.totals()[1])/f.radiation,1.)

    def test_branching(self):
        s = case()
        s['gas_lines'].append([2,0,12000,1,5,1.e8,20])
        f = plasma(grid(3),**s).fluids
        f.q[1][:,7] = f.q[1][:,6]
        f.q[1][:,6] = 0.
        f.advance(1.e-10,None)
        self.assertAlmostEqual(f.events[3,2]/f.events[4,2],3.)
        self.assertEqual(f.events[2,2],0.)

    def test_pic_work(self):
        p = plasma(grid(3),**case())
        p.data[:,3] = np.sqrt(2*10*e/m_e)
        p.rebin(p.grid)
        w = state()
        initial = p.ke
        f = p.fluids
        f.advance(1.e-14,None)
        p.collide(1.e-6)
        p.rebin(p.grid)
        f.finish(w)
        self.assertTrue(np.all(f.events[:,:2].sum(axis=1)>0))
        self.assertGreater(w.cr_counts[1],0.)
        self.assertAlmostEqual((initial-p.ke)/w.cr_J,1.)
        self.assertAlmostEqual((f.totals()[1]+f.radiation-f.start[1])/w.cr_J,1.)

    def test_shared_inventory(self):
        p = plasma(grid(3),**case())
        f = p.fluids
        f.advance(1.e-14,None)
        p.bath[:,20:] = 0.
        p.bath[0,20] = p.data[0,15]
        def rand(k):
            return np.array([0.,.99]) if k==2 else np.zeros(2)
        _,event,_,_ = neutral_gas.sample(p,np.arange(2),np.zeros(2,int),np.full(2,e*20),
                                       np.full(2,1.e6),1.,rand,np.ones(2,bool))
        np.testing.assert_array_equal(event,[2,0])
        self.assertEqual(p.bath[0,11],1.)

    def test_validation(self):
        s = case()
        neutral_gas.validate(s,{})
        for patch in [dict(cr_transition=1),dict(gas_velocity=[[0.,0.,0.]]),
                      dict(gas_lines=s['gas_lines'][:2]),dict(gas_lines=s['gas_lines']*2),
                      dict(gas_lines=s['gas_lines']+[[2,1,8,1,2,3,4]]),
                      dict(gas_lines=s['gas_lines']+[[2,0,9000,3,5,1,1]])]:
            with self.assertRaises(ValueError):
                neutral_gas.validate(dict(s,**patch),{})

    def test_interrupt(self):
        f = plasma(grid(3),**case()).fluids
        def stop():
            raise InterruptedError()
        with self.assertRaises(InterruptedError):
            f.advance(1.e-10,stop)

    def test_no_lines(self):
        s = case()
        del s['gas_lines']
        p = plasma(grid(3),**s)
        f = p.fluids
        f.advance(1.e-10,None)
        f.finish(state())
        self.assertEqual(p.stride,20)
        self.assertEqual(f.summary()['events'],[])
