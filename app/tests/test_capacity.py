import json, os, sys, tempfile, time, unittest
from unittest.mock import patch,Mock
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import capacity as c
import server

P=Path(__file__).resolve().parents[1]
def optical(n=13):
    p=json.loads((P/'ui/demo.json').read_text('utf8'))
    p['wavelengths']=[500]*n
    return {'project':p,'materials':{}}
M=2**20
def room(**changes):
    return {**dict(ram=16*1024*M,disk=24*1024*M,errors=[],notes=[],host=None),**changes}

class Capacity(unittest.TestCase):
    def test_cells_and_spectra(self):
        d=optical();a=c.estimate('run',d)
        self.assertEqual(a['shape'],[36,36,274])
        d['project']['dx']=5
        b=c.estimate('run',d)
        self.assertGreater(b['ram'],a['ram']*3)
        f=c.estimate('run',optical(5001))
        self.assertGreater(f['disk'],a['disk'])
        d['project']['dx']=.5
        self.assertFalse(c.assess(c.estimate('run',d),room())['ok'])
        d['project']['mode']='tmm'
        self.assertTrue(c.estimate('run',d)['limits'])
    def test_no_ram_no_disk(self):
        a=c.estimate('run',optical())
        for s in (room(ram=a['ram']),room(disk=1024),room(errors=['Недоступен диск'])):
            self.assertFalse(c.assess(a,s)['ok'])
        self.assertTrue(c.assess(a,room())['ok'])
    def test_ram_disk_os_minimum_and_stale(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/'status.json'
            host=dict(version=1,ram_available=3*1024*M,disk_free=50*M,commit_available=200*M,ts=time.time(),gpus=[])
            with patch.dict(os.environ,OPTICS_HOST_REQUIRED='1',OPTICS_HOST_METRICS=str(f)),patch.object(c,'available_linux',return_value=(5*1024*M,8*1024*M)):
                self.assertTrue(c.metrics(td)['errors'])
                f.write_text(json.dumps(host))
                vals=c.metrics(td)
                self.assertEqual(vals['errors'],[])
                self.assertEqual(vals['ram'],200*M)
                self.assertLessEqual(vals['disk'],50*M)
                for bad in (dict(ts=time.time()-60),dict(ts=time.time()+180),dict(ram_available=None),dict(disk_free=None)):
                    f.write_text(json.dumps({**host,**bad}))
                    self.assertTrue(c.metrics(td)['errors'])
    def test_all_modules_block_before_invoke(self):
        with patch.object(c,'metrics',return_value=room(disk=0)),patch.object(server,'_invoke') as launch,patch.object(server,'run') as solve,patch.object(server,'spec') as prep:
            for k in c.CPU|{'gpu-start','gpu-prepare'}:
                d={**optical(),'rows':[[1,2,3],[2,3,4]]}
                with self.subTest(k=k),self.assertRaises(c.Blocked):
                    server.api(k,d)
            for k in c.LOCAL:
                with self.subTest(local=k),self.assertRaises(c.Blocked):
                    server.api('local-start',{'kind':k,'points':50})
            launch.assert_not_called();solve.assert_not_called();prep.assert_not_called()
    def test_vram_and_uma(self):
        a=c.estimate('gpu',{**optical(),'bytes':128*M})
        g=dict(is_uma=False,available_bytes=50*M)
        self.assertIn('DXGI',' '.join(c.assess(a,room(host=dict(gpus=[g])))['notes']))
        self.assertTrue(c.assess(a,room(host=dict(gpus=[g])))['ok'])
        g['is_uma']=True
        self.assertTrue(c.assess(a,room(host=dict(gpus=[g])))['ok'])
        self.assertFalse(c.assess(a,room(ram=100*M,host=dict(gpus=[g])))['ok'])
        self.assertIn('WebGPU',' '.join(c.assess(a,room())['notes']))
    def test_concurrent_reservations(self):
        q=c.Scheduler('.')
        a=c.estimate('run',optical())
        with patch.object(c,'metrics',return_value=room(ram=a['ram']+300*M)):
            r,t=q.check(a,True)
            self.assertTrue(r['ok'])
            self.assertFalse(q.check(a)['ok'])
            proc=Mock();proc.poll.return_value=None
            q.track(t,proc)
            with self.assertRaises(c.Blocked):q.check(a,True)
            proc.poll.return_value=0
            self.assertTrue(q.check(a)['ok'])
    def test_local_reservations_and_cleanup(self):
        q=c.Scheduler('.')
        with patch.object(c,'metrics',return_value=room()):
            r,t=q.check(c.estimate('ec',{}),True,5)
            q.renew(t)
            q.release(t)
            self.assertFalse(q.active)
            with self.assertRaises(ValueError):q.renew(t)
            r,t=q.check(c.estimate('ec-grid',{}),True,-1)
            q.check(c.estimate('charge',{}))
            self.assertNotIn(t,q.active)
    def test_bad_inputs(self):
        for kind,p in (('bad',{}),('transport',{'particles':-1}),('inverse',{'rows':[]}),('gpu',{**optical(),'bytes':-1})):
            with self.assertRaises(ValueError):c.estimate(kind,p)
    def test_error_releases_lease(self):
        with patch.object(c,'metrics',return_value=room()),patch.object(server,'_invoke',side_effect=ValueError('bad input')):
            with self.assertRaises(ValueError):server.api('pin',{})
            self.assertFalse(server.scheduler.active)

if __name__=='__main__':unittest.main()
