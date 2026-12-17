"""Admission, provenance of examples, and project migration for 3.2."""
from pathlib import Path
import copy
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import capacity
import server
import studies


def film():
    return dict(name='Тест',mode='meep',lo=600,hi=600,count=1,wavelengths=[600],dx=10,
                pad=200,r=200,t=200,pml=400,px=240,py=240,pol='Ex',decay=18,
                layers=[dict(shape='film',name='Плёнка',x=120,y=140,thickness=120,
                             mat=dict(id='constant',n=1.5,k=0))])


def cases():
    return dict(nearfield=dict(plane='Z'),adaptive=dict(levels=6,tol=.001),
                design=dict(metric='R',goal='min',budget=2,
                            variables=[dict(layer=0,field='thickness',lo=80,hi=480)]),
                refine=dict(start=10,levels=3,factor=2,stable=1,tol=.002))


class StudyAdmission(unittest.TestCase):
    def test_read_during_replace(self):
        path = Path('output.json')
        with patch.object(server.time, 'sleep') as wait, patch.object(Path, 'read_text') as read:
            read.side_effect = [PermissionError(), '{"done": true}']
            self.assertTrue(server.read_result(path)['done'])
            wait.assert_called_once_with(.04)
            read.reset_mock()
            read.side_effect = PermissionError()
            with self.assertRaises(PermissionError):
                server.read_result(path)
            self.assertEqual(read.call_count, 10)
            read.side_effect = FileNotFoundError()
            self.assertFalse(server.read_result(path)['done'])

    def test_denial_precedes_lookup_and_start(self):
        for kind,options in cases().items():
            for resource in ('ram','disk'):
                with self.subTest(kind=kind,resource=resource):
                    m=dict(ram=2**34,disk=2**36,errors=[],notes=[],host=None)
                    m[resource]=0
                    with patch.object(capacity,'metrics',return_value=m),patch.object(server,'spec') as prep,patch.object(server,'launch_study') as start:
                        with self.assertRaises(capacity.Blocked):
                            server.api(kind,dict(project=film(),options=options))
                        prep.assert_not_called()
                        start.assert_not_called()

    def test_largest_grid(self):
        for kind,options in cases().items():
            with self.subTest(kind=kind):
                p=film()
                before=copy.deepcopy(p)
                required=capacity.estimate(kind,dict(project=p,options=options))
                self.assertEqual(p,before)
                if kind in ('design','refine'):
                    bigger=copy.deepcopy(p)
                    if kind=='design':bigger['layers'][0]['thickness']=480
                    else:bigger['dx']=2.5
                    self.assertGreaterEqual(required['shape'][2],capacity.grid(bigger)[2])
                self.assertEqual(required['device'],'CPU')

    def test_worker_failure_releases(self):
        m=dict(ram=2**34,disk=2**36,errors=[],notes=[],host=None)
        with patch.object(capacity,'metrics',return_value=m),patch.object(server,'launch_study',side_effect=ValueError('bad input')):
            old=set(server.scheduler.active)
            with self.assertRaisesRegex(ValueError,'bad input'):
                server.api('nearfield',dict(project=film(),options={'plane':'Z'}))
            self.assertEqual(old,set(server.scheduler.active))

    def test_stale_token(self):
        with patch.object(server,'job',{'token':'next'}):
            for op in ('study-stop','study-poll'):
                with self.assertRaises(ValueError):
                    server.api(op,{'token':'old'})

    def test_previous_session_untouched(self):
        with tempfile.TemporaryDirectory() as d:
            a,b,c=[Path(d)/name for name in ('v1','v2','v3')]
            with patch.multiple(server,legacy=a,previous=b,current=c):
                self.assertIsNone(server.restore())
                for i,f in enumerate((a,b,c),1):
                    server.atomic(f,dict(version=i))
                    self.assertEqual(i,server.restore()['version'])
                self.assertEqual(json.loads(b.read_text())['version'],2)
                self.assertEqual(json.loads(a.read_text())['version'],1)

    def test_example_matches_geometry_and_vector_norm(self):
        file=ROOT/'ui/ellipse.json'
        obj=json.loads(file.read_text('utf8'))
        case=json.loads((ROOT.parent/'examples/Rotated_ellipse.optics.json').read_text('utf8'))
        self.assertEqual(obj['source'],case['project'])
        m=obj['value']
        self.assertAlmostEqual(m['wavelength'],case['project']['lo'])
        self.assertAlmostEqual(m['position'],case['settings']['nearfield']['position'])
        self.assertEqual(len(m['intensity']),m['nu']*m['nv'])
        self.assertEqual(len(m['fields']),6)
        for i,E2 in enumerate(m['intensity']):
            self.assertAlmostEqual(E2,sum(m['fields'][c][k][i]**2 for c in ('Ex','Ey','Ez') for k in ('re','im')),10)
        self.assertAlmostEqual(max(m['intensity']),m['maximum']['value'])


if __name__=='__main__':
    unittest.main()

