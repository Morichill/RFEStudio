import math,unittest,solver,volume,capacity
def model():
 o=dict(enabled=True,shape='box',op='add',x=0,y=0,z=60,a=120,b=120,h=120,rx=0,ry=0,rz=0,n=1.5,k=0,wall=20)
 return dict(objects=[o],axes=[],px=120,py=120,depth=120,dx=10,theta=30,phi=0,pol='s',kx=0,ky=0,fixed=False,r=200,t=200,pad=200,pml=400,decay=18)
import numpy as np,lab
def scene(kind='field'):
 c=model();c.update(dx=20,theta=0,lab=dict(kind=kind,I=1000,K=1,T0=300,factor=1,index=0,ni=1.e10,eps=11.7,mn=1350,mp=450,tau=1000,NA=1e16,ND=1e16,**{'yield':1}))
 return c
def run(c):
 return volume.solve({'wavelengths':[600]},c,lambda *a:None)
class Lab(unittest.TestCase):
 def test_volume_components_are_interpolated_to_cad_centres(self):
  raw=(np.array([0.,1.,2.]),np.array([0.,2.,4.]),np.array([1.,2.,3.]))
  probe=object.__new__(lab.Probes)
  probe.components=(1,2,3)
  probe.xyz=[np.array([.25,1.75]),np.array([1.,3.]),np.array([1.25,2.25])]
  def field(axes):
   x,y,z=np.ix_(*axes)
   return x+2*y+3j*z
  class Monitor:
   def get_dft_array(self,_,component,index):
    return component*field(raw)
  result=probe.volume_field(Monitor(),None,raw)
  np.testing.assert_allclose(result,np.stack([k*field(probe.xyz) for k in probe.components]))

 def test_air(self):
  c=scene();c['objects']=[]
  a=run(c)['analysis']
  self.assertLess(max(abs(np.array(a['maps']['F'])-1)),.03)
  self.assertAlmostEqual(a['orders'][0][-1],1,places=2)
 def test_charge(self):
  c=scene('charge');c['objects'][0]['k']=.04
  r=run(c);a=r['analysis']
  self.assertGreater(a['jgen'],0)
  self.assertGreater(a['mean'],300)
  self.assertAlmostEqual(a['volumeA'],r['rows'][0]['A'],delta=.025)
 def test_heat(self):
  c=scene('heat');c['objects'][0]['a']=40;c['lab']['factor']=2
  p,t,avg,sink=lab.thermal(c,np.full((6,6,6),1.e14))
  self.assertEqual(t.shape,(8,12,12))
  self.assertAlmostEqual(sink/120e-9**3/1e14,1,places=6)
  self.assertAlmostEqual(t.max()-300,.72,places=5)
 def test_gpu(self):
  c=scene();s,_=volume.gpu(c,[600])
  self.assertEqual(s['media'][0][0][0],1.5)
  self.assertEqual(s['pol'],'Ey')
  c['theta']=10
  self.assertRaises(ValueError,volume.gpu,c,[600])
 def test_polygon(self):
  c=scene();c['objects'][0].update(shape='polygon',paths=[[[-1,-1],[0,-1],[0,1],[-1,1]]])
  self.assertEqual(volume.preview(c)['filled'],108)
 def test_mesh(self):
  c=scene();tri=[]
  for x in (-1,1):
   for j in range(3):
    a,b,d,e=[np.roll([x,y,z],j).tolist() for y,z in [(-1,-1),(-1,1),(1,1),(1,-1)]]
    tri.extend([a,b,d,d,e,a])
  c['objects'][0].update(shape='mesh',tri=tri)
  self.assertEqual(volume.preview(c)['filled'],216)
 def test_search(self):
  c=scene('inverse');c['lab'].update(metric='T',key='a',budget=3,lo=30,hi=120,target=1)
  a=run(c)['analysis'];self.assertEqual(a['best'],min(a['history'],key=lambda r:r[2])[0])
 def test_limits(self):
  c=scene();c['dx']=1
  self.assertRaises(ValueError,volume.estimate,{'wavelengths':[600]},c)

