import math,unittest,solver,volume,capacity
def model():
 o=dict(enabled=True,shape='box',op='add',x=0,y=0,z=60,a=120,b=120,h=120,rx=0,ry=0,rz=0,n=1.5,k=0,wall=20)
 return dict(objects=[o],axes=[],px=120,py=120,depth=120,dx=10,theta=30,phi=0,pol='s',kx=0,ky=0,fixed=False,r=200,t=200,pad=200,pml=400,decay=18)
def execute(c):
 return volume.solve({'wavelengths':[600]},c,lambda *a:None)['rows']
class Volume(unittest.TestCase):
 def test_native_geometry_lattice_does_not_allocate_cad_voxels(self):
  for step,shape,cells_z in ((375,[224,224,96],577),(187.5,[448,448,192],1153)):
   with self.subTest(step_nm=step):
    c=dict(model(),px=84000,py=84000,depth=36000,dx=step,r=36000,t=36000,pad=12000,pml=36000)
    self.assertEqual(volume.lattice_shape(c),shape)
    with self.assertRaises(ValueError):
     volume.proxy(c,[72000])
    native=volume.proxy(c,[72000],native_geometry=True)
    self.assertEqual(solver._cells_z(native),cells_z)
 def test_box(self):
  self.assertEqual(volume.preview(model())['blocks'],[[0,0,0,60,120,120,120]])
 def test_boolean(self):
  c=model();o=c['objects'][0];c['objects'].append(dict(o,a=60,op='cut'))
  self.assertEqual(volume.preview(c)['filled'],864)
  c['objects'].append(dict(o,b=60,op='keep'))
  self.assertEqual(volume.preview(c)['filled'],432)
  c['objects'].append(dict(o,a=60))
  self.assertEqual(volume.preview(c)['filled'],1296)
 def test_shapes(self):
  for kind in volume.SHAPES:
   c=model();c['objects'][0].update(shape=kind,a=60,b=80,h=90,rx=31,ry=25,rz=14)
   p=volume.preview(c)
   self.assertGreater(p['filled'],1)
   self.assertEqual(p['filled'],sum(math.prod(v[4:])/1000 for v in p['blocks']))
 def test_many(self):
  c=model();c['objects']*=135
  self.assertEqual(volume.preview(c)['blocks'][0][0],134)
 def test_axes(self):
  c=model();c['axes']=[dict(index=0,key=k,start=1,end=2,count=2) for k in ('x','rx')]
  self.assertEqual([(a['objects'][0]['x'],a['objects'][0]['rx']) for a,b in volume.frames(c)],[(1,1),(1,2),(2,1),(2,2)])
  self.assertEqual(c['objects'][0]['x'],0)
 def test_resources(self):
  c=model();c['axes']=[dict(index=-1,key='dx',start=10,end=20,count=2)]
  e=capacity.estimate('volume',dict(project=dict(wavelengths=[600]),options=c))
  self.assertEqual(e['shape'][:2],[12,12])
 def test_bloch(self):
  c=model();c.update(fixed=True,kx=1)
  self.assertAlmostEqual(volume.direction(c,500)['theta'],30)
  with self.assertRaises(ValueError):volume.direction(c,1000)
 def test_fresnel(self):
  for pol,phi in [('s',0),('p',90)]:
   c=model();c.update(pol=pol,phi=phi,px=40,py=40);c['objects'][0].update(a=40,b=40)
   row=execute(c)[0]
   a=math.cos(math.pi/6);b=math.sqrt(1-(.5/1.5)**2)
   r=(a-1.5*b)/(a+1.5*b) if pol=='s' else (1.5*a-b)/(1.5*a+b)
   z=math.sin(2*math.pi*120*1.5*b/600)**2
   R=4*r*r*z/((1-r*r)**2+4*r*r*z)
   
   self.assertAlmostEqual(row['R'],R,delta=.006)
   self.assertAlmostEqual(row['T'],1-R,delta=.006)
 def test_series(self):
  c=model();c.update(dx=20,theta=0,axes=[dict(index=0,key='n',start=1,end=1.5,count=2)])
  rows=execute(c);self.assertEqual(len(rows),2)
  self.assertLess(abs(rows[0]['R']),.001);self.assertGreater(rows[1]['R'],.1)
