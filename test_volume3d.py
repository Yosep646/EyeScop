import unittest
import numpy as np
from volume3d import from_detection, surface, output
class TestVolume(unittest.TestCase):
 def test_geometry(self):
  a=np.zeros((20,20),int);a[2:8,2:8]=1;a[12:18,12:18]=2
  r={'labels':a,'report':{'cells':[{'id':1},{'id':2}]}}
  meshes,desc=from_detection(r,0,10)
  self.assertEqual(len(meshes),2)
  for _,v,f in meshes:
   self.assertTrue(np.isfinite(v).all());self.assertTrue((f>=0).all());self.assertLess(f.max(),len(v))
  self.assertEqual(len(from_detection(r,2,10)[0]),1)
  fig,_,obj,ply=output(meshes,desc)
  self.assertEqual(len(fig.data),2)
  with open(obj) as f:self.assertIn('o cell_2',f.read())
  with open(ply) as f:self.assertTrue(f.read().startswith('ply'))
 def test_empty(self):
  with self.assertRaises(ValueError):surface(np.zeros((3,3,3)))
  with self.assertRaises(ValueError):from_detection(None)
if __name__=='__main__':unittest.main()
