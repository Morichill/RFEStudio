"""Offline material references, conversion and thermo-optical regression tests."""
import math
from pathlib import Path
import sys
import unittest
from urllib.parse import urlsplit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import physics_data as data
from catalog_src import ri


class PhysicalProperties(unittest.TestCase):
    def test_inventory_and_traceability(self):
        items = data.load()
        self.assertEqual(len(items), 47)
        self.assertEqual(len({m["id"] for m in items}), len(items))
        for m in items:
            with self.subTest(material=m["id"]):
                keys = set()
                for s in m["sources"]:
                    loc = urlsplit(s["url"])
                    self.assertTrue(loc.netloc and loc.scheme == "https")
                    self.assertTrue(s["title"] and s["note"] and s["fields"])
                    keys.update(s["fields"])
                for key,v in m.items():
                    if type(v) in (float,int):
                        self.assertTrue(math.isfinite(v))
                        self.assertIn(key, keys, key)
                for key in ["rho","kappa","cp","Tref"]:
                    self.assertGreater(m[key],0)
                if "Tmin" in m:
                    self.assertLess(m["Tmin"],m["Tmax"])

    def test_semiconductor_units(self):
        si = data.get("si")
        self.assertAlmostEqual(si["mu_n"], 1400e-4)
        self.assertAlmostEqual(si["sigma"], 1/(3.2e5*0.01))
        self.assertEqual(si["ni"], 1e16)
        self.assertTrue(si["intrinsic"])
        sic = data.get("sic-4h")
        ni = (1.7e25*2.5e25)**.5*math.exp(-3.23/(2*8.617333262145e-5*300))
        self.assertAlmostEqual(sic["ni"]/ni,1,places=5)
        self.assertNotIn("sigma",sic)
        self.assertNotIn("tau_n",si)

    def test_films(self):
        ito = data.get("ito")
        self.assertAlmostEqual(ito["sigma"],1/(6.054e-4*0.01),places=2)
        self.assertAlmostEqual(ito["cp"]*ito["rho"],2.58e6,delta=10)
        wo = data.get("wo3")
        self.assertAlmostEqual(wo["sigma"]*1.65e6,1,places=6)
        self.assertAlmostEqual(wo["cp"]*wo["rho"],2.28e6,delta=10)
        self.assertGreater(wo["Eg"],wo["Ea"])
        self.assertIn("плоскости",data.get("pedot-pss")["notes"])

    def test_thermal_optics(self):
        for m in data.load():
            t = m.get("thermo_pair")
            if not t: continue
            with self.subTest(material=m["id"]):
                x,y = ri.details(t["cold"]),ri.details(t["hot"])
                w = max(x["lo"],y["lo"])*1.01
                base,hot = ri.nk(x["id"],w), ri.nk(y["id"],w)
                dn,dk = data.optical_slopes(m,1000*w)
                d = t["T2"] - t["T1"]
                self.assertAlmostEqual(dn*d,hot[0]-base[0],places=9)
                if x["has_k"] and y["has_k"]:
                    self.assertAlmostEqual(dk*d,hot[1]-base[1],places=9)
                else:
                    self.assertIsNone(dk)
                self.assertEqual(data.optical_slopes(m,1),(None,None))
        self.assertEqual(data.optical_slopes(data.get("bk7"),1060),(1.1e-6,None))
        self.assertEqual(data.optical_slopes(dict(data.get("si"),dk_dT=0),1064)[1],0)
        self.assertAlmostEqual(data.optical_slopes(data.get('si'),1064)[0],2.10357524e-4,places=11)
        self.assertEqual(data.optical_slopes({},532),(None,None))


if __name__ == "__main__":
    unittest.main()
