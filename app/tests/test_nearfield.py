"""Numerical tests for complex DFT fields, run with serial PyMeep."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import nearfield as nf

try:
    import meep as mp
    mp.verbosity(0)
except (ImportError, OSError, AttributeError):
    mp = None


def case(shape="film", n=1., k=0., dx=20, pol="Ex"):
    return dict(wavelengths=[600], layers=[dict(shape=shape, name="Test", x=120, y=80,
                nk=[[n,k]], thickness=120)], px=220, py=200, r=200, t=200, pad=180,
                pml=420, pol=pol, dx=dx, decay=16)


def vector(result, key):
    a = result["fields"][key]
    return (np.asarray(a["re"])+1j*np.asarray(a["im"])).reshape(result["nv"],result["nu"])


def fields(s, plane="Z", position=0):
    return nf.solve(s, dict(plane=plane, position=position), lambda *_:None)


def fresnel(z, index):
    """Complex plane waves in air / film / air. Phase origin at z=-200 nm."""
    k0 = 2*np.pi/600
    interface = (1-index)/(1+index)
    phase = np.exp(1j*k0*index*120)
    denom = 1-interface**2*phase**2
    forward = (1+interface)/denom
    reflected = interface*(1-phase**2)/denom
    transmitted = (1-interface**2)*phase/denom
    def wave(magnetic):
        s = -1 if magnetic else 1
        left = np.exp(1j*k0*z)+s*reflected*np.exp(-1j*k0*z)
        right = transmitted*np.exp(1j*k0*(z-120))
        inside = forward*(np.exp(1j*k0*index*z)-
                          s*interface*phase**2*np.exp(-1j*k0*index*z))
        if magnetic:
            inside *= index
        return np.exp(1j*k0*200)*np.where(z<0,left,np.where(z>120,right,inside))
    return wave(False),wave(True)


class NearFieldValidation(unittest.TestCase):
    def test_bad_plane_or_offset(self):
        for plane, offset in [("Z",0),("ZX",0),("XZ",-101),("YZ",111),
                              ("XY",-201),("XY",321),("XY",True),("XY",float("nan"))]:
            with self.assertRaises(ValueError):
                fields(case("circle"),plane,offset)

    def test_limits(self):
        s = case()
        s["wavelengths"] *= 2
        s["layers"][0]["nk"] *= 2
        with self.assertRaisesRegex(ValueError, "одну длину"):
            fields(s)
        s = case()
        s["layers"][0]["incoherent"] = True
        with self.assertRaisesRegex(ValueError, "усреднение"):
            fields(s)
        s = case("circle")
        s.update(px=10000,py=10000)
        with self.assertRaisesRegex(ValueError, "узлов"):
            fields(s,"XY")

    def test_capacity_bound(self):
        s = case("ellipse")
        for plane, estimate in [("XY",13*12), ("XZ",13*29), ("YZ",12*29)]:
            self.assertEqual(nf.pixel_bound(s,{"plane":plane}),estimate)
        self.assertEqual(nf.pixel_bound(case(),{}),29)


@unittest.skipUnless(mp,"PyMeep unavailable")
class NearFieldMeep(unittest.TestCase):
    def test_empty_plane_wave_and_progress(self):
        progress=[]
        result=nf.solve(case(),{},lambda percent,label:progress.append(percent))
        self.assertEqual(progress,sorted(progress))
        self.assertEqual((progress[0],progress[-1]),(0,100))
        self.assertEqual(result["v"],[0])
        self.assertEqual(result["plane"],"Z")
        self.assertEqual(result["reference"]["z"],-200)
        np.testing.assert_allclose(result["intensity"],1,atol=.0002)
        expected = np.exp(2j*np.pi*(np.asarray(result["u"])+200)/600)
        np.testing.assert_allclose(vector(result,"Ex")[0],expected,atol=.01)
        np.testing.assert_allclose(vector(result,"Hy")[0],expected,atol=.012)
        for key in ["Ey","Ez","Hx","Hz"]:
            self.assertTrue(np.all(vector(result,key)==0))
        json.dumps(result,allow_nan=False)

    def test_lossy_film_amplitude_phase_and_convergence(self):
        errors=[]
        for dx in [10,4]:
            result=fields(case(n=1.7,k=.15,dx=dx,pol="Ey"))
            e,h=fresnel(np.array(result["u"]),1.7+.15j)
            diff=max(abs(vector(result,"Ey")[0]-e).max(),abs(-vector(result,"Hx")[0]-h).max())
            errors.append(diff)
            self.assertTrue(np.all(vector(result,"Ex")==0))
        self.assertLess(errors[-1],.0012)
        self.assertLess(errors[-1],errors[0]*.3)

    def test_metal_film(self):
        result=fields(case(n=.4,k=2,dx=4))
        e,h=fresnel(np.asarray(result["u"]),.4+2j)
        np.testing.assert_allclose(vector(result,"Ex")[0],e,atol=.0016)
        np.testing.assert_allclose(vector(result,"Hy")[0],h,atol=.0016)

    def test_3d_air_off_grid(self):
        result=fields(case("circle"),"XY",55)
        self.assertEqual((result["nu"],result["nv"]),(11,10))
        np.testing.assert_allclose(result["intensity"],1,atol=.0003)
        expected=np.exp(2j*np.pi*255/600)
        np.testing.assert_allclose(vector(result,"Ex"),expected,atol=.01)
        np.testing.assert_allclose(vector(result,"Hy"),expected,atol=.012)

    def test_cross_sections(self):
        s=case("ellipse",n=1.5,k=.02,pol="Ey")
        s["layers"][0].update(cx=12,cy=-15,angle=28)
        a,b,c=fields(s,"XY",60),fields(s,"XZ",-10),fields(s,"YZ",30)
        self.assertEqual(a["u"],b["u"])
        self.assertEqual(a["v"],c["u"])
        self.assertEqual(b["v"],c["v"])
        for r in (a,b,c):
            energy=sum(abs(vector(r,name))**2 for name in ("Ex","Ey","Ez"))
            np.testing.assert_allclose(energy.ravel(),r["intensity"],atol=1e-10)
            peak=r["maximum"]
            self.assertAlmostEqual(energy.max(),peak["value"])
            self.assertEqual(peak["value"],r["intensity"][r["v"].index(peak["v"])*r["nu"]+r["u"].index(peak["u"])])
            self.assertTrue(np.any(abs(vector(r,"Ez"))>1e-4))
        for name in nf._COMPONENTS:
            xy,xz,yz = [vector(r,name) for r in (a,b,c)]
            np.testing.assert_allclose(xy[a["v"].index(-10)],xz[b["v"].index(60)],atol=3e-4)
            np.testing.assert_allclose(xy[:,a["u"].index(30)],yz[c["v"].index(60)],atol=3e-4)
            np.testing.assert_allclose(xz[:,b["u"].index(30)],yz[:,c["u"].index(-10)],atol=3e-4)

    def test_cancel_during_sample(self):
        def stop(percent, message):
            if percent>50:
                raise InterruptedError("cancelled")
        with self.assertRaises(InterruptedError):
            nf.solve(case(),{},stop)
        self.assertEqual(fields(case())["plane"],"Z")


if __name__=="__main__":
    unittest.main()
