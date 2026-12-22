"""Step doubling, drift exchange and anisotropic electron scattering."""
import unittest
import numpy as np
from scipy.constants import m_e
from electron_cr import double_step,advance
from electron_spectra import sample
from kinetic_pic import angular
from tests.test_anisotropy import ensemble,settings,validate


def mixed_mesh():
    # A coarse parent at x=4 borders four fine faces at x=8.
    old = np.array([[0,0,0,4],[4,0,0,4]]+[[8+2*x,2*y,2*z,2] for x,y,z in np.ndindex(2,2,2)])
    ids = np.empty((4,4,12),int)
    new = []
    for i,(x,y,z,w) in enumerate(old):
        ids[z:z+w,y:y+w,x:x+w] = i
        if i not in (1,2):
            new.append([x,y,z,w])
        else:
            d = w//2
            new.extend([[x+d*a,y+d*b,z+d*c,d] for a,b,c in np.ndindex(2,2,2)])
    return old,np.array(new),ids


def split_sibling():
    box,new,ids = mixed_mesh()
    # Split the y sibling of the x=8 parent, keeping its full volume.
    parts = [[8+x,2+y,z,1] for x,y,z in np.ndindex(2,2,2)]
    old = np.vstack((np.delete(box,4,0),parts))
    current = np.vstack((new[~np.all(new==box[4],axis=1)],parts))
    for j,(x,y,z,w) in enumerate(old):
        ids[z:z+w,y:y+w,x:x+w] = j
    return old,current,ids


class Control(unittest.TestCase):
    def test_weighted_affine(self):
        from multifluid import weighted_slopes
        box,_,ids = split_sibling()
        slope = np.array([.02,.04,.05])
        value = .1+(box[:,:3]+.5*box[:,3:])@slope
        src = np.column_stack((1-value,value))
        np.testing.assert_allclose(weighted_slopes(box,ids,src,2),[box[2,3]*slope])

    def test_partial_and_covariance(self):
        from dcs import partial_measurements
        from multifluid import transition_intervals
        row, = partial_measurements([[10,60,1e-20],[10,120,1e-20]])
        np.testing.assert_allclose(row[4:],2*np.pi*1e-20,atol=0.)
        lines = transition_intervals(settings(gas_line_cov=[[1,.1,.1,.01]]))
        self.assertAlmostEqual(lines[0]['sigma_eV'],0.,places=11)

    def test_covariance_matrix(self):
        from scipy.constants import h,c,e
        from multifluid import propagated_covariance,transition_intervals
        s = settings(gas_lines=[[1,0,8000],[1,8000,12000],[1,0,12000]])
        matrix = np.ones((3,3))*.75+np.diag([1.,4.,9.])
        s['gas_cov_matrix'] = dict(levels=[[1,0],[1,8000],[1,12000]],matrix=matrix.tolist())
        result = propagated_covariance(s)
        unit = 100*h*c/e
        np.testing.assert_allclose(np.asarray(result['matrix_eV2'])/unit**2,
                                   [[5,-4,1],[-4,13,9],[1,9,10]])
        self.assertAlmostEqual(transition_intervals(s,result)[1]['sigma_eV']/unit,np.sqrt(13))
        s['gas_cov_matrix']['matrix'] = [[1,2,0],[2,1,0],[0,0,1]]
        with self.assertRaises(ValueError):
            propagated_covariance(s)

    def test_correlation_table(self):
        from neutral_gas import correlation_table
        table = [[5,-.8],[20,-.3],[50,.25]]
        s = dict(gas_ion_recoil=True,gas_corr_table=table)
        x,y = correlation_table(s).T
        np.testing.assert_allclose(np.interp([0,5,12.5,35,60],x,y),[-.8,-.8,-.55,-.025,.25])
        np.testing.assert_array_equal(correlation_table(dict(gas_ion_recoil=True,gas_corr_curve=[5,-.8,50,.25])),
                                      [table[0],table[-1]])
        with self.assertRaises(ValueError):
            correlation_table(dict(gas_ion_recoil=True,gas_corr_table=table[::-1]))

    def test_correlation_by_gas(self):
        from neutral_gas import correlation_tables,pack_correlations,ion_correlation
        s = dict(neutral_gases=[[],[],[]],gas_ion_recoil=True,
                 gas_corr_table=[[5,-.4],[15,.4]],
                 gas_corr_gases=[[1,5,0],[2,5,-.9],[1,15,.8],[2,15,-.5]])
        tables = correlation_tables(s)
        np.testing.assert_allclose(ion_correlation(tables,np.array([0,2,1,1]),np.array([10,10,10,20]),-1),
                                   [.4,0.,-.7,-.5])
        np.testing.assert_array_equal(pack_correlations(tables)[:4],[0,2,4,6])
        with self.assertRaises(ValueError):
            correlation_tables(dict(s,gas_corr_gases=[[4,5,0],[4,15,.8]]))

    def test_spectral_covariance(self):
        from multifluid import propagated_covariance
        from line_transfer import UNIT
        from redistribution import Spectrum
        s = dict(gas_lines=[[1,0,8000]],gas_widths=[3.],gas_gamma=[.1],gas_cov_spectrum=True)
        s['gas_cov_matrix'] = dict(levels=[[1,0],[1,8000]],matrix=[[9,3],[3,4]])
        spec = Spectrum(s,[(0,0,1,8000*UNIT)],covariance=propagated_covariance(s))
        np.testing.assert_allclose(spec.centroid_sigma,[np.sqrt(7.)])
        np.testing.assert_allclose(spec.widths,[[4.,.1]])
        np.testing.assert_allclose(spec.bands[:,1].sum(),1.)
        from scipy.special import voigt_profile
        np.testing.assert_allclose(spec.opacity_scale(None)/voigt_profile(0.,4.,.1),
                                   1./voigt_profile(0.,3.,.1))
        s['gas_cov_matrix']['matrix'] = [[9,9],[9,9]]
        spec = Spectrum(s,[(0,0,1,8000*UNIT)],covariance=propagated_covariance(s))
        np.testing.assert_allclose(spec.widths,[[3.,.1]])

    def test_energy_dependent_angles(self):
        rng = np.random.default_rng(42)
        g = np.repeat([-.8,0.,.6],20000)
        axis = np.tile([0.,0.,1.],(len(g),1))
        v = angular(axis,rng.uniform(-1,1,len(g)),rng.uniform(0,2*np.pi,len(g)),g)
        np.testing.assert_allclose(v[:,2].reshape(3,-1).mean(1),[-.8,0.,.6],atol=.015)

    def test_virtual_sibling(self):
        from multifluid import prolong
        box,new,ids = split_sibling()
        xyz = box[:,:3]+.5*box[:,3:]
        f = .1+xyz@np.array([.02,.04,.05])+.04*np.maximum(xyz[:,0]-10,0.)
        src = np.column_stack((1-f,f))
        src[-8:] *= np.arange(1,9)[:,None]
        dst = src[ids[tuple(new[:,2::-1].T)]].copy()
        prolong(box,ids,new,src,dst)
        fine = (new[:,3]==1)&(new[:,1]<2)
        np.testing.assert_allclose(dst[fine,1],f[2]+.02*(new[fine,0]-8.5))
        np.testing.assert_allclose((new[:,3]**3)@dst,(box[:,3]**3)@src)

    def test_transition_intervals(self):
        from multifluid import transition_intervals
        from scipy.constants import h,c,e
        s = settings(gas_level_errors=[[1,0,.01],[1,8000,.03]],gas_level_uncertainty=.02)
        a,b,d,_ = transition_intervals(s)
        self.assertAlmostEqual(a['error_bound_eV']/(100*h*c/e),.04)
        self.assertAlmostEqual(b['error_bound_eV']/(100*h*c/e),.03)
        self.assertAlmostEqual(d['error_bound_eV']/(100*h*c/e),.04)
        self.assertTrue(transition_intervals(settings(gas_level_uncertainty=4000))[0]['unresolved'])

    def test_retry_map(self):
        p,_ = ensemble([[2.e6,0,0],[-1.e6,0,0]],[1.,1.])
        p.s.update(gas_cr_energy_tol=1.e-15,gas_eedf_cr=True,gas_cr_components=True,gas_cr_map=True,gas_leaf_rates=True)
        f = p.fluids
        f.restart()
        f.progress = None
        extra = {}
        mom,_ = sample(p,(),extra)
        advance(f,mom,extra,1.e-12)
        counts = np.asarray(f.retry_map()['counts'])
        self.assertEqual(f.leaf_trials[:,0].sum(),f.cr_retries)
        self.assertTrue(np.all(f.leaf_trials[:,1]>=f.leaf_trials[:,0]))
        self.assertEqual(counts[:,0].sum(),f.cr_retries)
        self.assertEqual((counts[:,0]>0).sum(),1)
        np.testing.assert_array_equal(counts[:,1:].sum(0),f.cr_causes[:counts.shape[1]-1])
        f.restart()
        self.assertFalse(f.cr_map.any())

    def test_correlated_electrons(self):
        from kinetic_pic import ion_products
        from scipy.constants import atomic_mass,e
        n = 4096
        primary = np.tile([0.,0.,1.],(n,1))
        z = 2*(np.arange(n)+.5)/n-1
        direction = angular(primary,z,np.arange(n)*2.399963,-.6)
        np.testing.assert_allclose(np.linalg.norm(direction,axis=1),1.)
        self.assertAlmostEqual(direction[:,2].mean(),-.6,places=6)
        incoming,target = 4.e6*primary,np.tile([200.,-50.,300.],(n,1))
        M = np.full(n,4*atomic_mass)
        a,b,v,_ = ion_products(incoming,target,M,12*e,primary,2*e,(z+1)/2,direction)
        K = lambda x,m:.5*m*np.sum(x*x,axis=1)
        np.testing.assert_allclose(K(a,m_e)+K(b,m_e)+K(v,M)+12*e,K(incoming,m_e)+K(target,M),rtol=2.e-14,atol=0.)
        np.testing.assert_allclose(m_e*(a+b)+M[:,None]*v,m_e*incoming+M[:,None]*target,rtol=1.e-13,atol=1.e-38)

    def test_nf3_measured_range(self):
        from dcs import experimental_convergence
        table = experimental_convergence()
        self.assertEqual(table['held_out_deg'],[30,50,70,90,110])
        for row in table['rows']:
            self.assertLess(row['held_out_rms'][1],row['held_out_rms'][0])
            self.assertTrue(np.all(np.array(row['partial_m2'])>0))

    def test_transverse_projection(self):
        from multifluid import prolong
        box,new,ids = mixed_mesh()
        # At x=9 the coarse neighbour is offset by (+1,+1) in y,z.
        # The right derivative is steeper. Only the projected left slope is .02.
        xyz = box[:,:3]+.5*box[:,3:]
        f = .1+xyz@np.array([.02,.04,.05])+.04*np.maximum(xyz[:,0]-9,0.)
        src = np.column_stack((1-f,f))
        dst = src[ids[tuple(new[:,2::-1].T)]].copy()
        prolong(box,ids,new,src,dst)
        fine = new[:,3]==1
        np.testing.assert_allclose(dst[fine,1],f[2]+.02*(new[fine,0]-8.5))
        np.testing.assert_allclose((new[:,3]**3)@dst,(box[:,3]**3)@src)

    def test_linear_inverse(self):
        import dcs
        s = dict(mcc=True,elastic_m2=4*np.pi*1.e-21,gas_dcs_exact=True,gas_dcs_refine=True,
                 gas_dcs=[[1,4,E,a,y*1.e-21] for E in (2.,4.) for a,y in
                          ((0,2 if E==2 else 0),(180,0 if E==2 else 6))])
        data = dcs.pack(s)
        for u in (0.,1.e-8,.1,.25,.5,.75,.99):
            self.assertAlmostEqual(dcs.cosine(data,3,2.,u),2*np.sqrt(u)-1)
            self.assertAlmostEqual(dcs.cosine(data,3,4.,u),1-2*np.sqrt(1-u))
            self.assertAlmostEqual(dcs.cosine(data,3,3.,u),2*u-1)
        report = dcs.audit(s)[0]
        self.assertEqual(report['angular_nodes'],2)
        self.assertEqual(report['cdf_error'],0.)
        self.assertAlmostEqual(report['transport'][0][1]/(4*np.pi*1.e-21),2/3)

    def test_individual_windows(self):
        import dcs
        s = settings(gas_level_uncertainty=.1,gas_level_errors=[[1,8000,.02],[1,0,0.]])
        self.assertEqual(dcs.resolve(s,1,2,0.,8000.01),1)
        self.assertEqual(dcs.resolve(s,2,2,0.,8000.07),3)
        for low,high in ((.01,8000.),(0.,8000.03)):
            with self.assertRaises(ValueError):
                dcs.resolve(s,1,2,low,high)
        with self.assertRaises(ValueError):
            dcs.pack(dict(s,gas_level_errors=[[1,8000,.01]]*2))

    def test_ion_products(self):
        from kinetic_pic import ion_products
        from scipy.constants import e,atomic_mass
        incoming = np.array([[4.e6,1.e6,0.],[3.e6,0.,0.]])
        target = np.array([[200.,-300.,50.],[0.,0.,0.]])
        mass = np.array([4.,40.])*atomic_mass
        loss = np.array([10.,14.])*e
        direction = np.array([[0.,0.,1.],[0.,1.,0.]])
        for opal in (0.,2*e):
            u,v,w,sec = ion_products(incoming,target,mass,loss,direction,opal,np.array([.32,.66]))
            np.testing.assert_allclose(m_e*(u+v)+mass[:,None]*w,m_e*incoming+mass[:,None]*target,atol=1.e-38,rtol=1.e-13)
            norm = lambda x:(x*x).sum(1)
            np.testing.assert_allclose(.5*m_e*(norm(u)+norm(v))+.5*mass*norm(w)+loss,
                                       .5*m_e*norm(incoming)+.5*mass*norm(target),rtol=1.e-13,atol=0.)
            self.assertTrue(np.all(sec>0.))
        with self.assertRaises(ArithmeticError):
            ion_products(incoming,target,mass,loss*100,direction,0.,None)

    def test_ion_feedback(self):
        from tests.test_feedback import collide,case
        for moving in (False,True):
            s = dict(case(),ions=True,gas_feedback=True,gas_finite_mass=True,gas_ion_recoil=True,gas_motion=moving)
            for row in s['neutral_gases']:
                row[2]=1.e-16
            p,f = collide(s)
            self.assertGreater(p.events[2],0)

    def test_retry_causes(self):
        p,_ = ensemble([[2.e6,0,0],[-1.e6,0,0]],[1.,1.])
        p.s.update(gas_cr_energy_tol=.5,gas_eedf_cr=True,gas_cr_components=True,gas_energy_tols=[1.e-15,.5])
        extra = {}
        mom,_ = sample(p,(),extra)
        p.fluids.progress = None
        advance(p.fluids,mom,extra,1.e-12)
        self.assertGreater(p.fluids.cr_retries,0)
        self.assertEqual(p.fluids.cr_causes[3],p.fluids.cr_retries)
        self.assertEqual(p.fluids.cr_causes[4],0)

    def test_mixed_amr(self):
        from multifluid import prolong
        old,new,ids = mixed_mesh()
        f = .1+.04*(old[:,0]+.5*old[:,3])
        src = np.column_stack((1-f,f))
        dst = src[ids[tuple(new[:,2::-1].T)]].copy()
        prolong(old,ids,new,src,dst)
        np.testing.assert_allclose(dst[:,1],.1+.04*(new[:,0]+.5*new[:,3]))
        np.testing.assert_allclose((new[:,3]**3)@dst,(old[:,3]**3)@src)
        # Tangential variation cancels when all fine contacts are included.
        src[2:6,1] += [-.1,.1,-.1,.1]
        src[:,0] = 1.-src[:,1]
        prolong(old,ids,new,src,dst)
        np.testing.assert_allclose(dst[1:9,1],.1+.04*(new[1:9,0]+1))

    def test_individual_energy(self):
        pop = np.array([[1.,0.,0.,1.]])
        rates = np.array([[[1.,0.],[0.,1.]]])
        spec = (np.ones(2),np.ones(1),np.array([0,1]),.1,[.02,.08])
        result = double_step(pop,[(0,1),(2,3)],rates,budget=spec)
        self.assertAlmostEqual(result[4][0],1/18)
        self.assertAlmostEqual(result[5][0],1/(18*.02))
        from electron_spectra import validate
        for bad in ([.3],[0.,.1],[True,.1],[.1,float('nan')]):
            with self.assertRaises(ValueError):
                validate(settings(gas_energy_tols=bad,gas_cr_components=True,gas_cr_energy_tol=.1,gas_eedf_cr=True))

    def test_level_uncertainty(self):
        import dcs
        s = settings(gas_level_uncertainty=.05)
        self.assertEqual(dcs.resolve(s,1,2,.02,8000.04),1)
        with self.assertRaises(ValueError):
            dcs.resolve(s,1,2,0.,8000.1)
        with self.assertRaises(ValueError):
            dcs.resolve(dict(s,gas_level_uncertainty=2000.),1,2,0.,10000.)

    def test_cdf_residual(self):
        import dcs
        # y = 1 + mu, exact CDF (1+mu)^2 / 4.
        s = dict(mcc=True,elastic_m2=4*np.pi*1.e-21,gas_dcs=[
            [1,4,E,a,y] for E in (2.,3.) for a,y in ((0,2.e-21),(180,0.))])
        self.assertAlmostEqual(dcs.audit(s)[0]['cdf_error'],.25)
        s['gas_dcs_refine'] = True
        report = dcs.audit(s)[0]
        self.assertAlmostEqual(report['cdf_error'],.25/64)
        self.assertEqual(report['cdf_above'],2)
        x = dcs.cosine(dcs.pack(s),3,2.,.5/64)
        self.assertAlmostEqual(abs((1+x)**2/4-.5/64),report['cdf_error'])

    def test_two_body_energy(self):
        from kinetic_pic import recoil_velocity
        mass = np.full(3,10*m_e)
        incoming = np.tile([1.e6,0.,0.],(3,1))
        E = .5*m_e*(incoming**2).sum(1)
        loss = E*np.array([0.,.33,-.33])
        rotated = np.array([[-1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])*np.sqrt(2*(E-loss)/m_e)[:,None]
        v = recoil_velocity(incoming,rotated,E,loss,mass)
        kick = m_e*(incoming-v)
        self.assertAlmostEqual(v[0,0]/1.e6,-9/11)
        np.testing.assert_allclose(.5*m_e*(v*v).sum(1)+(kick*kick).sum(1)/(2*mass)+loss,E,rtol=1.e-14,atol=0.)

    def test_recoil_bath(self):
        from tests.test_feedback import collide,case
        s = dict(case(),ions=True,gas_feedback=True,gas_finite_mass=True)
        for row in s['neutral_gases']:
            row[1:3] = [1.e-15,0.]
        p,f = collide(s)
        self.assertGreater(p.events[0],0)
        self.assertGreater(f.exchange_J,0.)

    def test_error_order(self):
        def error(h):
            after,avg,events,err = double_step(np.array([[1.,0.]]),[(0,1)],np.array([[[h,0.]]]))
            self.assertAlmostEqual(after[0,0],(1+h/2)**-2)
            self.assertAlmostEqual(events[0,0,0],after[0,1])
            self.assertAlmostEqual(avg[0,0]*h,after[0,1])
            return err[0]
        self.assertAlmostEqual(error(.001)/error(.0005),4.,delta=.01)

    def test_angles(self):
        z = (np.arange(10000)+.5)/5000-1
        for g in [-.7,0.,.35]:
            d = angular(np.tile([0.,0.,1.],(len(z),1)),z,3*z,g)
            np.testing.assert_allclose(np.linalg.norm(d,axis=1),1.)
            self.assertAlmostEqual(d[:,2].mean(),g,places=6)
            self.assertAlmostEqual((d[:,2]**2).mean(),(1+2*g*g)/3,places=6)

    def test_drift(self):
        p,_ = ensemble([[2.e6,0,0],[-1.e6,0,0]],[1.,1.])
        p.s.update(gas_cr_drift=True,gas_cr_tol=1.e-14,gas_cr_selective=True)
        f = p.fluids
        f.progress = None
        a = {}
        mom,_ = sample(p,(),a)
        before = p.data[:2,3:6].copy()
        initial = [q[0,1:4].copy() for q in f.q]
        advance(f,mom,a,1.e-12)
        after = p.data[:2,3:6]
        self.assertGreater(f.cr_retries,0)
        self.assertLess(f.cr_min,1.)
        impulse = sum(q[0,1:4]-u for q,u in zip(f.q,initial))*p.grid.volume[0]
        np.testing.assert_allclose(impulse,m_e*(before-after).sum(0),rtol=1.e-8,atol=1.e-34)
        delta = (f.eedf_counts[:,0]-f.eedf_counts[:,1])@np.array([edge[3] for edge in f.edges])
        self.assertGreater(abs(f.cr_work),0)
        self.assertAlmostEqual(.5*m_e*np.sum(before**2-after**2)/(delta+f.cr_work),1.,places=7)

    def test_bias(self):
        p,_ = ensemble([[0.,0.,0.]],[1.])
        p.magnetic_T = np.tile([0.,0.,1.],(p.grid.n,1))
        rng = np.random.default_rng(42)
        values = []
        p.data = np.zeros((128,16))
        p.data[:,6] = p.data[:,15] = 1.
        for _ in range(256):
            p.data[:,3:6] = rng.normal(size=(128,3))*1.e6
            out = {}
            sample(p,(),out)
            values.append(out['agyrotropy_Q'][0])
        self.assertAlmostEqual(np.mean(values)/out['Q_bias'][0],1.,delta=.15)

    def test_options(self):
        for opts in [dict(gas_cr_tol=-1),dict(gas_cr_drift=True),dict(gas_scatter_g=1.)]:
            with self.assertRaises(ValueError):
                validate(settings(**opts),{})


    def test_rare_level(self):
        pop = np.array([[1.,0.,1.e8]])
        r = np.array([[[1.,0.]]])
        base = double_step(pop,[(0,1)],r)[-1]
        local = double_step(pop,[(0,1)],r,levels=True)[-1]
        self.assertLess(base[0],1.e-8)
        self.assertAlmostEqual(local[0],1/9)

    def test_midpoint_threshold(self):
        from electron_cr import midpoint_cpu
        from types import SimpleNamespace
        p,_ = ensemble([[1.e6,0,0],[-1.e6,0,0]],[1.,1.])
        gap = .4*m_e*1.e12
        model = SimpleNamespace(data=p.data,grid=p.grid,edges=[(0,0,1,gap,1.,1.,0.)])
        def rates(loss):
            return midpoint_cpu(model,np.array([0]),np.zeros((p.grid.n,6)),
                                p.grid.volume[:1],np.array([[[loss,0.]]]),np.array([gap]),np.array([gap]))[0,0]
        self.assertGreater(rates(0.)[0],0.)
        self.assertEqual(rates(.5)[0],0.)
        self.assertAlmostEqual(rates(.5)[1]/rates(0.)[1],np.sqrt(2.))

    def test_species_recoil(self):
        from electron_cr import relative,drift_exchange
        p,_ = ensemble([[2.e6,0,0],[-1.e6,0,0]],[1.,1.])
        p.s.update(gas_cr_species=True)
        f = p.fluids
        f.edges = [edge for edge in f.edges if edge[0]==0]
        mom,_ = sample(p,())
        E,d,w,factors = relative(f,mom)
        initial = p.data[:2,3:6].copy()
        other = f.q[1].copy()
        drift_exchange(f,d,w,np.full(p.grid.n,.5),factors)
        np.testing.assert_array_equal(other,f.q[1])
        energy = .5*m_e*np.sum(initial**2-p.data[:2,3:6]**2)-f.cr_work
        self.assertAlmostEqual(energy/E.sum(),.75)
        np.testing.assert_allclose(f.q[0][0,1:4]*p.grid.volume[0],
                                   m_e*(initial-p.data[:2,3:6]).sum(0),atol=1.e-34)
        self.assertGreater(f.cr_component_J[0],0.)

    def test_differential(self):
        import dcs
        rows = [[1,4,E,a,y*1.e-21] for E in (1,3) for a,y in zip((0,90,180),[1,1,1] if E==1 else [2,1,0])]
        data = dcs.pack(dict(mcc=True,gas_dcs=rows))
        self.assertIsNone(dcs.cosine(data,3,.9,.5))
        self.assertIsNone(dcs.cosine(data,2,1,.5))
        for u in (.01,.2,.7,.99):
            self.assertAlmostEqual(dcs.cosine(data,3,1,u),2*u-1.)
        self.assertAlmostEqual(dcs.cosine(data,3,2,.375),0.)
        for bad in (rows[1:],rows+[rows[0]],rows[:3],[[*r[:4],0.] for r in rows]):
            with self.assertRaises(ValueError):
                dcs.pack(dict(mcc=True,gas_dcs=bad))

    def test_midpoint_balance(self):
        v = np.array([[.2,0,0],[.6,0,0],[0.,.9,0.],[-1.8,0,.2],[0.,-1.,-.3]])*1.e6
        w = np.array([3.,1.,2.,1.,2.])
        p,_ = ensemble(v,w)
        p.s.update(gas_cr_mid=True,gas_cr_tol=.01,gas_cr_levels=True,gas_cr_species=True,
                   gas_cr_drift=True,gas_cr_selective=True,gas_eedf_cr=True)
        f = p.fluids
        f.progress = None
        a = {}
        mom,_ = sample(p,(),a)
        advance(f,mom,a,1.e-13)
        self.assertGreater(f.cr_mid,0)
        loss = .5*m_e*(w@(v*v-p.data[:len(w),3:6]**2)).sum()
        cost = (f.eedf_counts[:,0]-f.eedf_counts[:,1])@np.array([edge[3] for edge in f.edges])
        self.assertAlmostEqual(loss/(cost+sum(f.cr_component_J)),1.,places=7)

    def test_new_options(self):
        for name in ('gas_cr_mid','gas_cr_levels','gas_cr_species'):
            with self.assertRaises(ValueError):
                validate(settings(**{name:True}),{})


    def test_selective_trial(self):
        from electron_cr import trial_shape
        v = np.array([[-2.,0,0],[1.,0,0],[.5,0,0]])*1.e6
        w = np.array([1.,1.,2.])
        p,_ = ensemble(v,w)
        mom,_ = sample(p,())
        before = p.data.copy()
        p.edges = [(0,0,1,.75*m_e*1.e12,1.e-38,0.,0.)]
        scale = np.array([.95])
        offset = trial_shape(p,np.array([0]),np.zeros((1,6)),np.array([1.e-12]),
                             np.array([[1.e25,0.]]),mom,np.zeros(3,int),v,w,scale)
        y = scale[0]*v+offset
        self.assertGreater(np.linalg.norm(offset),1.)
        np.testing.assert_allclose(w@y,w@v,atol=1.e-8)
        self.assertAlmostEqual((w@(y*y)).sum()/(w@(v*v)).sum(),scale[0]**2)
        np.testing.assert_array_equal(p.data,before)

    def test_level_tolerance(self):
        from multifluid import level_weights
        opt = dict(gas_cr_levels=True,gas_cr_tol=.01,gas_cr_tolerances=[[2,50,.001]])
        levels = [(0,0),(1,50),(0,50)]
        weights = level_weights(opt,levels)
        np.testing.assert_allclose(weights,[1,10,1])
        pop = np.array([[1.,0.,1.e4]])
        result = double_step(pop,[(0,1)],np.array([[[1.,0.]]]),True,weights=weights)
        self.assertAlmostEqual(result[-1][0],1.)
        for rows in ([[2,55,.1]],[[2,50,0]],[[2,50,.1]]*2):
            with self.assertRaises(ValueError):
                level_weights(dict(opt,gas_cr_tolerances=rows),levels)

    def test_rate_recoil(self):
        from electron_cr import relative
        p,_ = ensemble([[1.e6,0,0],[-.5e6,0,0]],[1.,1.])
        p.s.update(gas_cr_rate_recoil=True,gas_cr_species=True)
        mom,_ = sample(p,())
        coeff = np.zeros((p.grid.n,len(p.edges),2))
        coeff[:,0,:] = 1.e-14
        factors = relative(p.fluids,mom,coeff)[-1]
        np.testing.assert_allclose(factors[:,0],1.)
        np.testing.assert_allclose(factors[:,1],0.)
        np.testing.assert_allclose(relative(p.fluids,mom,0*coeff)[-1],1.)

    def test_dcs_integral(self):
        import dcs
        y = 1.e-21
        rows = [[1,4,E,a,y] for E in (2.,3.) for a in (0.,23.,104.,180.)]
        s = dict(mcc=True,gas_dcs=rows,elastic_m2=4*np.pi*y,gas_dcs_strict=True)
        self.assertLess(dcs.audit(s)[0]['relative'],1.e-13)
        s['elastic_m2'] *= 2.
        with self.assertRaises(ValueError):
            validate(s,{})
        r = dcs.audit(dict(s,gas_dcs_strict=False))[0]
        self.assertAlmostEqual(r['relative'],.5)
        self.assertEqual(r['mismatch'],2)

    def test_dcs_lxcat(self):
        import dcs
        rows = [[1,1,E,a,2.e-21/(4*np.pi)] for E in (1.,4.,8.) for a in (0.,180.)]
        s = dict(mcc=True,gas_dcs=rows,lxcat=dict(impact=dict(kind='IONIZATION',
                 threshold=2.,data=[[2.,0.],[6.,4.e-21]])))
        r = dcs.audit(s)[0]
        self.assertEqual((r['checked'],r['missing'],r['mismatch']),(1,2,0))
        self.assertEqual(r['energy_eV'],4.)
        with self.assertRaises(ValueError):
            dcs.audit(dict(s,gas_dcs_strict=True))

    def test_resident_buffers(self):
        import cr_device
        s = settings(gas_cr_species=True,gas_cr_selective=True,gas_cr_mid=True)
        a = cr_device.reserve(s,1000,8000,6)
        self.assertEqual(a['cr_population'],48000)
        self.assertEqual(a['cr_activity'],16000)
        self.assertEqual(a['cr_compact'],8*512*(2*len(s['gas_lines'])+4))
        self.assertEqual(a['cr_hazards'],16*1000*len(s['gas_lines']))


    def test_energy_ratio(self):
        # A two-level one-way decay, one Euler step vs two half steps.
        pop = np.array([[1.,0.]])
        result = double_step(pop,[(0,1)],np.array([[[1.,0.]]]),
                             budget=(np.array([3.]),np.array([2.])))
        self.assertAlmostEqual(result[-1][0],(1/2-1/2.25)*3/2)

    def test_energy_only(self):
        p,_ = ensemble([[2.e6,0,0],[-1.e6,0,0]],[1.,1.])
        p.s.update(gas_cr_energy_tol=1.e-15,gas_eedf_cr=True)
        a = {}
        mom,_ = sample(p,(),a)
        f = p.fluids
        f.progress = None
        advance(f,mom,a,1.e-12)
        self.assertGreater(f.cr_retries,0)
        self.assertGreater(f.cr_energy_floor,0)
        self.assertEqual(f.cr_error_floor,0)
        self.assertEqual(f.cr_min,1/32)

    def test_transport_reference(self):
        import dcs
        y = 1.e-21
        rows = [[1,4,E,a,y] for E in (2.,3.) for a in range(0,181,15)]
        s = dict(mcc=True,gas_dcs=rows,elastic_m2=4*np.pi*y,gas_dcs_strict=True,
                 gas_mt=[[1,4,0,E,4*np.pi*y] for E in (1.,4.)])
        report = dcs.audit(s)[0]
        self.assertEqual(report['mt_checked'],2)
        self.assertLess(report['mt_relative'],1.e-13)
        self.assertLess(report['angular_mt_change'],1.e-13)
        with self.assertRaises(ValueError):
            dcs.audit(dict(s,gas_mt=[[1,4,0,2.,y]]))

    def test_angular_order(self):
        import dcs
        mu = np.linspace(-1.,1.,65)
        total,mt,_,_,order,mt_order = dcs.angular_check(mu,1+mu+mu**2)
        self.assertAlmostEqual(order,2.,places=7)
        self.assertAlmostEqual(mt_order,2.,places=7)
        self.assertAlmostEqual(total/np.pi,16/3,delta=.001)
        self.assertAlmostEqual(mt/np.pi,4.,delta=.002)
        self.assertIsNone(dcs.angular_check(mu[::64],np.ones(2))[2])

    def test_transition_table(self):
        import dcs
        s = settings()
        rows = [[1,2,E,a,v*1.e-21,line] for line in (1,2)
                for E in (2.,4.) for a,v in zip((0,90,180),[3,1,0] if line==1 else [0,1,3])]
        s.update(gas_dcs=rows)
        packed = dcs.pack(s)
        self.assertGreater(dcs.scatter(packed,0,2,1,3.,.5),0.)
        self.assertLess(dcs.scatter(packed,0,2,2,3.,.5),0.)
        self.assertIsNone(dcs.scatter(packed,0,3,1,3.,.5))
        self.assertEqual([d['line'] for d in dcs.audit(s)],[1,2])
        with self.assertRaises(ValueError):
            dcs.pack(dict(s,gas_dcs=[[1,2,1.,0.,1.,3]]))

    def test_transition_integral(self):
        import dcs,multifluid
        from scipy.constants import e
        s = settings()
        edge = multifluid.layout(s)[1][0]
        s.update(gas_dcs_strict=True,gas_dcs=[[1,t,E,a,edge[t+2]/(E*e*4*np.pi),1]
                 for t in (2,3) for E in (2.,3.) for a in (0,90,180)])
        self.assertTrue(all(d['checked']==2 and d['mismatch']==0 for d in dcs.audit(s)))

    def test_energy_cancellation(self):
        pop = np.array([[1.,0.,0.,1.]])
        rates = np.array([[[1.,0.],[0.,1.]]])
        budget = (np.ones(2),np.ones(1))
        args = (pop,[(0,1),(2,3)],rates)
        self.assertAlmostEqual(double_step(*args,budget=budget)[4][0],0.)
        local = double_step(*args,budget=(*budget,np.array([0,1])))
        self.assertAlmostEqual(local[4][0],1/18)

    def test_linear_amr(self):
        from multifluid import prolong
        box = np.array([[0,0,0,2],[2,0,0,2],[4,0,0,2]])
        ids = np.indices((2,2,6))[2]//2
        children = np.array([[2+x,y,z,1] for x,y,z in np.ndindex(2,2,2)])
        src = np.array([[.9,.1],[.8,.2],[.7,.3]])
        dst = np.tile(src[1],(8,1))
        prolong(box,ids,children,src,dst)
        np.testing.assert_allclose(dst[:,1],.2+.05*(children[:,0]-2.5))
        np.testing.assert_allclose(dst.sum(1),1.)
        np.testing.assert_allclose(dst.mean(0),src[1])
        src[2] = src[0]
        prolong(box,ids,children,src,dst)
        np.testing.assert_allclose(dst,np.tile(src[1],(8,1)))

    def test_positive_amr_corner(self):
        from multifluid import prolong
        box = np.array([[2*x,2*y,2*z,2] for z,y,x in np.ndindex(3,3,3)])
        ids = np.arange(27).reshape(3,3,3).repeat(2,0).repeat(2,1).repeat(2,2)
        children = np.array([[4+x,4+y,4+z,1] for x,y,z in np.ndindex(4,4,4)])
        fraction = np.clip(.01+.01*(box[:,:3].sum(1)/2-3),0,1)
        src = np.column_stack([fraction,1-fraction])
        dst = np.zeros((64,2))
        prolong(2*box,ids.repeat(2,0).repeat(2,1).repeat(2,2),children,src,dst)
        self.assertTrue((dst>=0).all())
        np.testing.assert_allclose(dst.sum(1),1.)
        np.testing.assert_allclose(dst.mean(0),src[13])

    def test_energy_key_and_recoil(self):
        import dcs
        from scipy.constants import h,c,e
        s = settings()
        s.update(gas_dcs=[[1,t,E,a,y,0,8000] for t in (2,3) for E in (.5,2.)
                          for a,y in ((0,3.e-21),(90,2.e-21),(180,1.e-21))],
                 gas_mt=[[1,2,0,8000,2.,1.e-20]])
        s['gas_lines'][:2] = s['gas_lines'][1::-1]
        up,down = dcs.audit(s)
        self.assertEqual(up['line'],2)
        self.assertEqual(up['mt_checked'],1)
        self.assertIsNone(up['longitudinal_m2'][0][1])
        for sign,r in [(-1,up),(1,down)]:
            # Piecewise-uniform cosine intervals have mean cos = 1/8.
            expected = 8*np.pi*1.e-21*(1-.125*np.sqrt(1+sign*800000*h*c/(2*e)))
            self.assertAlmostEqual(r['longitudinal_m2'][1][1]/expected,1.)
        with self.assertRaises(ValueError):
            dcs.pack(dict(s,gas_lines=s['gas_lines']+[s['gas_lines'][1]]))

    def test_local_refinement(self):
        import dcs
        mu = np.array([-1.,0.,1.])
        xx,yy = dcs.refine(mu,np.array([[1.,1.,9.],[2.,2.,2.]]))
        self.assertEqual((xx<0).sum(),1)
        self.assertGreater((xx>0).sum(),1)
        # Exact integral for y=1+8*max(mu,0).
        before = dcs.moments(mu,np.array([1.,1.,9.]))
        after = dcs.moments(xx,yy[0])
        self.assertAlmostEqual(after[0],12*np.pi)
        self.assertLess(abs(after[1]-20*np.pi/3),abs(before[1]-20*np.pi/3)/50)
        self.assertAlmostEqual(dcs.moments(xx,yy[1])[1],8*np.pi)

    def test_amr_capacity(self):
        import cr_device
        a = cr_device.reserve(settings(),100,600,6)
        self.assertEqual(a['cr_population'],a['cr_amr'])
        self.assertEqual(a['cr_amr'],4800)
