"""Manufactured time refinement and optional OpenCL batch benchmark."""
from pathlib import Path
from time import perf_counter
import argparse,sys,tempfile
import numpy as np
from scipy.constants import c
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from leaf_wave import Faces,SPLIT,geometry
from octree import Octree
import capacity


def case(n):
    g = Octree((n,)*3,(1.e-6,)*3,dict(parents=64,threshold=.1),4)
    g.build(np.all(abs(np.indices(g.shape)-(n-1)/2)<1.6,axis=0).ravel())
    f = Faces(g,2)
    v = np.zeros((g.n,6))
    v[:,0] = v[:,4] = np.exp(-((geometry(g)[:,2]*1e6-n*.4)/1.2)**2)
    return f,v[:,None,:]*SPLIT,g.volume


def temporal():
    f,u,vol = case(6)
    t = f.dt*8
    ref = f.propagate(u,t/512,512).sum(axis=1)
    norm = lambda x: np.sqrt(vol@(x*x).sum(axis=1))
    previous = None
    for n in (8,16,32,64):
        err = norm(f.propagate(u,t/n,n).sum(axis=1)-ref)/norm(ref)
        print(n,t/n,err,np.log2(previous/err) if previous else '')
        if previous:
            assert err<previous*.31
        previous = err


def boundary(n,layers):
    g = Octree((n,)*3,(1.e-6,)*3,dict(parents=0,threshold=.1),4)
    f = Faces(g,layers)
    x,y,z = (geometry(g)*1e6-n/2).T
    r2 = x*x+y*y+z*z
    # Curl of a Gaussian potential, initially zero magnetic field.
    u = np.zeros((g.n,6))
    u[:,0] = -y*np.exp(-r2/3.)
    u[:,1] = x*np.exp(-r2/3.)
    v = u[:,None,:]*SPLIT
    trace = []
    for i in range(24):
        v = f.propagate(v,.12e-6/c,8)
        trace.append(v[r2<9].sum(axis=1))
    return np.array(trace)


def reflection():
    reference = boundary(30,0)
    for n,layers in ((14,0),(14,2),(14,4),(18,2),(22,4)):
        trace = boundary(n,layers)
        error = np.max(abs(trace[12:]-reference[12:]))/np.max(abs(reference))
        print(n,'layers',layers,'late deviation / peak',error)
        if n==14 and layers==0:
            baseline = error
        if n>14:
            assert error<baseline
            baseline = error


def coupled(adapter,kinetic=False,closure=False):
    from tests.test_leaf_wave import short_case,ignore,processing
    scheduler = capacity.Scheduler(tempfile.gettempdir())
    spec,opt = short_case()
    cfg = opt['coupled']
    if kinetic:
        cfg['series'].update(ions=True,mcc=True,ion_K=500.,ion_u=40.,neutral_m3=1.e26,
            elastic_m2=3.e-20,cx_m2=1.e-15,impact_m2=2.e-20,alpha_m3s=1.e-10,threshold_eV=5.,
            pic_K=2.e5,seed_ne=1.e23,gauss_steps=3,field_amr=True)
    if kinetic in (2,3,4,5,6):
        import lxcat
        example = Path(__file__).resolve().parents[1]/'examples/pic-synthetic-lxcat.txt'
        blocks = lxcat.preview(dict(name=example.name,text=example.read_text()))['rows']
        cfg['series'].update(lxcat=dict(zip(lxcat.CHANNELS,blocks)),z_max=4,coulomb=True,
                             pic_heat=True,local_pairs=True,ln_lambda=5.)
    if kinetic in (3,4,5,6):
        cfg['series'].update(species=[['A',4.,3.,1,3.,1.e-14,4.,0.,6.,0.],['B',40.,1.,2]],opal_eV=8.,
                             excited_fraction=.4,g_ratio=.5,dense_pairs=True,face_ampere=True,pml=0,gauss_steps=0,
                             seed_ne=1.e20,energy_projection=True)
    if kinetic in (4,5,6):
        cfg['series'].update(pml=1,closed_energy=True,neutral_gases=[
            [5.e25,0.,0.,5.,1.e-16,4.e-16,2.e-16,.005,.4,.5,600.,2.e-19,1.e-20,.05],
            [6.e25,2.e-20,2.e-20,6.,1.e-16,3.e-16,4.e-16,.008,.1,.7]],
            neutral_tables=[dict(zip(lxcat.CHANNELS[:3],blocks)),{}])
    if kinetic==6:
        cfg['series']['neutral_gases'][1][3] = 3.
        cfg['series'].update(gas_auto=True,gas_memory_ns=.1,gas_local=True,
            gas_corr_gases=[[1,5.,-.8],[1,20.,-.3],[1,50.,.25],[2,5.,.15],[2,50.,.45]],gas_leaf_rates=closure,gas_amr_wls=closure,gas_ion_cos=-.6,gas_cr_map=closure,gas_ion_recoil=True,gas_dcs_exact=True,gas_finite_mass=True,gas_energy_tols=[.0008,.0012] if closure else [],
            gas_cr_components=closure,gas_amr_linear=closure,gas_dcs_refine=True,
            gas_cr_energy_tol=.001 if closure else 0.,gas_cr_rate_recoil=closure,gas_cr_tolerances=[[1,8000,.0007]] if closure else [],
            gas_cr_mid=closure,gas_cr_species=closure,gas_cr_levels=closure,
            gas_dcs=[[1,4,E,a,y] for E in (.001,10000.) for a,y in ((0,3.e-21),(90,2.e-21),(180,1.e-21))] if closure else [
                [1,2,E,a,y,0,8000 if line==1 else 12000] for line in (1,2) for E in (1.6,10000.) for a,y in
                ((0,line*1.e-21),(90,1.e-21),(180,(3-line)*1.e-21))],
            gas_cr_tol=1.e-3 if closure else 0.,gas_cr_drift=closure,gas_scatter_g=.35 if closure else 0.,
            gas_eedf_cr=closure,gas_cr_fraction=.5 if closure else 0.,gas_cr_selective=closure,gas_independent=True,gas_tensor=True,gas_rates=True,gas_adaptive=True,gas_max_nodes=65,gas_local_te=True,gas_eedf=[.5,1.5,5.,20.],gas_sample=3,gas_photo_edges=[.1,.5,1.],
            gas_stark=[[1,1.e16,12500.,1.3e5,.01,1.e16],[1,1.e16,12500.,1.6e5,400.,1.e16],[1,1.e16,12500.,2.e5,.01,1.e16]],
            gas_broadening=[[2.e-19,0.]]+[[2.e-19,.001]]*3,gas_photo=[[0.,1.e-20],[0.,1.e-20],[0.,0.]],gas_angle=.55,gas_continuum=[[1.e-20,2.e-20],[0.,0.],[3.e-20,0.]],gas_doppler=True,gas_prd=.6,gas_gamma=[.01,200.,150.,80.],
            gas_cascade=[[1,12000,.4],[1,8000,.2],[2,15000,.6]],gas_widths=[.1,650.,700.,450.],gas_nodes=9,gas_motion=True,alpha_m3s=1.e-8,gas_feedback=True,gas_opacity=[1.e-20,1.e-19,2.e-20,3.e-19],gas_velocity=[[300.,0.,0.],[-100.,0.,20.]],
            gas_lines=[[1,0,8000,1,3,1.e8,200],[1,0,12000,1,5,2.e8,250],
                       [2,0,10000,1,3,1.e8,210],[2,10000,15000,3,5,1.e8,400]])
    if kinetic==5:
        opt['laser']['power'] = 12.
        cfg['volume']['spatial']['angular'].update(upsilon=[.05],transitions=[[0.,20164.,1,3,1.e8,0,.04]])
        cfg['series'].update(cr_transition=1)
    cfg.update(device='GPU',adapter=adapter)
    _,token = scheduler.check(capacity.estimate('processing',dict(project=spec,options=opt)),hold=True)
    try:
        pair = []
        for device in ('CPU','GPU'):
            cfg['device'] = device
            t = perf_counter()
            record = processing.solve(spec,opt,ignore)['series']['records'][0]
            m = record['maxwell']
            if kinetic in (4,5,6):
                print('Global',record['global_energy']['relative'],'CR',m['cr_counts'],m['cr_transfer_J'],'gas',record['out_gas_pg'],'mechanics',record['mechanics'])
                assert record['global_energy']['strict'] and record['global_energy']['relative']<1e-7
            print(device,'seconds',perf_counter()-t,'particles',m['pic_count'],'continuity',m['continuity'],'events',m['events'],'Gauss',m['gauss_before'],m['gauss_after'])
            if kinetic in (2,3,4,5,6):
                print('Z populations',m['charge_states'],'pair events',m['pair_events'],'surface J',m['pic_target_J'])
            if kinetic in (3,4,5,6):
                print(m['species'],m['balance'])
                if kinetic in (4,5,6):
                    print('Neutrals',m['neutral_events'],'PML',m['pml_J'])
                    assert all(m['neutral_events'][i]>0 for i in (0,1,4,5,8,9))
                assert m['balance']['relative']<1.e-8 and m['gauss_after']<1.e-9
                assert m['pair_events'][4]>0
                if kinetic==6:
                    print('Transitions',m['neutrals']['events'])
                    print('Feedback',m['neutrals']['ionized'],m['neutrals']['impulse_Ns'],m['neutrals']['absorbed_J'])
                    assert min(m['neutrals']['ionized'])>0 and m['neutrals']['absorbed_J']>0
                    assert all(sum(a[:2])>0 for a in m['neutrals']['events'])
                    assert record['global_energy']['relative']<1.e-7
                elif kinetic==5:
                    assert m['cr_counts'][0]>0 and m['cr_transfer_J']>0 and record['out_gas_pg']>0
                else:
                    assert m['balance']['superelastic']
                assert abs(m['balance']['physical_J'])<1.e-9*m['balance']['initial_kinetic_J']
            pair.append(m)
        if kinetic==6:
            a,b = (x['neutrals'] for x in pair)
            transfer = np.asarray(a['redistribution']['transfer'])
            print('Returned atoms',a['returned'],'overlap',transfer.sum()-transfer.trace())
            assert transfer.sum()>transfer.trace() and sum(a['returned'])>0
            assert sum(a['cascade_atoms'])>0 and 0<a['free_bound_J']<a['capture_binding_J']
            print('AMR transfers',a['redistribution']['memory_remaps'],b['redistribution']['memory_remaps'],'continuum',a['continuum_heat_J'])
            print('adaptive',a['redistribution']['expansions'],a['redistribution']['electron_K'],a['photo_hist'])
            print('Line nodes',a['redistribution']['line_nodes'])
            assert a['eedf_cr']==b['eedf_cr']==closure
            if not closure:
                assert [v['line'] for v in m['dcs_report']]==[1,2]
            if closure:
                print('CR systems, retries, floor, limited',b['cr_gpu_systems'],b['cr_retries'],b['cr_floor'],b['cr_limited'])
                np.testing.assert_allclose(a['cr_energy_usage'],b['cr_energy_usage'],rtol=1.e-6)
                assert a['leaf_trials']==b['leaf_trials']
                assert a['cr_retry_map']==b['cr_retry_map']
                counts = np.asarray(b['cr_retry_map']['counts'])
                print('CR map',counts.shape,int(counts[:,0].sum()),int(counts[:,0].max()),np.count_nonzero(counts[:,0]))
                assert counts[:,0].sum()==b['cr_retries']
                print('Retry causes',b['cr_retry_causes'])
                assert a['cr_retry_causes']==b['cr_retry_causes']
                print('Energy tolerance usage',b['cr_energy_usage'])
                print('GPU level transfers, reuse, energy error',b['cr_amr_transfers'],b['cr_amr_reuse'],b['cr_energy_error'])
                assert b['cr_amr_transfers']>=b['cr_amr_reuse']>0
                np.testing.assert_allclose(a['cr_energy_error'],b['cr_energy_error'],rtol=1.e-6,atol=1.e-13)
                assert 0<b['cr_population_syncs']<b['cr_substeps']
                assert b['cr_queued']>0 and b['cr_mid_trials']==a['cr_mid_trials']>0
                assert b['cr_gpu_systems']>0 and not a['cr_gpu_systems']
                for key in ('cr_retries','cr_error_floor','cr_floor','cr_limited','cr_min_fraction','cr_substeps'):
                    assert a[key]==b[key],key
            assert b['redistribution']['history_bytes_per_leaf']==48*sum(b['redistribution']['line_nodes'])
            assert a['redistribution']['node_changes']>0
            assert len(a['electrons']['frames'])>1
            for x,y in zip(a['electrons']['frames'],b['electrons']['frames'],strict=True):
                for key in ('tensor_K','principal_K','effective','anisotropy','temperature_se_K','agyrotropy_Q','Q_bias','parallel_Pa','perpendicular_Pa'):
                    np.testing.assert_allclose(np.array(x[key],float),np.array(y[key],float),rtol=1.e-6,atol=2.e-6)
                for r,t in zip(x['rates'],y['rates'],strict=True):
                    for key in ('coefficient_m3s','rate_m3s','se_m3s','events_s'):
                        np.testing.assert_allclose(np.array(r[key],float),np.array(t[key],float),rtol=1.e-6,atol=1.e-25)
                np.testing.assert_allclose(x['bins'],y['bins'],rtol=1.e-7,atol=1.e-27)
                np.testing.assert_allclose(x['cells'],y['cells'],rtol=1.e-7,atol=1.e-8)
            assert np.count_nonzero(np.array(a['photo_hist'])[:,:,0])>=2
            assert np.sum(a['photo_counts'])>0
            assert np.sum(a['continuum_heat_J'])>0
            assert a['redistribution']['memory_remaps']==b['redistribution']['memory_remaps']>0
            print('Coherent photons',a['redistribution']['coherent_photons'])
            assert sum(a['redistribution']['coherent_photons'])>0
            for key in ('transfer','heat_J','spectrum','coherent_photons','directional_escape','widths_cm','local_widths_cm','memory_steps','expansions','nodes','line_nodes','line_limit_steps','node_changes','node_limit_steps','electron_K','stark_clamped'):
                np.testing.assert_allclose(a['redistribution'][key],b['redistribution'][key],rtol=1.e-7,atol=1.e-32)
            for key in ('photo_hist','photo_counts','photo_energy_J','photo_excess_J','continuum_heat_J','continuum_emitted_J','cascade_atoms','free_bound_J','capture_binding_J','events','ionized','returned','reabsorbed','impulse_Ns'):
                np.testing.assert_allclose(a[key],b[key],rtol=1.e-8,atol=1.e-32)
            for x,y in zip(a['components'],b['components']):
                for key in ('fields','populations'):
                    np.testing.assert_allclose(x[key],y[key],rtol=1.e-8,atol=1.e-9)
        if kinetic in (3,4,5,6):
            np.testing.assert_allclose([x[1:] for x in pair[0]['species']],[x[1:] for x in pair[1]['species']])
            for key in pair[0]['balance']:
                if key not in ('relative','residual_J'):
                    np.testing.assert_allclose(pair[0]['balance'][key],pair[1]['balance'][key],atol=1.e-24,rtol=1.e-7)
        for key in ('fields','history','kinetic_J','ion_J','pic_count','ion_count','crossings','cells','events','charge_states','pair_events','neutral_events','pic_target_J','pic_unused_J'):
            a,b = [np.asarray(m[key]) for m in pair]
            np.testing.assert_allclose(a,b,atol=1.e-25 if key=='kinetic_J' else 1.e-10,rtol=1.e-7)
        diff = np.abs(np.subtract(pair[0]['fields'],pair[1]['fields']))
        print('max absolute E, B, J difference',*[diff[:,i:i+3].max() for i in (0,3,6)])
    finally:
        scheduler.release(token)


def adaptive(adapter):
    from tests.test_volume_plume import gas
    from particle_gpu import GPU
    cap = 125*8**3*8
    card = GPU(adapter,125,True,True,True,dict(amr_active=4,amr_prev=8192*40,amr_csr=8*(1+26*8192),amr_ids=cap,amr_next=cap,amr_cells=8192*40))
    try:
        for depth in (1,2,3):
            rng = np.random.default_rng(2443)
            cpu,gpu = gas(),gas()
            gpu.gpu = card
            for v in (cpu,gpu):
                v.grid = Octree(v.shape,v.spacing,dict(depth=depth,parents=39,threshold=.13),1)
                v.grid.stable = True
            for iteration in range(5):
                data = rng.random(cpu.grid.n) if iteration!=4 else np.ones(cpu.grid.n)
                for v in (cpu,gpu):
                    v.mass = (1.e-5*data)*v.grid.length/2.e-6
                    v.pop[:,0] = v.mass/v.atom
                    v.eh = v.mass*1.e5
                    v.state()
                    v.grid.adapt(v)
                assert cpu.grid.marks==gpu.grid.marks,(depth,iteration,cpu.grid.marks^gpu.grid.marks)
                for key in ('ids','cells','links','parent'):
                    np.testing.assert_allclose(getattr(cpu.grid,key),getattr(gpu.grid,key),rtol=1e-13)
                np.testing.assert_allclose(cpu.grid.incidence.toarray(),gpu.grid.incidence.toarray(),rtol=1.e-13)
                for key in ('mass','eh','pop','peaks'):
                    np.testing.assert_allclose(getattr(cpu,key),getattr(gpu,key),rtol=1e-11,atol=1e-25)
            print('GPU adaptive budget, hysteresis, links and transfer OK',depth)
    finally:
        card.close()


def check_scan(card):
    from photo_pairs import scan,capacity
    from particle_gpu import P
    ptr = P(card.scratch[0])
    rng = np.random.default_rng(42)
    for n in (1,63,64,65,129,4096,4097,16387):
        counts = rng.integers(0,129,n,dtype=np.int32)
        assert capacity(n*128)<=card.sizes[0]
        card.upload(ptr,counts,'photo_scan')
        total = scan(card,ptr,n)
        result = np.empty(total+1,dtype=np.int32)
        card.read(ptr,0,result,'photo_scan')
        np.testing.assert_array_equal(result[:n],np.cumsum(counts)-counts)
        assert result[total]==counts.sum() and result.nbytes==capacity(128*n)
    print('GPU exclusive scan OK through',n,'blocks')


def check_controller(card):
    from types import SimpleNamespace
    from kinetic_gpu import P
    from electron_cr import double_step
    import cr_device
    edge = (0,0,1,1.,1.,0.,0.)
    p = SimpleNamespace(gpu=card,xs=np.array(edge),edges=[edge],cr_pitch=4)
    coeff = np.array([.01,1.,10.])
    raw = np.zeros((3,4))
    raw[:,0] = coeff
    card.upload(P(card.static['kinetic_stats']),raw,'cr_matrix')
    pop = np.tile([1.,0.],(3,1))
    after,avg,events,meta = cr_device.solve(p,pop,np.arange(3),np.full(3,1/32),
                                          np.full(3,32),np.ones(3),0.,.01)
    for i,c in enumerate(coeff):
        step,retries = 32,0
        while True:
            result = double_step(pop[i:i+1],[(0,1)],np.array([[[step*c/32,0.]]]))
            if result[-1][0]<=.01 or step==1:
                break
            step //= 2
            retries += 1
        for a,b in zip((after,avg,events),result[:3]):
            np.testing.assert_allclose(a[i],b[0],rtol=1.e-12)
        np.testing.assert_allclose(meta[:,i],[step,retries,result[-1][0]],atol=1.e-14)
    assert meta[1,0]==0 and 0<meta[1,1]<5 and meta[1,2]==5
    print('GPU CR ticks, retries, errors',meta.tolist())

    # Cold cells and singleton ensembles must not enter the device queue.
    p.grid = SimpleNamespace(n=3)
    p.cr_pitch = 5
    fields = np.zeros((3,5))
    fields[:,0] = [2.,2.,1.]
    fields[:,4] = [1.,0.,1.]
    stats = np.column_stack(([2.,2.,1.],raw))
    card.upload(P(card.static['kinetic_stats']),stats,'cr_queue')
    card.upload(P(card.static['electron_fields']),fields,'cr_queue')
    np.testing.assert_array_equal(cr_device.queue(p,32,None),[0])
    fields[1,4] = 1.
    card.upload(P(card.static['electron_fields']),fields,'cr_queue')
    active = cr_device.queue(p,32,None)
    np.testing.assert_array_equal(np.sort(active),[0,1])
    trial = cr_device.solve(p,pop[active],active,np.full(2,1/32),np.zeros(2),
                            np.ones(2),0.,.01,0)
    np.testing.assert_array_equal(trial[-1][0],meta[0,active])
    assert cr_device.pending(p)==1
    np.testing.assert_array_equal(cr_device.queue(p,0,None),[1])
    # The next attempt starts with 28 ticks. It must not restart at 32.
    trial = cr_device.solve(p,pop[1:2],np.array([1]),np.array([1/32]),
                            np.zeros(1),np.ones(1),0.,0.,0)
    assert trial[-1][0,0]==28 and not cr_device.pending(p)
    assert not len(cr_device.queue(p,0,None))
    print('GPU CR queue, cold/singleton filters and remaining time OK')

    # Two accepted solves with no intermediate population download. Poison
    # the host copy after uploading and check the analytic Euler product.
    q = np.column_stack((np.zeros((3,5)),pop))
    p.s = {}
    p.fluids = f = SimpleNamespace(p=p,levels=[0,1],q=[q],indices=[np.arange(2)],cr_syncs=0)
    cr_device.begin(f,np.ones(2))
    active = cr_device.queue(p,32,None)
    q[:,5:] = np.nan
    cr_device.solve(p,None,active,np.full(2,1/32),np.zeros(2),np.ones(2),0.,.01,0)
    ids = cr_device.queue(p,0,None)
    np.testing.assert_array_equal(ids,[1])
    cr_device.solve(p,None,ids,np.array([1/32]),np.zeros(1),np.ones(1),0.,0.,0)
    assert f.cr_syncs==0 and not cr_device.pending(p)
    cr_device.finish(f)
    np.testing.assert_allclose(q[:,5],[(1+.005)**-2,(1+2/32)**-2/(1+28/32),1.],rtol=1.e-13)
    np.testing.assert_allclose(q[:,5:].sum(1),1.,rtol=1.e-13)
    assert f.cr_syncs==1
    print('GPU resident populations, two accepted rounds, one return OK')
    q[:,5:] = pop
    cr_device.begin(f,np.ones(2))
    active = cr_device.queue(p,32,None)
    trial = cr_device.solve(p,None,active,np.full(2,1/32),np.zeros(2),np.ones(2),
                            0.,0.,0,etol=.01)
    _,_,_,meta = trial
    # Unit gap and heat capacity: |ΔN_upper| is the energy fraction.
    x = coeff[active]*meta[0]/32
    np.testing.assert_allclose(meta[3],abs(1/(1+x)-1/(1+x/2)**2),atol=1.e-14)
    np.testing.assert_array_equal(meta[0],[32 if i==0 else 8 for i in active])
    print('GPU independent energy control OK',meta[3])
    p.s.update(gas_cr_components=True,gas_energy_tols=[.01])
    cr_device.begin(f,np.ones(2))
    active = cr_device.queue(p,32,None)
    _,_,events,meta = cr_device.solve(p,None,active,np.full(2,1/32),np.zeros(2),np.ones(2),
                                     0.,0.,0,etol=.1)
    np.testing.assert_array_equal(meta[0],[32 if i==0 else 8 for i in active])
    np.testing.assert_allclose(meta[4],meta[3]/.01,atol=1.e-13)
    cr_device.finish(f)
    np.testing.assert_allclose(q[active,6],events[:,0,0],atol=1.e-13)
    np.testing.assert_array_equal(meta[8],meta[1])
    print('GPU component tolerance and event ledger OK',meta[4])


def level_convergence():
    """Compare exact volume averages of a smooth monotone quadratic on nested cells."""
    from multifluid import prolong
    def average(x,h):
        return .2+.1*x+.2*(x*x+h*h/12)
    errors = []
    for n in (8,16,32,64):
        box = np.array([[2*i,0,0,2] for i in range(n)])
        ids = np.indices((2,2,2*n))[2]//2
        cells = np.array([[x,y,z,1] for x in range(2,2*n-2) for y in range(2) for z in range(2)])
        f = average((np.arange(n)+.5)/n,1/n)
        src = np.column_stack((1-f,f))
        dst = src[cells[:,0]//2].copy()
        prolong(box,ids,cells,src,dst)
        np.testing.assert_allclose(dst.reshape(-1,8,2).mean(1),src[1:-1])
        exact = average((cells[:,0]+.5)/(2*n),.5/n)
        errors.append(float(np.max(abs(dst[:,1]-exact))))
    order = np.log2(np.array(errors[:-1])/errors[1:])
    np.testing.assert_allclose(order,2.,atol=1.e-9)
    print('AMR interior fraction errors',errors,'order',order)


def check_prolongation(card):
    from types import SimpleNamespace
    from amr_device import DeviceMap,P
    from tests.test_cr_control import split_sibling
    old,new,ids = split_sibling()
    for name,box in [('amr_prev',old),('amr_cells',new)]:
        card.upload(card.static[name],np.column_stack((box,np.zeros(len(box)))),name)
    card.upload(card.static['amr_next'],ids.astype(float),'amr_next')
    new_ids = np.empty_like(ids)
    for i,(x,y,z,w) in enumerate(new):
        new_ids[z:z+w,y:y+w,x:x+w] = i
    card.upload(card.static['amr_ids'],new_ids.astype(float),'amr_ids')
    grid = SimpleNamespace(n=len(new),ids=ids,volume=new[:,3]**3)
    mesh = DeviceMap(grid,card,P(card.static['amr_next']))
    q = np.zeros((len(old),7))
    q[:,6] = .1+.04*(old[:,0]+.5*old[:,3])
    q[:,5] = 1.-q[:,6]
    state = SimpleNamespace(q=[q,q*2],levels=range(4),indices=[[0,1],[2,3]],cr_amr=0,
                            p=SimpleNamespace(s=dict(gas_amr_linear=True)))
    result = mesh.levels(state,old[:,3]**3)
    np.testing.assert_allclose(result[:,1],.1+.04*(new[:,0]+.5*new[:,3]))
    np.testing.assert_allclose(result[:,2:],2*result[:,:2])
    np.testing.assert_allclose(result[:,:2].sum(1),1.)
    xyz = old[:,:3]+.5*old[:,3:]
    q[:,6] = .1+xyz@np.array([.02,.04,.05])+.04*np.maximum(xyz[:,0]-10,0.)
    q[:,5] = 1.-q[:,6]
    state.q,state.amr_ready = [q,q*2],None
    result = mesh.levels(state,old[:,3]**3)
    fine = (new[:,3]==1)&(new[:,1]<2)
    np.testing.assert_allclose(result[fine,1],q[2,6]+.02*(new[fine,0]-8.5))
    from multifluid import prolong
    state.p.s['gas_amr_wls'] = True
    state.amr_ready = None
    expected = q[ids[tuple(new[:,2::-1].T)],5:].copy()
    prolong(old,ids,new,q[:,5:],expected,weighted=True)
    result = mesh.levels(state,old[:,3]**3)
    np.testing.assert_allclose(result[:,:2],expected)
    # Exercise multiple RHS batches and a species absent at one face.
    fractions = np.column_stack([q[:,6]/20*(1+k/20) for k in range(10)])
    src = np.column_stack((1-fractions.sum(1),fractions))
    src[0] = 0.
    state.q = [np.column_stack((q[:,:5],src))]
    state.levels,state.indices,state.amr_ready = range(11),[list(range(11))],None
    expected = src[ids[tuple(new[:,2::-1].T)]].copy()
    prolong(old,ids,new,src,expected,weighted=True)
    result = mesh.levels(state,old[:,3]**3)
    np.testing.assert_allclose(result,expected,atol=1.e-14)
    print('GPU weighted AMR and CPU agree, including 11 levels and empty neighbor')
    print('GPU linear AMR across coarse/fine faces, two gases OK')


def benchmark(adapter):
    from particle_gpu import GPU
    card = GPU(adapter,125,extended=True,spatial=True,angular=True,pic=dict(pic_pairs=128,pic_xs=56,kinetic_stats=120,cr_queue=44,electron_fields=120,
        cr_inputs=144,cr_matrix=144,cr_rhs=264,cr_population=4096,cr_weights=16,cr_compact=144,
        cr_amr=4096,cr_wls=12288,amr_prev=680,amr_cells=1280,amr_ids=1536,amr_next=1536))
    try:
        check_prolongation(card)
        check_controller(card)
        check_scan(card)
        for depth in (1,2,3):
            g = Octree((5,)*3,(2.e-6,1.e-6,3.e-6),dict(depth=depth,parents=40,threshold=.2),4)
            f = g.factor
            marks = {(f,z*f,y*f,x*f) for z in (1,2,3) for y in (1,2,3) for x in (1,2,3)}
            if f>=4:
                marks.update((f//2,z*f//2,y*f//2,x*f//2) for z in (4,5) for y in (4,5) for x in (4,5))
            if f==8:
                marks.add((2,18,18,18))
            g.build(marks)
            reference = g.cells,g.parent,g.ids,g.links
            g.build(marks,card)
            for src,dest in zip(reference,(g.cells,g.parent,g.ids,g.links)):
                np.testing.assert_array_equal(src,dest)
        print('OpenCL octree and faces match at depths 1, 2, 3')
        f,u,_ = case(12)
        times = [[],[],[]]
        for i in range(5):
            for j in range(3):
                start = perf_counter()
                if j==0:
                    ref = f.propagate(u,f.dt,32)
                elif j==1:
                    out = u
                    for _ in range(32):
                        out = f.propagate(out,f.dt,1,card)
                else:
                    out = f.propagate(u,f.dt,32,card)
                if i:
                    times[j].append((perf_counter()-start)*1000)
                if j:
                    np.testing.assert_allclose(out,ref,rtol=1e-9,atol=1e-13)
        print(card.name,f.n,'leaves CPU / GPU separate / GPU batch ms',np.median(times,axis=1))
    finally:
        card.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter',type=int)
    parser.add_argument('--boundary',action='store_true')
    args = parser.parse_args()
    adapter = args.adapter
    scheduler = capacity.Scheduler(tempfile.gettempdir())
    need = dict(kind='processing',limits=[],ram=512<<20,disk=16<<20,vram=0)
    if adapter is not None:
        from tests.test_pulsefilm import train
        spec,opt = train()
        opt['coupled'].update(device='GPU',adapter=adapter)
        need = capacity.estimate('processing',dict(project=spec,options=opt))
    _,token = scheduler.check(need,hold=True)
    try:
        level_convergence()
        temporal()
        if args.boundary:
            reflection()
        if adapter is not None:
            adaptive(adapter)
            benchmark(adapter)
    finally:
        scheduler.release(token)
    if adapter is not None:
        coupled(adapter)
        coupled(adapter,True)
        coupled(adapter,2)
        coupled(adapter,3)
        coupled(adapter,4)
        coupled(adapter,5)
        coupled(adapter,6)
        coupled(adapter,6,True)
