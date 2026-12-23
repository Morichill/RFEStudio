"""Independent neutral baths for electrons and ions, finite CR transition inventory."""
import numpy as np
from scipy.constants import e,h,c
import lxcat
import dcs


def correlation_table(s):
    """E in target-frame eV. Accept the original flat two-point curve."""
    data = s.get('gas_corr_table',[])
    if data:
        if s.get('gas_corr_curve'):
            raise ValueError('Укажите только одну зависимость g(E).')
    else:
        curve = s.get('gas_corr_curve',[])
        data = [curve[:2],curve[2:]] if curve else []
    if not data:
        return np.empty((0,2))
    table = np.asarray(data,dtype=float)
    if (table.ndim!=2 or table.shape[1]!=2 or not 2<=len(table)<=1024
        or not np.isfinite(table).all() or table[0,0]<0 or np.any(np.diff(table[:,0])<=0)
        or np.any(abs(table[:,1])>.99) or not s.get('gas_ion_recoil')):
        raise ValueError('Для таблицы g(E) нужны отдача, 2–1024 возрастающих энергии и |g| ≤ 0,99.')
    return np.ascontiguousarray(table)


def correlation_tables(s):
    """Select a gas-specific table, falling back to the shared curve."""
    shared = correlation_table(s)
    gases = len(s.get('neutral_gases',[]))
    tables = [shared]*max(1,gases)
    overrides = s.get('gas_corr_gases',[])
    if not isinstance(overrides,list):
        raise ValueError('Ожидаются строки с номером газа, энергией и средним косинусом.')
    groups = {}
    for gas,energy,cosine in overrides:
        if type(gas) not in (int,float) or not 1<=gas<=gases or int(gas)!=gas:
            raise ValueError('Проверьте номер газа в таблице угловой корреляции.')
        groups.setdefault(int(gas)-1,[]).append([energy,cosine])
    for gas,rows in groups.items():
        tables[gas] = correlation_table(dict(gas_corr_table=rows,gas_ion_recoil=s.get('gas_ion_recoil')))
    return tables


def pack_correlations(tables):
    if not any(len(table) for table in tables):
        return np.empty(0)
    # Offsets are measured in pairs from the first row after the header.
    offsets = np.cumsum([0]+[len(table) for table in tables])
    return np.concatenate([offsets]+[table.ravel() for table in tables])


def ion_correlation(tables,kinds,energy,default):
    result = np.full(len(kinds),default,dtype=float)
    for gas,table in enumerate(tables):
        if len(table):
            use = kinds==gas
            result[use] = np.interp(energy[use],table[:,0],table[:,1])
    return result


def validate(s,cfg):
    rows = s.get('neutral_gases',[])
    tables = s.get('neutral_tables',[])
    line = s.get('cr_transition',0)
    if type(line)!=int or line<0 or not isinstance(rows,list) or not isinstance(tables,list):
        raise ValueError('Проверьте нейтральную смесь и номер перехода.')
    if not all(isinstance(s.get(key,[]),list) for key in ('gas_velocity','gas_lines')):
        raise ValueError('Проверьте формат таблиц нейтралов.')
    from electron_spectra import validate as validate_electrons
    validate_electrons(s)
    if type(s.get('gas_dcs_experiment',False))!=bool or s.get('gas_dcs_experiment') and not s.get('mcc'):
        raise ValueError('Для контрольной таблицы NF₃ включите MCC.')
    for flag,dependency in [('gas_amr_wls','gas_amr_linear'),('gas_leaf_rates','gas_eedf_cr')]:
        if type(s.get(flag,False))!=bool or s.get(flag) and not s.get(dependency):
            raise ValueError(f'{flag} требует {dependency}')
    correlation_tables(s)
    covariance = None
    if s.get('gas_cov_matrix'):
        from multifluid import propagated_covariance
        covariance = propagated_covariance(s)
    if (type(s.get('gas_cov_spectrum',False))!=bool or s.get('gas_cov_spectrum') and
        (not covariance or not covariance['lines'] or not (s.get('gas_widths') or s.get('gas_auto')))):
        raise ValueError('Для спектра с ковариацией задайте профиль линии и матрицу для обоих её уровней.')
    if 'gas_cov_samples' in s or 'gas_cov_seed' in s:
        from spectral_ensemble import validate
        samples,_ = validate(s)
        if samples and not all(s.get(flag) for flag in ('maxwell','leaf_wave','pic','mcc')):
            raise ValueError('Ансамбль спектров требует связанного переноса с PIC-MCC на AMR.')
    if any(key in s for key in ('gas_cov_detector','gas_measured_spectrum','gas_detector_calibration_cm',
                                 'gas_detector_slope_ppm','gas_detector_pivot_cm',
                                 'gas_detector_calibration_rho','gas_detector_noise_rho')):
        from spectral_uncertainty import settings
        from spectral_measurements import settings as measurements
        measurements(s,settings(s,covariance))
    seen = set()
    for index,u,v,cov in s.get('gas_line_cov',[]):
        if (not np.isfinite([index,u,v,cov]).all() or index!=int(index) or not 1<=index<=len(s.get('gas_lines',[]))
            or index in seen or min(u,v)<0 or abs(cov)>u*v):
            raise ValueError('Проверьте номер перехода, стандартные ошибки и ковариацию.')
        seen.add(index)
    if s.get('gas_partial_dcs'):
        if not s.get('mcc'):
            raise ValueError('Для частичных сечений включите MCC.')
        dcs.partial_measurements(s['gas_partial_dcs'])
    corr = s.get('gas_ion_cos',-1.)
    if type(corr) not in (int,float) or corr!=-1 and (not s.get('gas_ion_recoil') or
            not (corr==0 or 1.e-6<=abs(corr)<=.99)):
        raise ValueError('Для корреляции включите отдачу при ионизации. Допустимы −1, 0 или 0,000001 ≤ |g| ≤ 0,99.')
    if type(s.get('gas_ion_recoil',False))!=bool or s.get('gas_ion_recoil') and not s.get('gas_finite_mass'):
        raise ValueError('Для отдачи при ионизации включите конечную массу атома.')
    if type(s.get('gas_finite_mass',False))!=bool or s.get('gas_finite_mass') and not (s.get('gas_feedback') and s.get('mcc')):
        raise ValueError('Для конечной массы необходимы MCC и обратная связь с газом.')
    if not rows and (s.get('gas_velocity') or s.get('gas_lines') or s.get('gas_feedback') or s.get('gas_opacity') or s.get('gas_motion') or s.get('gas_widths') or s.get('gas_gamma') or s.get('gas_cascade') or s.get('gas_doppler') or s.get('gas_prd') or s.get('gas_auto') or s.get('gas_angle') or s.get('gas_continuum') or s.get('gas_photo') or s.get('gas_local') or s.get('gas_memory_ns') or s.get('gas_broadening') or s.get('gas_stark') or s.get('gas_te_K') or s.get('gas_adaptive') or s.get('gas_photo_edges')):
        raise ValueError('Сначала задайте состав нейтралов.')
    if not rows and not tables and not line:
        dcs.audit(s)
        return
    if not s.get('mcc') or len(rows)!=len(s.get('species') or [0]) or not rows or len(tables)>len(rows):
        raise ValueError('Для PIC-MCC задайте одну строку нейтралов на каждый сорт ионов.')
    for row in rows:
        bounds = [(0.,1.e29),(0.,1.e-14),(0.,1.e-14),(.001,1.e6),(0.,1.e-14),
                  (0.,1.e-14),(0.,1.e-14),(.001,1.e6),(0.,1.),(1.e-6,1.e6)]
        if not isinstance(row,list) or len(row) not in (10,14) or any(
            type(x) not in (float,int) or not lo<=x<=hi for x,(lo,hi) in zip(row,bounds+[(1.,1.e7),(0.,1.e-14),(0.,1.e-14),(.001,1.e6)])):
            raise ValueError('Проверьте 10 или 14 параметров каждого нейтрального газа.')
    import multifluid
    multifluid.validate(s)
    for table in tables:
        lxcat.validate(table)
        if set(table)-{'elastic','excitation','impact'}:
            raise ValueError('Для нейтралов допустимы только упругий канал, возбуждение и ионизация.')
    if line:
        angular = cfg.get('volume',{}).get('spatial',{}).get('angular',{})
        if not angular.get('upsilon') or line>len(angular.get('transitions',[])):
            raise ValueError('Выберите номер перехода CR с заданными силами столкновений.')
        low,high,_,_,_,z,_ = angular['transitions'][line-1]
        table = tables[0].get('excitation') if tables else None
        if z!=0 or not table or not np.isclose(table['threshold'],100*h*c*(high-low)/e,rtol=.005):
            raise ValueError('Нужен переход нейтрала CR и совпадающий порог возбуждения первой таблицы LXCat (допуск 0,5%).')

    dcs.audit(s)


def births(s):
    if s.get('gas_photo'):
        return True
    if not s.get('neutral_gases'):
        return s.get('impact_m2',0.) or 'impact' in s.get('lxcat',{})
    return (
            any(row[2] for row in s.get('neutral_gases',[])) or
            any('impact' in x for x in s.get('neutral_tables',[])))


def parameters(s):
    tables = s.get('neutral_tables',[])
    rows = s.get('neutral_gases',[])
    params = np.zeros((4,8))
    blocks = [lxcat.pack(s)]
    for j,row in enumerate(rows):
        n,elastic,impact,I,cx,hard,inelastic,loss,f,r = row[:10]
        table = tables[j] if j<len(tables) else {}
        params[j] = sum(map(len,blocks)),n,f,r,cx,hard,inelastic,loss*e
        blocks.append(lxcat.pack(dict(elastic_m2=elastic,impact_m2=impact,threshold_eV=I,lxcat=table)))
    if not rows:
        params[0] = (0,s.get('neutral_m3',0.),s.get('excited_fraction',0.),s.get('g_ratio',1.),
                     s.get('cx_m2',0.),0.,0.,0.)
    blocks.append(dcs.pack(s))
    if s.get('gas_lines'):
        from multifluid import layout
        blocks.append(np.array(layout(s)[1]).ravel())
    return np.concatenate(blocks),params[:max(1,len(rows))]


def prepare(p,gas):
    p.bath.fill(0.)
    if not p.line:
        return
    cr = gas.cr
    i,j,gl,gu,*_ = cr.edges[p.line-1]
    p.gap = cr.energy[j]-cr.energy[i]
    p.ratio_cr = gl/gu
    p.bath[:,:2] = cr.values[:,[i,j]]*gas.area[:,None]


def finish(w,gas):
    p = w.pic
    w.channels += p.bath[:,4:16].sum(axis=0)
    if p.fluids:
        p.fluids.finish(w)
    if p.line:
        cr = gas.cr
        i,j,*_ = cr.edges[p.line-1]
        net = p.bath[:,2]-p.bath[:,3]
        before = cr.stored()
        cr.values[:,i] -= net/gas.area
        cr.values[:,j] += net/gas.area
        np.maximum(cr.values,0.,out=cr.values)
        w.cr_J += gas.area@(cr.stored()-before)
        w.cr_counts += p.bath[:,2:4].sum(axis=0)
        gas.state()


def targets(p,cell,rand,offset):
    # Maxwell velocity in a drifting local bath. One proposal per species and step.
    velocities = []
    for j in range(len(p.targets)):
        data = p.fluids.pool(j)[cell,6:10]
        mean = data[:,:3]
        deviation = np.sqrt(np.maximum(0.,data[:,3]-(mean*mean).sum(axis=1))/3.)
        base = offset+4*j
        r = np.sqrt(-2*np.log(rand(base)))
        phi = 2*np.pi*rand(base+1)
        z = np.sqrt(-2*np.log(rand(base+2)))*np.cos(2*np.pi*rand(base+3))
        velocities.append(mean+deviation[:,None]*np.column_stack((r*np.cos(phi),r*np.sin(phi),z)))
    return velocities


def sample(p,idx,cell,energy,speed,h,rand,active,atoms=None,transition=None):
    from scipy.constants import m_e
    finite = p.s.get('gas_finite_mass',False)
    # Competing Poisson processes. No sequential bias from the order of gases.
    rates = []
    for j,(offset,n,f,ratio,*_) in enumerate(p.targets):
        if atoms:
            rel = p.data[idx,3:6]-atoms[j]
            speed = np.linalg.norm(rel,axis=1)
            energy = .5*m_e*speed**2
        xs = p.xs[int(offset):]
        gap = xs[6]*e
        if p.fluids:
            n = p.bath[cell,16+j]
        low,high = n*(1-f),n*f
        if p.line and j==0:
            low,high = p.bath[cell,0]/p.grid.volume[cell],p.bath[cell,1]/p.grid.volume[cell]
            gap,ratio = p.gap,p.ratio_cr
        el,up,ion = (lxcat.sigma(xs,k,energy/e) for k in range(3))
        down = (high*ratio*lxcat.sigma(xs,1,(energy+gap)/e)*(energy+gap)/np.maximum(energy,1e-60)
                if f or p.line and not j else 0.)
        relative = energy/(1.+m_e/p.masses[j]) if finite else energy
        up = np.where(relative>gap,low*up,0.)
        if p.edges:
            up,down = np.zeros_like(energy),np.zeros_like(energy)
            for species,l,u,delta,forward,reverse,_ in p.edges:
                if species==j and not p.s.get('gas_eedf_cr'):
                    scale = 1./(p.grid.volume[cell]*np.maximum(energy,1.e-60))
                    up += (relative>delta)*p.bath[cell,20+l]*forward*scale
                    down += p.bath[cell,20+u]*reverse*scale
        if p.s.get('gas_ion_recoil'):
            mass = p.masses[j]
            target = atoms[j] if atoms else 0.
            delta = p.data[idx,3:6]-2*target
            target2 = (target*target).sum(1) if atoms else 0.
            excess = energy-xs[10]*e+.5*m_e*(target2-m_e/(mass+2*m_e)*(delta*delta).sum(1))
            ion = np.where(excess>0.,ion,0.)
        ground = p.bath[cell,20+p.fluids.indices[j][0]]/p.grid.volume[cell] if p.feedback and p.edges else n
        factor = speed if atoms else 1.
        rates.append((ion*ground*factor,up*factor,down*factor,el*n*factor,gap,xs[10]*e))
    total = sum(a+b+d+t for a,b,d,t,_,_ in rates)
    hit = active&(rand(1)<-np.expm1(-h*total*(1. if atoms else speed)))
    draw = rand(2)*total
    kind = np.zeros(len(idx),int)
    event = np.zeros(len(idx),int)
    loss = np.zeros_like(energy)
    ticket = np.zeros_like(energy)
    for j,(ion,up,down,el,gap,I) in enumerate(rates):
        choose = hit&(draw<ion+up+down+el)
        kind[choose] = j
        event[choose] = np.select((draw<ion,draw<ion+up,draw<ion+up+down),(1,2,3),4)[choose]
        loss[choose] = np.where(event[choose]==1,I,gap)
        ticket[choose] = (draw-ion-np.where(event==3,up,0.))[choose]
        hit &= ~choose
        draw -= ion+up+down+el
    if atoms:
        rel = p.data[idx,3:6]-np.asarray(atoms)[kind,np.arange(len(idx))]
        speed = np.linalg.norm(rel,axis=1)
        energy = .5*m_e*speed**2
        ticket /= np.maximum(speed,1.e-100)
    linked = (kind==0)&(event>=2)&(event<=3)&bool(p.line)
    # Reserve only the population present at the beginning of this gas interval.
    for row in np.flatnonzero(linked):
        v = p.bath[cell[row]]
        k = event[row]-2
        amount = p.data[idx[row],15]
        if v[k+2]+amount<=v[k]:
            v[k+2] += amount
        else:
            v[11] += 1
            event[row] = 0
    if p.edges:
        linked = (event==2)|(event==3)
        N = len(p.fluids.levels)
        for row in np.flatnonzero(linked):
            v = p.bath[cell[row]]
            d = event[row]-2
            amount = p.data[idx[row],15]
            for i,(j,l,u,delta,forward,reverse,_) in enumerate(p.edges):
                if j!=kind[row] or (not d and energy[row]<=delta*(1.+m_e/p.masses[j] if finite else 1.)):
                    continue
                source = u if d else l
                scale = 1./(p.grid.volume[cell[row]]*max(energy[row],1.e-60))
                ticket[row] -= v[20+source]*(reverse if d else forward)*scale
                if ticket[row]<0:
                    if v[20+N+source]+amount<=v[20+source]:
                        v[20+N+source] += amount
                        v[20+2*N+2*i+d] += amount
                        loss[row] = delta
                        if transition is not None:
                            transition[row] = i+1
                    else:
                        v[11] += 1
                        event[row] = 0
                    break
            else:
                event[row] = 0
    np.add.at(p.bath,(cell[event>0],4+kind[event>0]),1.)
    return kind,event,loss,linked


def heavy(p,ids,h,rand):
    """Ion projectile with isotropic scattering in the COM frame."""
    from electron_pic import locate
    a = p.data
    cell = locate(p.grid,a[ids,8:11])
    v = a[ids,11:14].copy()
    speed = np.linalg.norm(v,axis=1)
    mi = p.mi[ids]
    atoms = targets(p,cell,rand,60) if p.moving else None
    rates = []
    charge = np.zeros_like(speed)
    for j,(_,n,_,_,cx,elastic,inelastic,gap) in enumerate(p.targets):
        if p.fluids:
            n = p.bath[cell,16+j]
        mu = mi*p.masses[j]/(mi+p.masses[j])
        rel = np.linalg.norm(v-atoms[j],axis=1) if atoms else speed
        factor = rel if atoms else 1.
        rates.append((n*elastic*factor,n*inelastic*(.5*mu*rel**2>gap)*factor,gap,mu,rel))
        charge += n*cx*factor*((p.kind[ids]==j) if p.s.get('neutral_gases') else 1.)
    total = charge+sum(el+ine for el,ine,_,_,_ in rates)
    draw = rand(35)*total
    hit = rand(5)<-np.expm1(-h*total*(1. if atoms else speed))
    cx = hit&(draw<charge)
    recipient = p.kind[ids].copy()
    a[ids[cx],11:14] = np.asarray(atoms)[recipient[cx],np.flatnonzero(cx)] if atoms else 0.
    p.events[1] += cx.sum()
    draw -= charge
    hit &= ~cx
    z,phi = 2*rand(36)-1,2*np.pi*rand(37)
    r = np.sqrt(1-z*z)
    axis = np.column_stack((r*np.cos(phi),r*np.sin(phi),z))
    for j,(el,ine,gap,mu,rel) in enumerate(rates):
        use = hit&(draw<el+ine)
        if use.any():
            recipient[use] = j
            loss = gap*(draw>=el)[use]
            speed2 = np.maximum(0.,rel[use]**2-2*loss/mu[use])
            ma,mb = mi[use,None],p.masses[j]
            target = atoms[j][use] if atoms else 0.
            a[ids[use],11:14] = (ma*v[use]+mb*(target+axis[use]*np.sqrt(speed2[:,None])))/(ma+mb)
            np.add.at(p.bath,(cell[use],8+(loss>0).astype(int)),1.)
            np.add.at(p.bath[:,10],cell[use],loss*a[ids[use],7])
        hit &= ~use
        draw -= el+ine
    loss = .5*mi*a[ids,7]*((v*v).sum(axis=1)-(a[ids,11:14]**2).sum(axis=1))
    if p.feedback:
        for j in range(len(p.targets)):
            use = recipient==j
            pool = p.fluids.pool(j)
            np.add.at(pool[:,3:6],cell[use],(mi[use]*a[ids[use],7])[:,None]*(v[use]-a[ids[use],11:14]))
            np.add.at(pool[:,10],cell[use],loss[use])
        return
    p.ledger[4] += loss.sum()
    if p.s.get('pic_heat'):
        np.add.at(p.release,cell,loss)


class BathTemperatures:
    """Maxwellian homogeneous neutral background. Densities in m^-3, SI volumes."""
    def __init__(self,rows,masses,volume):
        from scipy.constants import k
        self.masses = masses
        self.n = np.array([row[0] for row in rows])
        self.volume = volume
        self.capacity = 1.5*k*volume*self.n
        self.temp,self.elastic,self.inelastic,self.gap = np.array(
            [row[10:] if len(row)>10 else [300.,0.,0.,1.] for row in rows]).T
        self.restart()

    def restart(self):
        self.initial = self.temp.copy()
        self.internal = self.hits = self.excited = 0.
        self.limited = False

    def step(self,h):
        from scipy.constants import k
        for i in range(len(self.n)):
            for j in range(i):
                if not self.n[i]*self.n[j]:
                    continue
                a,b = self.masses[i],self.masses[j]
                u,v = self.capacity[i],self.capacity[j]
                mu = a*b/(a+b)
                theta = k*mu*(self.temp[i]/a+self.temp[j]/b)
                if theta<=0:
                    continue
                path = self.volume*h*self.n[i]*self.n[j]*np.sqrt(8*theta/(np.pi*mu))
                count = path*np.sqrt(self.elastic[i]*self.elastic[j])
                rate = count*4*k*mu/(a+b)*(1/u+1/v)
                exchanged = (self.temp[i]-self.temp[j])*(-np.expm1(-rate))/(1/u+1/v)
                self.temp[i] -= exchanged/u
                self.temp[j] += exchanged/v
                self.hits += count
                gap = .5*e*(self.gap[i]+self.gap[j])
                x = min(gap/theta,745.)
                events = path*np.sqrt(self.inelastic[i]*self.inelastic[j])*(1+x)*np.exp(-x)
                available = min(u*self.temp[i]*(a+b)/b,v*self.temp[j]*(a+b)/a)
                loss = max(0.,min(events*gap,available))
                if loss<events*gap:
                    self.limited = True
                self.temp[i] = max(0.,self.temp[i]-loss*b/(a+b)/u)
                self.temp[j] = max(0.,self.temp[j]-loss*a/(a+b)/v)
                self.excited += loss/gap
                self.internal += loss

    def summary(self):
        return dict(initial_K=self.initial.tolist(),final_K=self.temp.tolist(),
                    elastic=self.hits,excited=self.excited,limited=self.limited,
                    thermal_change_J=self.capacity@(self.temp-self.initial),internal_J=self.internal)
