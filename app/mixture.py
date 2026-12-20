"""Ion loading, detailed balance, degenerate scattering and a PIC energy audit."""
import numpy as np
from scipy.constants import e,atomic_mass,k,m_e,hbar,epsilon_0


def validate(s):
    import re
    mix = s.get('species',[])
    if not isinstance(mix,list) or len(mix)>4:
        raise ValueError('Допускается до четырёх сортов ионов.')
    names = set()
    for row in mix:
        if (not isinstance(row,list) or len(row) not in (4,10) or not isinstance(row[0],str)
            or not re.fullmatch(r'[\w.+-]{1,20}',row[0]) or row[0] in names
            or any(type(x) not in (int,float) for x in row[1:])
            or not 1<=row[1]<=300 or not 1e-8<=row[2]<=1e8
            or any(not .001<=x<=1e6 for x in row[4::2])
            or any(not 0<=x<=1e-14 for x in row[5::2])
            or type(row[3])!=int or not 1<=row[3]<=s.get('z_max',1)):
            raise ValueError('Проверьте имя сорта, массу, пропорцию и начальный заряд.')
        names.add(row[0])
    if mix and (not s.get('ions') or type(s.get('ppc',8))!=int or s.get('ppc',8)<2*len(mix)):
        raise ValueError('Для смеси включите ионы и задайте хотя бы пару частиц на сорт.')
    for flag in ('dense_pairs','face_ampere','energy_projection'):
        if type(s.get(flag,False))!=bool or (s.get(flag) and not s.get('pic')):
            raise ValueError('Для расширенной кинетики включите PIC.')
    if s.get('energy_projection') and not s.get('face_ampere'):
        raise ValueError('Для энергетической проекции включите гранный закон Ампера.')
    if s.get('face_ampere') and s.get('gauss_steps'):
        raise ValueError('Для гранного закона Ампера задайте 0 коррекций Гаусса.')
    if s.get('dense_pairs') and not s.get('coulomb'):
        raise ValueError('Экранирование требует кулоновских пар.')
    for key,lo,hi in [('excited_fraction',0,1),('g_ratio',1e-6,1e6),('opal_eV',0,1e5)]:
        v = s.get(key,lo)
        if type(v) not in (float,int) or not lo<=v<=hi:
            raise ValueError('Проверьте параметр '+key)
    if s.get('excited_fraction') and 'excitation' not in s.get('lxcat',{}):
        raise ValueError('Для девозбуждения выберите таблицу возбуждения.')
    if s.get('opal_eV') and not s.get('mcc'):
        raise ValueError('Для спектра вторичных электронов включите PIC-MCC.')


def load(p,init):
    # Each species gets velocity pairs. Neutral impact products belong to species 0.
    s = p.s
    rows = s.get('species') or [['ion',s.get('ion_u',40.),1.,1]]
    p.labels = [x[0] for x in rows]
    p.ladder = np.zeros((4,3,2))
    for i,row in enumerate(rows):
        if len(row)==10:
            p.ladder[i] = np.asarray(row[4:]).reshape(3,2)
    mass,ratio,z = np.array([x[1:4] for x in rows]).T
    p.masses = mass*atomic_mass
    p.ppc = s.get('ppc',8)
    p.kind = np.zeros(len(p.data),dtype=int)
    p.kind[:p.n] = np.arange(p.n)//2% (p.ppc//2) % len(rows)
    ids = p.kind[:p.n]
    a = p.data[:p.n]
    if s.get('species'):
        count = np.bincount(ids[:p.ppc])
        a[:,14] = z[ids]
        a[:,7] = init.w*p.ppc*ratio[ids]/((ratio@z)*count[ids])
        a[:,15] = a[:,7]*a[:,14]
        # Opposite electron velocities with identical weights within each pair.
        v = init.v.reshape(-1,p.ppc,3)[:,:p.ppc//2].reshape(-1,3)
        a[::2,3:6],a[1::2,3:6] = v,-v
    p.mi = p.masses[p.kind]
    p.ledger = np.zeros(11)  # stats[15:24], ion-stage energy, deexcitation
    p.fraction = s.get('excited_fraction',0.)
    p.ratio = s.get('g_ratio',1.)
    p.opal = s.get('opal_eV',0.)*e


def screen(ne,T,mu,speed,Z):
    # Static interpolation between Debye and zero-T Thomas-Fermi lengths.
    ef = hbar**2*(3*np.pi**2*ne)**(2/3)/(2*m_e)
    theta = np.hypot(k*max(1.,T),2*ef/3)
    bmax2 = epsilon_0*theta/(np.maximum(ne,1.)*e**2)
    bmin = np.maximum(Z*e**2/(4*np.pi*epsilon_0*mu*speed**2),hbar/(2*mu*speed))
    return .5*np.log1p(bmax2/bmin**2),ef


def audit(w):
    p = w.pic
    if not p:
        return {}
    super_count,work,neutral,excite,capture,escape,secondary,blocked,bias,stage,gain = p.ledger-w.origin
    kinetic = p.ki+p.ke
    routed = w.heat+w.target_J+w.unused_J+w.surface.sum()
    side = escape-w.wall_in
    # Outgoing kinetic energy and heat must reach the receiver exactly once.
    unheated = 0. if w.opt.get('pic_heat') else capture+excite+gain
    transfer = p.fluids.exchange_J if getattr(p,'feedback',False) else 0.
    sinks = transfer+neutral+stage+routed+side+unheated-gain+w.cr_J+w.pml_J
    if getattr(p,'feedback',False):
        sinks -= p.fluids.photo_energy.sum()
    # Work on particles is measured at Boris, independently of field kicks.
    exchange = work-bias+w.work-w.dust_work
    numerical = (w.wave_loss+w.removed-w.pml_J) if w.stokes else 0.
    physical = (w.start+w.initial_kinetic+bias+w.dust_work-w.energy()-kinetic
                -sinks-w.wave_loss-w.removed+numerical+w.pml_J)
    residual = physical+exchange+w.correction+w.projected-numerical
    scale = max(1e-200,w.start+w.initial_kinetic+abs(bias)+abs(exchange)+abs(w.correction)+abs(excite))
    return dict(neutral_exchange_J=transfer,cr_J=w.cr_J,pml_J=w.pml_J,superelastic=int(super_count),boris_J=work,ionization_J=neutral+stage,
                excitation_J=excite,capture_cx_J=capture,escape_J=escape,secondary_J=secondary,
                blocked=int(blocked),bias_J=bias,initial_kinetic_J=w.initial_kinetic,
                dust_J=w.dust_work,projected_J=w.projected,projected_abs_J=w.projected_abs,
                max_projection=w.max_projection,exchange_J=exchange,physical_J=physical,residual_J=residual,relative=abs(residual)/scale,
                deexcitation_J=gain,boundary_J=side,unheated_J=unheated,
                gas_J=w.heat,target_J=w.target_J,unused_J=w.unused_J,
                routing_error_J=excite+gain+capture+w.wall_in-routed-unheated,pending_J=w.surface.sum())


def project(w):
    """Conservative global projection at gas synchronizations, at fixed electron momentum."""
    if not w.stokes or not w.opt.get('energy_projection'):
        return
    p = w.pic
    # Compensate only measured field/particle mismatch and discretization changes.
    # Do not use the energy residual itself, so the audit can detect missing channels.
    gap = p.ledger-w.origin
    requested = w.wave_loss+w.removed-w.pml_J-(gap[1]-gap[8]+w.work-w.dust_work)-w.projected
    if requested==0. or abs(requested)<1e-15*p.ke:
        return
    if p.gpu:
        from kinetic_gpu import electron_moments
        mass,px,py,pz = electron_moments(p)
        mean = np.array([px,py,pz])/max(mass,1e-200)
    else:
        a = p.data
        mw = m_e*a[:,6]*a[:,15]
        mass = mw.sum()
        mean = (mw@a[:,3:6])/max(mass,1e-200)
    thermal = p.ke-.5*mass*(mean@mean)
    if thermal<=0 or abs(requested)>.05*thermal:
        raise ValueError('Поправка энергии PIC превышает 5% тепловой энергии электронов или нет теплового резерва. Уточните сетку, увеличьте число частиц или отключите проекцию для диагностики.')
    factor = np.sqrt(1.+requested/thermal)
    before = p.ke
    if p.gpu:
        from kinetic_gpu import rescale
        rescale(p,mean,factor)
    else:
        live = mw>0
        a[live,3:6] = mean+(a[live,3:6]-mean)*factor
        if np.any(np.linalg.norm(a[live,3:6],axis=1)>.3*299792458.):
            raise ValueError('После проекции PIC скорость выше 0,3c.')
        p.ke = .5*mw@(a[:,3:6]**2).sum(axis=1)
    w.projected += p.ke-before
    w.projected_abs += abs(p.ke-before)
    w.max_projection = max(w.max_projection,abs(requested)/thermal)
