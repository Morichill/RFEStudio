// The Floquet port carries unit normal power. A two-port receiver looking at
// the incident polarization samples only the co-polarized specular beam.
import {c0} from './spectralUnits.js'

const power=([x,y])=>x*x+y*y
const scale=(a,angle)=>{
 const cos=Math.cos(angle),sin=Math.sin(angle)
 return [a[0]*cos-a[1]*sin,a[0]*sin+a[1]*cos]
}
const pair=v=>Array.isArray(v)&&v.length===2&&v.every(x=>Number.isFinite(x)&&Math.abs(x)<1e10)
const sameFrequency=(x,y)=>Math.abs(x-y)<=1e-10*Math.max(x,y)
const finite=x=>Number.isFinite(x)&&Math.abs(x)<1e10
const phaseFloor=1e-12

// Project files are user-controlled. Only use numeric cells and enumerated
// fields from a saved comparison. No measured file is saved by this module.
export function validReference(ref){
 if(ref?.version!==1||!['RCWA','Meep'].includes(ref.solver)||!['s','p'].includes(ref.pol)
    ||![ref.theta,ref.phi,ref.px,ref.py,ref.dx].every(finite)||ref.theta<0||ref.theta>75
    ||Math.min(ref.px,ref.py,ref.dx)<=0||!pair(ref.planes)||ref.planes[1]<=ref.planes[0]
    ||!Number.isInteger(ref.harmonics)||ref.harmonics<0||ref.harmonics>1849
    ||!Array.isArray(ref.points)||!ref.points.length||ref.points.length>128)return false
 return ref.points.every((p,i)=>p&&pair(p.r)&&pair(p.t)&&Number.isFinite(p.nm)&&p.nm>=1e-6&&p.nm<=1e10
  &&(!i||ref.points[i-1].nm>p.nm)&&[p.R,p.T,p.A,p.cross,p.diffracted].every(finite)
  &&p.cross>=0&&p.diffracted>=0)
}

export function makeReference(c,analysis,selected){
 const {theta,phi}=selected.row
 const points=[]
 const [r,t]=selected.planes_nm
 for(const {row,orders,planes_nm} of analysis.spectra){
  if(row.theta!==theta||row.phi!==phi)continue
  if(planes_nm[0]!==r||planes_nm[1]!==t)throw Error('В срезе меняются плоскости отсчёта.')
  const zero=orders.find(o=>o[0]===0&&o[1]===0)
  if(!zero)throw Error('В спектре нет нулевого порядка.')
  const co=c.pol==='s'?6:8,orth=c.pol==='s'?8:6
  const diffracted=orders.reduce((sum,o)=>o===zero?sum:sum+o[4]+o[5],0)
  const cross=power(zero.slice(orth,orth+2))+power(zero.slice(orth+4,orth+6))
  points.push({nm:row.wavelength,r:zero.slice(co,co+2),t:zero.slice(co+4,co+6),
   R:row.R,T:row.T,A:row.A,cross,diffracted})
 }
 points.sort((a,b)=>b.nm-a.nm)
 if(points.some((p,i)=>i&&sameFrequency(p.nm,points[i-1].nm)))
  throw Error('В выбранном срезе есть повторяющиеся длины волн. Проверьте сетку и оси серии.')
 const ref={version:1,solver:analysis.harmonics?'RCWA':'Meep',harmonics:analysis.harmonics||0,
  px:c.px,py:c.py,dx:analysis.yee?.step_nm??c.dx,theta,phi,pol:c.pol,planes:[r,t],points}
 if(!validReference(ref))throw Error('Проверьте сетку и комплексные амплитуды расчёта.')
 return ref
}

// Return the two neighbours on the measured frequency grid in O(log N).
// The Touchstone parser already guarantees strictly ascending frequencies.
function bracket(rows,f,allowInterpolation,limit){
 let l=0,h=rows.length
 while(l<h){
  const m=(l+h)>>>1
  if(rows[m][0]<f)l=m+1
  else h=m
 }
 const left=rows[l-1],right=rows[l]
 const exact=[left,right].filter(row=>row&&sameFrequency(row[0],f))
 if(exact.length>1)return {status:'ambiguous'}
 if(exact.length)return {status:'exact',lo:exact[0],hi:exact[0],w:0}
 if(!left||!right)return {status:'outside'}
 if(!allowInterpolation)return {status:'off_grid'}
 if((right[0]-left[0])/f>limit)return {status:'gap'}
 return {status:'interpolated',lo:left,hi:right,w:(f-left[0])/(right[0]-left[0])}
}

function residual(model,measured){
 const re=model[0]-measured[0],im=model[1]-measured[1]
 const [x,y]=model,[u,v]=measured
 const phase=Math.min(Math.hypot(x,y),Math.hypot(u,v))<=phaseFloor?null:
  Math.atan2(y*u-x*v,x*u+y*v)*180/Math.PI
 return {model,measured,re,im,norm:Math.hypot(re,im),phase,
  calcPower:power(model),filePower:power(measured),deltaPP:100*(power(model)-power(measured))}
}

export function compareMeasurement(ref,file,options={}){
 if(!validReference(ref))throw Error('Нужен корректный срез Флоке из 3D CAD.')
 if(![1,2].includes(file?.ports)||!file.rows?.length)throw Error('Нет данных Touchstone.')
 const {convention='vna',through='ports',interpolate=false,gapPercent=2}=options
 if(!['vna','solver'].includes(convention)||!['ports','air'].includes(through)
    ||(interpolate&&!(Number.isFinite(gapPercent)&&gapPercent>0&&gapPercent<=100)))
  throw Error('Проверьте соглашение о фазе и допустимый интервал между частотами (0–100 %).')
 const two=file.ports===2
 const path=(ref.planes[1]-ref.planes[0])*1e-9*Math.cos(ref.theta*Math.PI/180)
 const indices=['S11_re','S11_im','S21_re','S21_im'].slice(0,two?4:2).map(k=>file.columns.indexOf(k))
 if(indices.includes(-1))throw Error('В файле нет нужных каналов S.')
 function coefficient(row,offset){
  const x=row[indices[offset]],y=row[indices[offset+1]]
  if(!Number.isFinite(x)||!Number.isFinite(y))throw Error('Некорректная комплексная амплитуда в файле.')
  const z=[x,convention==='vna'?-y:y]
  return offset===2&&through==='ports'?scale(z,-2*Math.PI*row[0]*path/c0):z
 }
 const points=ref.points.map(p=>{
  const f=c0*1e9/p.nm
  const {status,lo,hi,w}=bracket(file.rows,f,interpolate,gapPercent/100)
  if(!lo)return {p,f,status}
  // Remove the known linear air-path phase at each sample before interpolation.
  function sample(offset){
   const a=coefficient(lo,offset)
   if(lo===hi)return a
   const b=coefficient(hi,offset)
   return a.map((v,i)=>v+(b[i]-v)*w)
  }
  const r=residual(p.r,sample(0)),t=two?residual(p.t,sample(2)):null
  const calcBalance=two?1-r.calcPower-t.calcPower:null
  const fileBalance=two?1-r.filePower-t.filePower:null
  return {p,f,status,lowHz:lo[0],highHz:hi[0],r,t,calcBalance,fileBalance,
   balancePP:two?100*(calcBalance-fileBalance):null}
 })
 const matched=points.filter(m=>m.r)
 function stats(channel){
  if(!matched.length||!matched[0][channel])return null
  let worst=matched[0],sum=0
  for(const sample of matched){
   const v=sample[channel].norm
   sum+=v*v
   if(v>worst[channel].norm)worst=sample
  }
  return {rms:Math.sqrt(sum/matched.length),max:worst[channel].norm,hz:worst.f}
 }
 const counts={}
 for(const {status} of points)counts[status]=(counts[status]||0)+1
 return {points,counts,matched:matched.length,r:stats('r'),t:stats('t'),
  convention,through,interpolate,gapPercent,two}
}

export function measurementCSV(ref,file,report){
 const channelHeaders=key=>['model_re','model_im','file_re','file_im','abs_delta','phase_delta_deg',
  'model_power','file_power','delta_pp'].map(v=>key+'_'+v)
 const header=['frequency_hz','wavelength_nm','theta_deg','phi_deg','incident_pol','plane_r_nm','plane_t_nm',
  'solver','harmonics','step_nm','period_x_nm','period_y_nm','file_sign','file_through',
  'Z1_ohm','Z2_ohm','match','low_hz','high_hz',...channelHeaders('r00'),...channelHeaders('t00'),
  'model_R','model_T','model_A','model_cross00','model_other_orders','model_port_residual',
  'file_port_residual','delta_port_residual_pp']
 const channel=(a,model)=>[...model,...(a?.measured??[null,null]),a?.norm,a?.phase,power(model),a?.filePower,a?.deltaPP]
 const rows=report.points.map(({f,p,r,t,lowHz,highHz,status,calcBalance,fileBalance,balancePP})=>[
  f,p.nm,ref.theta,ref.phi,ref.pol,...ref.planes,ref.solver,ref.harmonics,ref.dx,ref.px,ref.py,
  report.convention,report.two?report.through:null,file.z0_ohm[0],file.z0_ohm[1],status,lowHz,highHz,
  ...channel(r,p.r),...channel(t,p.t),p.R,p.T,p.A,p.cross,p.diffracted,calcBalance,fileBalance,balancePP])
 return {header,rows}
}
