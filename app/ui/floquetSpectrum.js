// The two solvers share floquet.ORDER_COLUMNS. Keep the port and incident
// conditions in the matching key: equal (m,n) alone does not fix a phase.
import {rephase} from './floquetPhase.js'
export const channels = {Rs:6, Rp:8, Ts:10, Tp:12}
export const axes = {wavelength:'λ, нм', theta:'θ, °', phi:'φ, °'}
export const orderKey = order => order[0]+','+order[1]
// Meep stores a port in micrometres relative to the centre of its domain.
// Ignore conversion roundoff, while rejecting physically shifted monitors.
const close = (x,y) => Math.abs(x-y)<=64*Number.EPSILON*Math.max(1,Math.abs(x),Math.abs(y))
const sameBeam = (s,t) => Object.keys(axes).every(k=>close(s.row[k],t.row[k]))
const samePlanes = (s,t) => s.planes_nm.every((z,i)=>close(z,t.planes_nm[i]))

export function section(spectra,base,axis,fixedK=false){
 if(fixedK&&axis==='wavelength'){
  return spectra.filter(s=>s.row.case===base.row.case).sort((a,b)=>a.row.wavelength-b.row.wavelength)
 }
 const fixed=Object.keys(axes).filter(k=>k!==axis)
 return spectra.filter(s=>fixed.every(k=>s.row[k]===base.row[k]))
  .sort((a,b)=>a.row[axis]-b.row[axis])
}

export function orderAt(point,key){
 return point?.orders.find(r=>orderKey(r)===key)
}

export function signal(order,channel){
 if(!order)return null
 const i=channels[channel],re=order[i],im=order[i+1]
 const magnitude=Math.hypot(re,im)
 return {re,im,magnitude,phase:magnitude>1e-12?Math.atan2(im,re)*180/Math.PI:null}
}

export function difference(order,reference,channel){
 if(!order||!reference)return null
 const i=channels[channel],re=order[i]-reference[i],im=order[i+1]-reference[i+1]
 return {re,im,magnitude:Math.hypot(re,im)}
}

export function trace(points,axis,view,key,channel,matches){
 const samples=points.map(point=>{
  const {row}=point,match=matches.get(point)
  const order=orderAt(point,key)
  const s=signal(order,channel)
  const d=difference(order,orderAt(match?.ref,key),channel)
  switch(view){
   case 'total':return [row.R,row.T,row.A]
   case 'order':return [order?.[4],order?.[5]]
   case 'complex':return [s?.re,s?.im]
   case 'amplitude':return [s?.magnitude]
   case 'phase':return [s?.phase]
   case 'balance':return [match?.delta.R,match?.delta.T,match?.delta.A]
   case 'difference':return [d?.re,d?.im,d?.magnitude]
  }
 })
 const names={
  total:['R','T','A'],order:['Rₘₙ','Tₘₙ'],complex:['Re '+channel,'Im '+channel],
  amplitude:['|'+channel+'|'],phase:['arg '+channel+' (°)'],
  balance:['ΔR (п.п.)','ΔT (п.п.)','ΔA (п.п.)'],
  difference:['Re Δ'+channel,'Im Δ'+channel,'|Δ'+channel+'|']
 }[view]
 return {names,percent:view==='total',rows:samples.map((values,i)=>
  [points[i].row[axis],...values.map(v=>v??null)])}
}

function comparePoint(point,ref){
 const delta={}
 for(const k of ['R','T','A'])delta[k]=(point.row[k]-ref.row[k])*100
 const byOrder=new Map(ref.orders.map(r=>[orderKey(r),r]))
 let worst=null,shared=0
 for(const order of point.orders){
  const key=orderKey(order),other=byOrder.get(key)
  if(!other)continue
  shared++
  for(const channel in channels){
   const d=difference(order,other,channel)
   if(!worst||d.magnitude>worst.magnitude)worst={...d,key,channel}
  }
 }
 return {ref,delta,worst,shared,complete:shared===point.orders.length&&shared===ref.orders.length}
}

// Only retain the spectra. Field maps, CAD objects and loss grids must be
// collectible when a second job starts. Solver result arrays are read-only.
export function snapshot(c,a){
 const step=a.yee?.step_nm??c.dx
 const label=a.harmonics?'RCWA · '+a.harmonics+' гарм.':'Meep · '+step+' нм'
 return {px:c.px,py:c.py,pol:c.pol,depth:c.depth,step,
  solver:a.harmonics?'RCWA':'Meep',label,spectra:a.spectra}
}

export function compare(current,ref,align=false){
 const matches=new Map()
 if(!ref)return {matches}
 if(current.pol!==ref.pol)return {matches,reason:'Различается поляризация источника.'}
 if(current.px!==ref.px||current.py!==ref.py)return {matches,reason:'Различаются периоды ячейки.'}
 let maxA=null,maxS=null,incomplete=0,shifted=0,failed=0
 for(const point of current.spectra){
  // At most 128 points per run. Do not select an arbitrary duplicate.
  const beam=ref.spectra.filter(other=>sameBeam(point,other))
  const exact=beam.filter(other=>samePlanes(point,other))
  const candidates=align&&!exact.length?beam:exact
  if(candidates.length!==1)continue
  let base=candidates[0]
  if(!exact.length){
   try{base=rephase(base,point.planes_nm,ref);shifted++}
   catch{failed++;continue}
  }
  const match=comparePoint(point,base)
  matches.set(point,match)
  if(!match.complete)incomplete++
  if(!maxA||Math.abs(match.delta.A)>Math.abs(maxA.delta))maxA={point,delta:match.delta.A}
  if(match.worst&&(!maxS||match.worst.magnitude>maxS.magnitude))maxS={point,...match.worst}
 }
 return {matches,maxA,maxS,incomplete,shifted,failed,
  reason:matches.size?'':failed?'Часть плоскостей или порядков не допускает переноса в воздухе.':'Нет однозначных совпадений по λ, θ, φ и плоскостям R/T.'}
}

export function comparisonRows(current,ref,matches){
 const header=['lambda_nm','theta_deg','phi_deg','incident_pol','period_x_nm','period_y_nm',
  'R_plane_nm','T_plane_nm','current','reference','A_current','A_reference','delta_R_pp','delta_T_pp',
  'delta_A_pp','same_orders','m','n','channel','Re','Im','ref_Re','ref_Im','delta_Re','delta_Im','abs_delta',
  'reference_original_R_plane_nm','reference_original_T_plane_nm','phase_transport']
 const rows=[]
 for(const [point,match] of matches){
  const {row,planes_nm}=point
  const base=[row.wavelength,row.theta,row.phi,current.pol,current.px,current.py,...planes_nm,
   current.label,ref.label,row.A,match.ref.row.A,match.delta.R,match.delta.T,match.delta.A,+match.complete]
  const index=new Map(match.ref.orders.map(r=>[orderKey(r),r]))
  for(const order of point.orders){
   const other=index.get(orderKey(order))
   if(!other)continue
   for(const [channel,i] of Object.entries(channels)){
    const d=difference(order,other,channel)
    rows.push([...base,order[0],order[1],channel,order[i],order[i+1],other[i],other[i+1],d.re,d.im,d.magnitude,
     ...(match.ref.original_planes_nm??match.ref.planes_nm),match.ref.phase_method??'none'])
   }
  }
 }
 return {header,rows}
}
