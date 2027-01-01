import {axes,orderKey,section} from './floquetSpectrum.js'
import {fromWavelength,units} from './spectralUnits.js'

// Open-order power amplitudes. Inputs are in the incident s,p basis,
// outputs in the local s,p basis of the corresponding outgoing beam.
const rad=Math.PI/180

// null denotes the incoherent equal mixture, never a zero field.
export function jonesSource(s,p,phase){
 if(![s,p,phase].every(Number.isFinite)||s<0||p<0||Math.abs(phase)>360)
  throw new RangeError('Задайте неотрицательные амплитуды и фазу от −360° до 360°.')
 const scale=Math.max(s,p)
 if(!scale)throw new RangeError('Хотя бы одна амплитуда должна быть больше нуля.')
 const norm=Math.hypot(s/scale,p/scale)
 return {s:s/scale/norm,p:p/scale/norm,phase:s&&p?phase:0}
}

function stokes(x,y,u,v){
 const s=x*x+y*y,p=u*u+v*v
 return [s+p,s-p,2*(x*u+y*v),2*(x*v-y*u)]
}

function beam(row,i,incident){
 const [a,b,c,d,e,f,g,h]=row.slice(i,i+8)
 if(incident===null){
  const left=stokes(a,b,e,f),right=stokes(c,d,g,h)
  return left.map((v,k)=>(v+right[k])/2)
 }
 const [s,x,y]=incident
 return stokes(a*s+c*x-d*y,b*s+d*x+c*y,e*s+g*x-h*y,f*s+h*x+g*y)
}

export function jonesResponse(sample,source){
 const incident=source===null?null:[source.s,source.p*Math.cos(source.phase*rad),source.p*Math.sin(source.phase*rad)]
 let R=0,T=0,a=0,d=0,re=0,im=0
 const orders=sample.jones.map(row=>{
  const r=beam(row,2,incident),t=beam(row,10,incident)
  R+=r[0]
  T+=t[0]
  // H = sum J†J across both sides and all open orders.
  for(let i=2;i<18;i+=4){
   const x=row[i],y=row[i+1],u=row[i+2],v=row[i+3]
   a+=x*x+y*y
   d+=u*u+v*v
   re+=x*u+y*v
   im+=x*v-y*u
  }
  return {row,r,t}
 })
 const mean=(a+d)/2,diff=(a-d)/2,z=Math.hypot(re,im),gap=Math.hypot(diff,z)
 // The most absorbing polarization minimizes H. Avoid cancellation near s or p.
 const phase=z?Math.atan2(im,-re)/rad:0
 const best=gap<1e-12?null:diff>=0?jonesSource(z,gap+diff,phase):jonesSource(gap-diff,z,phase)
 return {R,T,A:1-R-T,min:1-mean-gap,max:1-mean+gap,best,orders}
}

const powerColumns=['case','lambda_nm','theta_in_deg','phi_in_deg','R_plane_nm','T_plane_nm',
 'input','abs_s','abs_p','p_minus_s_deg','R_total','T_total','A_total',
 'A_min','A_max','best_abs_s','best_abs_p','best_p_minus_s_deg']

function powerRow({row,planes_nm},source,{R,T,A,min,max,best}){
 return [row.case,row.wavelength,row.theta,row.phi,...planes_nm,
  source?'coherent':'unpolarized',source?.s,source?.p,source?.phase,R,T,A,min,max,best?.s,best?.p,best?.phase]
}

export function* jonesRows(analysis,source){
 yield [...powerColumns,'theta_out_deg','phi_out_deg',...analysis.jones_columns,'R_I','R_Q','R_U','R_V','T_I','T_Q','T_U','T_V']
 for(const sample of analysis.spectra){
  const result=jonesResponse(sample,source)
  const base=powerRow(sample,source,result)
  // The solver emits the same set of open orders in both arrays in lockstep.
  for(const [i,order] of result.orders.entries()){
   const direction=sample.orders[i]
   yield [...base,direction[2],direction[3],...order.row,...order.r,...order.t]
  }
 }
}

export function jonesCurve(analysis,sample,source,axis,unit,fixed){
 const spectral=axis==='wavelength'
 const label=spectral?(unit==='nm'||unit==='um'?'λ':unit==='cm'?'1/λ':'f')+', '+units[unit]:axes[axis]
 const column=spectral?'x_'+(unit==='cm'?'cm_inverse':unit):'x_'+axis+'_deg'
 const points=section(analysis.spectra,sample,axis,fixed).map(s=>{
  const x=spectral?fromWavelength(s.row.wavelength,unit):s.row[axis]
  const {R,T,A,min,max,best}=jonesResponse(s,source)
  return {x,sample:s,R,T,A,min,max,best}
 })
 if(points[0].x>points.at(-1).x)points.reverse()
 return {label,column,source,points}
}

export function* jonesLimitRows({column,source,points}){
 yield [column,...powerColumns]
 for(const point of points)yield [point.x,...powerRow(point.sample,source,point)]
}

async function exportCSV(name,rows){
 const {download}=await import('./common.js')
 const chunks=['\uFEFF']
 let block=''
 for(const row of rows){
  block+=row.join(';')+'\r\n'
  if(block.length>65536){chunks.push(block);block=''}
 }
 chunks.push(block)
 download(name+'.csv',new Blob(chunks),'text/csv;charset=utf-8')
}

const presets=new Map([
 ['s',['s',1,0,0]],['p',['p',0,1,0]],
 ['plus',['Линейная +45°',1,1,0]],['minus',['Линейная −45°',1,1,180]],
 ['cw',['Круговая +90°',1,1,90]],['ccw',['Круговая −90°',1,1,-90]],
 ['mixed',['Неполяризованный свет']],['custom',['Вручную']]
])

export function jonesPanel(){
 return `<details id="labJonesPanel" open>
 <summary>Поляризация · матрицы Джонса</summary>
 <div class="jn-tools">
  <label>Падающий свет<select id="jonesPreset">${[...presets].map(([key,[name]])=>`<option value="${key}">${name}</option>`).join('')}</select></label>
  <label>Амплитуда s<input id="jonesS" type="number" step="any" min="0"></label>
  <label>Амплитуда p<input id="jonesP" type="number" step="any" min="0"></label>
  <label>Фаза p − s, °<input id="jonesPhase" type="number" step="any" min="-360" max="360"></label>
  <button type="button" id="jonesBest" title="Подобрать входную поляризацию для максимума поглощения в выбранной точке">Максимум A</button>
  <button type="button" id="jonesCSV" title="Все точки и открытые порядки при выбранной поляризации">CSV Джонса</button>
 </div>
 <div id="jonesHint"></div>
 <div id="jonesPower" role="status"></div>
 <details id="jonesEnvelope">
  <summary>Поглощение при смене поляризации</summary>
  <div class="jn-band-label">
   <span>Выбранная поляризация</span>
   <span>Диапазон A при любой поляризации</span>
   <button type="button" id="jonesLimitsCSV">CSV границ</button>
  </div>
  <div id="jonesPlot"></div>
  <div id="jonesRead"></div>
 </details>
 <div class="jn-order">
  <label>Порядок <select id="jonesOrder"></select></label>
  <span>Строки — выход s, p · столбцы — вход s, p · параметры Стокса в базисе порядка</span>
 </div>
 <div id="jonesBeams"></div>
 </details>`
}

const fmt=x=>Number(x.toPrecision(5)).toString().replace('.',',')
const percent=x=>fmt(100*x)+' %'
const field=(x,y)=>fmt(x)+(y<0?' − ':' + ')+fmt(Math.abs(y))+'i'
const stat=(name,value)=>`<span>${name} <b>${value}</b></span>`

function showBeam(name,offset,row,[I,Q,U,V]){
 const pol=Math.hypot(Q,U,V)
 const defined=I>1e-24
 const visible=defined&&pol>1e-10*I
 const linear=Math.hypot(Q,U)
 const angle=.5*Math.atan2(U,Q)/rad
 const chi=.5*Math.atan2(V,linear)
 const x=29*Math.cos(chi),y=29*Math.abs(Math.sin(chi))
 const shape=y<1e-6?'<path d="M-29 0H29"/>':`<ellipse rx="${x}" ry="${y}"/>`
 const sketch=`<svg width="86" height="82" viewBox="-42 -41 86 82" aria-hidden="true">
  <path d="M-33 0H33M0 -33V33" stroke="#bfd1e0"/>
  <text x="35" y="4">s</text><text x="5" y="-30">p</text>
  ${visible?`<g transform="rotate(${-angle})" stroke="currentColor" fill="none" stroke-width="2">${shape}</g>`:''}</svg>`
 const cells=['s','p'].map((out,j)=>{
  const i=offset+4*j
  return `<tr><th scope="row">${out}</th><td>${field(row[i],row[i+1])}</td><td>${field(row[i+2],row[i+3])}</td></tr>`
 }).join('')
 const stokes=defined?[stat('Q/I',fmt(Q/I)),stat('U/I',fmt(U/I)),stat('V/I',fmt(V/I))].join(''):'Мощность близка к нулю'
 const axes=visible?stat('ψ',linear>1e-10*pol?fmt(angle)+'°':'—')+stat('χ',fmt(chi/rad)+'°'):''
 return `<div class="jn-beam">
  <div class="jn-state"><strong>${name}</strong>${stat('I',percent(I))}${stat('Поляризация',defined?percent(pol/I):'—')}</div>
  <div class="jn-readout">${sketch}<div>
   <div class="jn-state">${stokes}</div>
   <div class="jn-state" title="Азимут и угол эллиптичности поляризованной части">${axes}</div>
  </div></div>
  <div class="jn-matrix"><table aria-label="Матрица Джонса · ${name}"><thead><tr><th>Вых. / вх.</th><th scope="col">s</th><th scope="col">p</th></tr></thead><tbody>${cells}</tbody></table></div>
 </div>`
}

const $=key=>document.getElementById('jones'+key)

// Zoom the vertical range to the actual extrema. A typical dichroic contrast
// of 1% would occupy less than two pixels on a full 0…100% scale.
function showCurve({label,points},sample,choose){
 const plot=$('Plot'),read=$('Read')
 const a=points[0].x,b=points.at(-1).x
 if(a===b){
  plot.textContent='Для графика нужны как минимум две разные точки по оси X.'
  read.textContent=''
  return
 }
 const low=Math.min(...points.map(p=>p.min)),high=Math.max(...points.map(p=>p.max))
 const pad=Math.max((high-low)*.08,.00005)
 const X=x=>85+690*(x-a)/(b-a)
 const Y=y=>157-142*(y-low+pad)/(high-low+2*pad)
 const line=key=>points.map(p=>X(p.x)+','+Y(p[key]))
 let grid=''
 for(let i=0;i<5;i++){
  const x=a+(b-a)*i/4,y=low-pad+(high-low+2*pad)*i/4
  grid+=`<path d="M${X(x)} 15V157M85 ${Y(y)}H775" stroke="#e0e7f0"/>
   <text x="${X(x)}" y="177" text-anchor="middle">${fmt(x)}</text>
   <text x="76" y="${Y(y)+4}" text-anchor="end">${percent(y)}</text>`
 }
 const selected=points.find(p=>p.sample===sample)
 plot.innerHTML=`<svg viewBox="0 0 828 188" aria-label="Поглощение и его пределы по оси ${label}">
  ${grid}<text x="8" y="177">${label}</text>
  <polygon points="${line('min').concat(line('max').reverse()).join(' ')}" fill="#cdece9" stroke="#008982"/>
  <polyline points="${line('A').join(' ')}" stroke="#1462dc" stroke-width="2" fill="none"/>
  <path d="M${X(selected.x)} 14V158" stroke="#526982" stroke-dasharray="4,3"/>
  ${points.map(p=>`<circle cx="${X(p.x)}" cy="${Y(p.A)}" r="${p===selected?5:2.5}" fill="#1462dc" stroke="white"/>`).join('')}
 </svg>`
 function show(p){
  read.textContent=`${fmt(p.x)} ${label.split(', ')[1]} · A ${percent(p.A)} · пределы ${percent(p.min)} … ${percent(p.max)}. Щёлкните по графику, чтобы выбрать точку.`
 }
 const svg=plot.firstElementChild
 function nearest(event){
  const box=svg.getBoundingClientRect(),x=828*(event.clientX-box.left)/box.width
  return points.reduce((p,q)=>Math.abs(X(p.x)-x)<=Math.abs(X(q.x)-x)?p:q)
 }
 svg.onpointermove=e=>show(nearest(e))
 svg.onpointerleave=()=>show(selected)
 svg.onclick=e=>choose(nearest(e).sample)
 show(selected)
}

export function mountJones(analysis,fixed=false){
 const panel=document.getElementById('labJonesPanel')
 if(!panel||!analysis.jones_columns)return
 const current=document.getElementById('labSpectrum'),selected=document.getElementById('labOrder')
 const preset=$('Preset'),inputs=[$('S'),$('P'),$('Phase')],order=$('Order')
 const power=$('Power'),beams=$('Beams'),best=$('Best'),save=$('CSV')
 const envelope=$('Envelope'),axis=document.getElementById('labAxis'),unit=document.getElementById('labUnit')
 let previous,illumination,target,curve
 function redraw(){
  if(!panel.isConnected||!envelope.open||envelope.hidden)return
  const sample=analysis.spectra[Number(current.value)]
  curve=jonesCurve(analysis,sample,illumination,axis.value,unit.value,fixed)
  showCurve(curve,sample,s=>{
   current.value=analysis.spectra.indexOf(s)
   current.dispatchEvent(new Event('change'))
  })
 }
 function refresh(){
  const sample=analysis.spectra[Number(current.value)]
  if(!sample)return
  const {wavelength,theta,phi}=sample.row
  $('Hint').textContent=`${fmt(wavelength)} нм · θ ${fmt(theta)}° · φ ${fmt(phi)}°. Вход нормирован на единичную мощность. Верхний график и Touchstone используют исходную ${analysis.incident_polarization}.`
  if(previous!==sample){
   order.replaceChildren()
   for(const row of sample.jones){
    const key=orderKey(row)
    order.add(new Option('('+key+')',key))
   }
   previous=sample
  }
  order.value=selected.value
  if(!order.value){
   // A selected order can become evanescent on moving along the spectrum.
   const missing=new Option('('+selected.value+') · закрыт',selected.value)
   missing.disabled=true
   order.add(missing)
   order.value=selected.value
  }
  beams.replaceChildren()
  try{
   illumination=preset.value==='mixed'?null:jonesSource(...inputs.map(el=>el.valueAsNumber))
  }catch(error){
   power.textContent=error.message
   best.disabled=save.disabled=true
   envelope.hidden=true
   return
  }
  const response=jonesResponse(sample,illumination)
  const {R,T,A,min,max}=response
  target=response.best
  best.disabled=!target
  save.disabled=false
  power.innerHTML='<strong>Все порядки</strong>'+stat('R',percent(R))+stat('T',percent(T))+stat('A',percent(A))+
   stat('Пределы A',percent(min)+' … '+percent(max))+
   (min<-.001?'<span class="jn-warning">Отрицательный остаток. Проверьте сходимость RCWA.</span>':'')
  const item=response.orders.find(o=>orderKey(o.row)===order.value)
  if(item)beams.innerHTML=showBeam('Отражение',2,item.row,item.r)+showBeam('Пропускание',10,item.row,item.t)
  else beams.textContent='Этот порядок закрыт. Выберите открытый порядок для просмотра матриц.'
  envelope.hidden=axis.disabled
  redraw()
 }
 function apply(values){
  inputs.forEach((el,i)=>{
   el.disabled=preset.value==='mixed'
   if(values.length)el.value=values[i]
  })
  refresh()
 }
 preset.value=analysis.incident_polarization
 preset.onchange=()=>apply(presets.get(preset.value).slice(1))
 for(const input of inputs)input.oninput=()=>{preset.value='custom';refresh()}
 order.onchange=()=>{
  selected.value=order.value
  selected.dispatchEvent(new Event('change'))
 }
 best.onclick=()=>{
  preset.value='custom'
  apply([target.s,target.p,target.phase])
 }
 save.onclick=()=>exportCSV('rcwa-jones',jonesRows(analysis,illumination))
 envelope.ontoggle=redraw
 $('LimitsCSV').onclick=()=>exportCSV('rcwa-jones-limits',jonesLimitRows(curve))
 panel.refreshJones=refresh
 preset.onchange()
}

export function updateJones(){
 document.getElementById('labJonesPanel')?.refreshJones?.()
}
