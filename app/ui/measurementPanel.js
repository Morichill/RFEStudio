import {chart,csv,legend,localCalculation} from './common.js'
import {validReference,compareMeasurement,measurementCSV} from './measurement.js'
import {coordinate,spectralOptions,units} from './spectralUnits.js'

const fmt=x=>x==null?'—':Number(x.toPrecision(6)).toString().replace('.',',')
const pct=x=>fmt(100*x)+' %'
const labels={exact:'совпало',interpolated:'интерполяция',outside:'вне диапазона',
 off_grid:'между отсчётами',gap:'слишком большой шаг',ambiguous:'неоднозначная частота'}
const unitValue=(hz,u)=>fmt(coordinate(hz,u))+' '+units[u]
const modes={
 reflection:['Отражение',['|r₀₀|²','|S₁₁|²'],m=>[m.r.calcPower,m.r.filePower],true],
 transmission:['Прохождение',['|t₀₀|²','|S₂₁|²'],m=>[m.t.calcPower,m.t.filePower],true],
 complexR:['Компоненты r',['Re r₀₀','Re S₁₁','Im r₀₀','Im S₁₁'],m=>[m.r.model[0],m.r.measured[0],m.r.model[1],m.r.measured[1]]],
 complexT:['Компоненты t',['Re t₀₀','Re S₂₁','Im t₀₀','Im S₂₁'],m=>[m.t.model[0],m.t.measured[0],m.t.model[1],m.t.measured[1]]],
 error:['Модуль разности',['|Δr|','|Δt|'],m=>[m.r.norm,m.t?.norm]],
 phase:['Разность фаз, °',['Δφᵣ','Δφₜ'],m=>[m.r.phase,m.t?.phase]],
 power:['Разность мощностей, п.п.',['ΔR₀₀','ΔT₀₀'],m=>[m.r.deltaPP,m.t?.deltaPP]],
 balance:['Остаток двух портов',['Расчёт','Файл'],m=>[m.calcBalance,m.fileBalance],true]
}
const secondPort=new Set(['transmission','complexT','balance'])

export function mountMeasurement(root,context){
 root.innerHTML=`
 <details class="rf-match" open>
  <summary id="match-title"></summary>
  <div class="row"><span id="match-meta" class="hint"></span><span class="push"></span>
   <button id="match-back">В 3D CAD</button>
   <button id="match-clear" title="Удалить из проекта только сохранённый срез">Убрать срез</button>
  </div>
  <p class="hint" id="match-wait">Выберите Touchstone и нажмите «Рассчитать». Для контрольной плёнки есть одноимённый пример.</p>
  <div id="match-form" hidden>
   <details id="match-config">
    <summary id="match-settings"></summary>
    <div class="rf-grid">
     <label>Фаза файла<select id="match-sign"><option value="vna">VNA · exp(+iωt)</option><option value="solver">Как в расчёте · exp(−iωt)</option></select></label>
     <label id="match-path">S₂₁<select id="match-through"><option value="ports">Между портами</option><option value="air">Делён на пустую ячейку</option></select></label>
    </div>
    <div class="rf-grid">
     <label><input type="checkbox" id="match-interpolate"> Интерполяция Re и Im по частоте</label>
     <label>Макс. шаг, % <input id="match-gap" type="number" step="any" min="0" max="100" required value="2" disabled></label>
    </div>
    <p class="hint">Совместите плоскости, ориентацию осей, поляризацию и нормировку портов по мощности. При выборе «Между портами» из фазы S₂₁ вычитается набег в воздухе. Вне полосы файла значения не достраиваются.</p>
   </details>
   <p role="status" id="match-msg"></p>
   <div id="match-data" hidden>
    <div class="row" id="match-stats"></div>
    <div class="rf-grid">
     <label>Сравнение<select id="match-mode">${Object.entries(modes).map(([v,[s]])=>`<option value="${v}">${s}</option>`).join('')}</select></label>
     <label>Ось X<select id="match-unit">${spectralOptions('THz')}</select></label>
     <span class="push"></span>
    </div>
    <div id="match-plot"></div>
    <div class="row" id="match-legend"></div>
    <p id="match-physics"></p>
    <p class="hint">Разность = расчёт − файл. В остаток двух портов входят потери, смена поляризации и дифракция. Только совпадающие каналы и условия позволяют судить о модели.</p>
   </div>
   <button id="match-csv" hidden>CSV сверки</button>
  </div>
 </details>`
 const el=id=>root.querySelector('#match-'+id)
 let reference,file,report,revision=0,selected=0
 const menu=el('mode'),unit=el('unit'),plot=el('plot')
 function draw(){
  if(!report?.matched)return
  const mode=menu.value,u=unit.value
  const [,allNames,sample,percent=false]=modes[mode]
  const names=!report.two&&['error','phase','power'].includes(mode)?allNames.slice(0,1):allNames
  const points=report.points.slice()
  if(['um','nm'].includes(u))points.reverse()
  const rows=points.map(m=>[coordinate(m.f,u),...m.r?sample(m).slice(0,names.length):names.map(()=>null)])
  const read=(row,index)=>{
   const m=points[index],p=m.p
   el('legend').innerHTML='<b>'+fmt(row[0])+' '+units[u]+'</b>'+legend(names,row.slice(1).map(v=>percent&&v!=null?pct(v):fmt(v)))
   const info=[labels[m.status],'A модели '+pct(p.A),'Кросс-поляризация (0,0) '+pct(p.cross),
    'Прочие порядки '+pct(p.diffracted)]
   if(m.t)info.push('Δ остатка '+fmt(m.balancePP)+' п.п.')
   el('physics').textContent=info.join(' · ')
  }
  const dashed=['reflection','transmission','balance'].includes(mode)?[1]:
   ['complexR','complexT'].includes(mode)?[1,3]:[]
  chart(plot,rows,names,percent,read,units[u],{
   dashed,
   index:points.indexOf(report.points[selected]),maxJump:mode==='phase'?180:Infinity,
   select:i=>{selected=report.points.indexOf(points[i]);draw()}
  })
 }
 function show(){
  const {counts,matched,points,r,t,two}=report
  el('msg').textContent=Object.entries(counts).map(([k,n])=>labels[k]+' '+n).join(' · ')+
   (matched?'':' · Проверьте диапазон и частотный шаг файла.')
  el('msg').classList.toggle('match-warning',matched!==points.length)
  el('csv').hidden=false
  el('data').hidden=!matched
  if(!matched){el('config').open=true;return}
  const stats=el('stats')
  stats.textContent=matched+' / '+points.length+' точек'
  function worst(name,s){
   const b=document.createElement('button')
   b.textContent='|Δ'+name+'|   RMS '+fmt(s.rms)+'   ·   max '+fmt(s.max)
   b.title='Перейти к наибольшему отклонению при '+unitValue(s.hz,'THz')
   b.onclick=()=>{selected=points.findIndex(m=>m.f===s.hz);menu.value='error';draw()}
   stats.append(b)
  }
  worst('r',r)
  if(t)worst('t',t)
  for(const opt of menu.options)opt.hidden=opt.disabled=!two&&secondPort.has(opt.value)
  if(!two&&secondPort.has(menu.value))menu.value='reflection'
  if(!points[selected]?.r)selected=points.findIndex(m=>m.r)
  draw()
 }
 function invalidate(){
  revision++
  report=null
  el('data').hidden=true
  el('csv').hidden=true
  el('msg').classList.remove('match-warning')
  plot._observer?.disconnect()
  plot.replaceChildren()
  el('stats').replaceChildren()
  el('msg').textContent=''
 }
 async function calculate(){
  invalidate()
  const ticket=revision
  const interpolate=el('interpolate').checked,convention=el('sign').value,through=el('through').value
  el('gap').disabled=!interpolate
  el('settings').textContent=[el('sign').selectedOptions[0].textContent,
   file.ports===2?'S₂₁ '+el('through').selectedOptions[0].textContent.toLowerCase():'',
   interpolate?'линейная интерполяция':'точное совпадение частот'].filter(Boolean).join(' · ')
  const options={convention,through,interpolate,gapPercent:el('gap').valueAsNumber}
  const ref=reference,data=file
  el('msg').textContent='Проверка ресурсов…'
  try{
   const result=await localCalculation('rf-compare',ref.points.length,()=>
    ticket===revision?compareMeasurement(ref,data,options):null)
   if(ticket===revision){report=result;show()}
  }catch(e){
   if(ticket===revision){
    el('msg').classList.add('match-warning')
    el('msg').textContent=e.message
   }
  }
 }
 function refresh(result){
  invalidate()
  const ref=context.getSpecular()
  root.hidden=ref==null
  if(!ref){reference=null;file=null;return}
  if(reference!==ref){
   root.querySelector('details').open=true
   selected=0
   if(validReference(ref))unit.value=ref.points[0].nm>1e6?'GHz':'THz'
  }
  reference=ref;file=result
  const ok=validReference(ref)
  el('wait').hidden=!!file||!ok
  el('form').hidden=!file||!ok
  el('title').textContent=ok?'Сверка с '+ref.solver+' · (0,0) · '+ref.pol+' → '+ref.pol+
   ' · θ '+fmt(ref.theta)+'° · φ '+fmt(ref.phi)+'°':'Повреждён срез Флоке. Передайте его из 3D CAD заново.'
  el('meta').textContent=ok?ref.points.length+' точек · λ '+fmt(ref.points.at(-1).nm/1000)+'–'+
   fmt(ref.points[0].nm/1000)+' мкм · R / T на '+ref.planes.map(v=>fmt(v/1000)).join(' / ')+' мкм':''
  if(!ok||!file)return
  el('path').hidden=file.ports===1
  calculate()
 }
 function reset(){
  el('sign').value='vna';el('through').value='ports'
  el('interpolate').checked=false;el('gap').value=2
  el('config').open=false
  menu.value='reflection'
  selected=0
 }
 el('back').onclick=()=>context.showPage('volume')
 el('clear').onclick=()=>{context.setSpecular(null);refresh(null)}
 el('csv').onclick=()=>{
  if(!report)return
  const {header,rows}=measurementCSV(reference,file,report)
  csv('floquet-touchstone',header,rows)
 }
 for(const name of ['sign','through','interpolate','gap'])el(name).onchange=calculate
 menu.onchange=unit.onchange=draw
 return {refresh,reset}
}
