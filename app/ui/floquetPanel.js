import {chart, csv, esc, legend} from './common.js'
import {axes, channels, compare, comparisonRows, orderKey, section, snapshot, trace} from './floquetSpectrum.js'

const $=name=>document.getElementById('lab'+name)
const fmt=x=>x==null?'—':Number(x.toPrecision(6)).toString().replace('.',',')
const label=({row})=>fmt(row.wavelength)+' нм · θ '+fmt(row.theta)+'° · φ '+fmt(row.phi)+'°'
const modes={
 total:'R, T, A · все порядки',order:'R, T · один порядок',amplitude:'Модуль амплитуды',
 complex:'Re, Im амплитуды',phase:'Фаза, °',balance:'ΔR, ΔT, ΔA · п.п.',difference:'Разность амплитуд'
}
const options=values=>Object.entries(values).map(([v,name])=>`<option value="${v}">${esc(name)}</option>`).join('')

export function spectrumPanel(spectra){
 return `<section class="fl-panel" aria-label="Спектр Флоке">
 <div class="fl-tools">
  <label>Точка спектра<select id="labSpectrum">${spectra.map((s,i)=>`<option value="${i}">${label(s)}</option>`).join('')}</select></label>
  <label>Ось X<select id="labAxis">${options(axes)}</select></label>
  <label>Величина<select id="labTrace">${options(modes)}</select></label>
  <label>Порядок<select id="labOrder"></select></label>
  <label>Канал<select id="labChannel">${Object.keys(channels).map(name=>`<option>${name}</option>`).join('')}</select></label>
 </div>
 <div id="labAngularPlot" title="Щёлкните по графику, чтобы выбрать точку"></div>
 <div class="fl-values" id="labLegend"></div>
 <div id="labFlow"></div>
 <div class="fl-tools fl-actions">
  <button id="labPin">Закрепить спектр</button><button id="labUnpin">Убрать опору</button>
  <span class="push"></span><button id="labSpectrumCSV">CSV спектра</button>
  <button id="labCompareCSV">CSV разностей</button>
 </div>
 <div id="labComparison" role="status"></div>
 </section>`
}

export function mountSpectrum(c,a,state,drawOrders){
 const current=snapshot(c,a),{spectra}=current
 const axis=$('Axis'),point=$('Spectrum'),view=$('Trace'),order=$('Order'),channel=$('Channel')
 const plot=$('AngularPlot'),info=$('Comparison')
 const orderNames=new Set()
 for(const s of spectra)for(const r of s.orders)orderNames.add(orderKey(r))
 for(const key of orderNames)order.add(new Option('('+key+')',key))
 channel.value='T'+c.pol
 const restore=state.controls
 if(restore){
  if(orderNames.has(restore.key))order.value=restore.key
  channel.value=restore.channel
  view.value=restore.view
  const found=spectra.findIndex(({row:r})=>r.wavelength===restore.w&&r.theta===restore.theta&&r.phi===restore.phi)
  if(found>=0)point.value=found
 }
 let result
 const selected=()=>spectra[+point.value]
 function choose(s){
  point.value=spectra.indexOf(s)
  update()
 }
 function update(){
  const s=selected(),{row,planes_nm,balance}=s
  const available=[...axis.options].filter(o=>{
   const slice=section(spectra,s,o.value,c.fixed)
   o.disabled=slice.length===1
   return !o.disabled
  })
  axis.disabled=!available.length
  axis.value=available.find(o=>o.value===state.controls?.axis)?.value||available[0]?.value||'wavelength'
  order.disabled=['total','balance'].includes(view.value)
  channel.disabled=order.disabled||view.value==='order'
  state.controls={axis:axis.value,view:view.value,channel:channel.value,key:order.value,
   w:row.wavelength,theta:row.theta,phi:row.phi}
  const slice=section(spectra,s,axis.value,c.fixed)
  const {rows,names,percent}=trace(slice,axis.value,view.value,order.value,channel.value,result.matches)
  const unit=axes[axis.value]
  const read=r=>{
   const values=r.slice(1).map(v=>percent&&v!=null?fmt(100*v)+'%':fmt(v))
   $('Legend').innerHTML='<b>'+esc(fmt(r[0])+' '+unit.split(', ')[1])+'</b>'+legend(names,values)
  }
  chart(plot,rows,names,percent,read,unit,{
   index:slice.indexOf(s),select:i=>choose(slice[i]),maxJump:view.value==='phase'?180:Infinity
  })
  const match=result.matches.get(s)
  const missing=rows.filter(r=>r[1]==null).length
  const flow=['R '+fmt(row.R),'T '+fmt(row.T),'A '+fmt(row.A),
   'Плоскости R/T '+planes_nm.map(fmt).join(' / ')+' нм']
  if(c.fixed)flow.push('При фиксированном k∥ угол зависит от λ')
  if(balance)flow.push('Порядки − поток, п.п.  R '+fmt(100*balance.delta_r)+' · T '+fmt(100*balance.delta_t))
  if(match)flow.push('ΔA '+fmt(match.delta.A)+' п.п.')
  if(missing)flow.push('Пропуски на срезе '+missing+' из '+rows.length+' (нет порядка, фазы или опоры)')
  $('Flow').textContent=flow.join('   ·   ')
  drawOrders()
 }
 function refresh(){
  const ref=state.reference,pinned=ref?.spectra===spectra
  result=compare(current,pinned?null:ref)
  const {matches,maxA,maxS,incomplete}=result
  $('Pin').textContent=pinned?'Спектр закреплён':ref?'Заменить опору':'Закрепить спектр'
  $('Pin').disabled=pinned
  $('Unpin').hidden=!ref
  $('CompareCSV').hidden=!matches.size
  for(const opt of view.options){
   opt.disabled=['difference','balance'].includes(opt.value)&&!matches.size
   if(opt.disabled&&opt.selected)view.value='total'
  }
  info.replaceChildren()
  if(!ref)info.textContent='Закрепите спектр и повторите расчёт, чтобы сравнить результаты в этом проекте.'
  else if(pinned)info.textContent='Опора в памяти вкладки · '+ref.label+'. Измените настройки и запустите анализ ещё раз.'
  else {
   info.textContent='Текущий расчёт − опора ('+ref.label+') · '+(result.reason||
    'Совпало '+matches.size+' из '+spectra.length+' точек.'+(incomplete?' Различаются наборы порядков в '+incomplete+' точках. Сравнены общие каналы.':''))
   function jump(text,target,mode){
    const b=document.createElement('button')
    b.textContent=text
    b.title='Перейти к '+label(target.point)
    b.onclick=()=>{
     view.value=mode
     if(target.key){order.value=target.key;channel.value=target.channel}
     choose(target.point)
    }
    info.append(b)
   }
   if(maxA)jump('Макс. |ΔA| '+fmt(Math.abs(maxA.delta))+' п.п.',maxA,'balance')
   if(maxS)jump('Макс. |ΔS| '+fmt(maxS.magnitude)+' · '+maxS.channel+' ('+maxS.key+')',maxS,'difference')
  }
  update()
 }
 $('Pin').onclick=()=>{state.reference=current;refresh()}
 $('Unpin').onclick=()=>{state.reference=null;refresh()}
 $('CompareCSV').onclick=()=>{
  const {header,rows}=comparisonRows(current,state.reference,result.matches)
  csv('floquet-comparison',header,rows)
 }
 for(const el of [point,view,order,channel])el.onchange=update
 axis.onchange=()=>{state.controls.axis=axis.value;update()}
 refresh()
}
