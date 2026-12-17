import {$,esc,num,icon,api,toast,dialog,csv,table,legend,chart} from './common.js'
const fmt=v=>v==null?'—':Math.abs(v)>=1e5||Math.abs(v)<.001&&v!==0?v.toExponential(4):num(v,6)
export function createImpedance(root,ctx){
 let settings,latest,revision=0
 function open(){
  settings={length:1,width:1,contacts:0,direction:'across',start:100,end:100000,count:101,insulator:false,...ctx.getSettings()}
  const p=ctx.getProject(),phys=ctx.getPhysics(),lz=ctx.getLaser()
  const f=(k,n)=>`<label>${n}<input id="im_${k}" type="number" step="any" value="${esc(settings[k])}"></label>`
  root.innerHTML=`<div class="ws-bar"><h1>Импеданс структуры</h1><small>Параллельные RC-элементы слоёв · малый сигнал</small><span class="push"></span><button id="imAbout">${icon('info')}Методика</button><button id="imOut" disabled>${icon('export')}CSV</button><button class="primary" id="imCalc">Рассчитать</button></div>
  <div class="ws-layout"><div class="ws-card"><div class="ws-mark">Образец</div><h3>${esc(p.name)}</h3>
  <div class="block"><label>Направление тока<select id="im_direction"><option value="across">Сквозь слои · по Z</option><option value="along">Вдоль слоёв · по X</option></select></label>
  <div class="pair">${f('length','Длина X, мм')+f('width','Ширина Y, мм')}</div>${f('contacts','Оба контакта суммарно, Ом')}
  <div class="pair">${f('start','Начало, Гц')+f('end','Конец, Гц')}</div>${f('count','Точки на логарифмической сетке')}
  <label class="check"><input type="checkbox" id="im_insulator" ${settings.insulator?'checked':''}>Принять σ = 0, если нет данных</label>
  </div><div class="block"><b>Карточки слоёв</b>
  ${p.layers.map((l,i)=>`<button class="matcard" data-imp="${i}"><span>${i+1} · ${esc(l.name)}<br><small>${esc(phys.find(m=>m.id===l.physics)?.name||'Назначить свойства')}</small></span>${icon('next')}</button>`).join('')}</div>
  <div class="note">${lz?'Используется последний расчёт нагрева. Горячий спектр доступен при известных σ(T) каждого слоя.':'После расчёта лазерного нагрева здесь можно сравнить начальный и нагретый образец.'}</div>
  <button id="imToLaser" style="width:100%;margin-top:8px">Перейти к лазеру</button></div><div class="ws-card" id="imResult"></div></div>`
  $('im_direction').value=settings.direction
  root.querySelectorAll('[data-imp]').forEach(b=>b.onclick=()=>ctx.openPhysics(+b.dataset.imp))
  $('imToLaser').onclick=()=>ctx.showPage('laser')
  $('imAbout').onclick=()=>dialog('Электрическая схема слоёв',`<p>Для сплошных плоских слоёв Yᵢ = (σᵢ + jωε₀εᵣᵢ) Sᵢ / Lᵢ. Поперёк образца S = X·Y, L = толщина слоя, импедансы соединены последовательно. Вдоль X проводимости складываются, S = Y·толщина, L = X. К результату добавлено последовательное сопротивление двух контактов.</p><p>C геом. — ёмкость без потерь. Cₚ = Im(1/Z)/ω — параллельная эквивалентная ёмкость всей структуры. Параметры взяты при справочных условиях либо для указанного состояния из лазерной задачи.</p><p>Для горячего состояния расчёт использует σ при средней температуре слоя в нагретой области. Нагрев считается однородным в плоскости электрода. Изменения εᵣ, фотопроводимость, ёмкость обеднённой области и сопротивление растекания здесь не учитываются. Для локального пятна выбирайте размер исследуемого участка с учётом этого допущения.</p>`)
  $('imCalc').onclick=calc
  root.querySelectorAll('input,select').forEach(el=>el.onchange=calc)
  $('imOut').onclick=()=>{
   let [r,h]=latest
   csv(p.name+'-Z',['Hz','Re_Z_Ohm','Im_Z_Ohm','abs_Z_Ohm','phase_deg','Cp_F',...(h?['Re_Z_hot_Ohm','Im_Z_hot_Ohm','abs_Z_hot_Ohm','phase_hot_deg','Cp_hot_F']:[])],r.rows.map((v,i)=>[...v,...(h?h.rows[i].slice(1):[])]))
  }
  calc()
 }
 function clear(){
  for(let id of ['imP1','imP2'])$(id)?._observer?.disconnect()
  $('imOut').disabled=true
 }
 async function calc(){
  let tok=++revision;clear()
  try{
   for(let k of Object.keys(settings)){let e=$('im_'+k);if(e)settings[k]=e.type==='checkbox'?e.checked:e.type==='number'?e.valueAsNumber:e.value}
   if(Object.values(settings).some(Number.isNaN))throw Error('Заполните числовые параметры')
   ctx.saveSettings(settings)
   const hl=ctx.getLaser()?.layers,p=ctx.getProject()
   const layers=p.layers.map((l,i)=>{
    const m=ctx.getPhysics().find(v=>v.id===l.physics)
    if(!m)throw Error('Выберите физические свойства для слоя «'+l.name+'».')
    return {shape:l.shape,thickness:l.thickness,sigma:hl?.[i]?.sigma??m.sigma,eps_r:m.eps_r,kind:m.kind}
   })
   const r=await api('impedance',{...settings,layers})
   let h
   if(hl?.length===layers.length&&hl.every(l=>Number.isFinite(l.sigma_hot))){
    h=await api('impedance',{...settings,layers:layers.map((l,i)=>({...l,sigma:hl[i].sigma_hot}))})
   }
   if(tok!==revision)return
   latest=[r,h]
   const s=[['R постоянного тока, Ом',r.Rdc===null?'∞':fmt(r.Rdc)],['C геом., Ф',fmt(r.Cgeom)],h?['R после нагрева, Ом',fmt(h.Rdc)]:['|Z| при '+fmt(r.rows[0][0])+' Гц, Ом',fmt(r.rows[0][3])]]
   $('imResult').innerHTML=`<div class="stats">${s.map(([k,v])=>`<div><small>${k}</small><b>${v}</b></div>`).join('')}</div>
    <h3>Модуль импеданса · lg(|Z| / Ом)</h3><div id="imL1" class="row"></div><div class="plot" id="imP1"></div>
    <h3>Фаза · градусы</h3><div id="imL2" class="row"></div><div class="plot" id="imP2"></div>
    <p class="hint">Ось X — десятичный логарифм частоты в Гц. Наведите мышь для чтения значений. Характеристики каждого слоя постоянны по частоте.</p>
    ${hl&&!h?'<p class="warning">Для части слоёв неизвестна σ после нагрева. Показано исходное состояние.</p>':''}
    ${h?'<p class="note">Приближение однородного нагрева по площади электродов. Применяется тепловая поправка к σ, без фотопроводимости.</p>':''}
    ${r.warnings.map(x=>'<p class="warning">'+esc(x)+'</p>').join('')}
    <h3>Вклады слоёв</h3>${table(['Слой','G, См','C, Ф','σ, См/м','εᵣ'],r.branches.map(({G,C},i)=>[p.layers[i].name,fmt(G),fmt(C),fmt(layers[i].sigma),fmt(layers[i].eps_r)]))}`
   let names=h?['Исходное','Нагрев']:['Исходное']
   for(let j of [1,2]){
    let val=row=>j===1?Math.log10(row[3]):row[4]
    let curve=r.rows.map((v,i)=>[Math.log10(v[0]),val(v),...(h?[val(h.rows[i])]:[])])
    chart($('imP'+j),curve,names,false,a=>$('imL'+j).innerHTML='<b>'+fmt(10**a[0])+' Гц</b>'+legend(names,a.slice(1).map(x=>fmt(j===1?10**x:x)+(j===1?' Ом':'°'))),'lg f')
   }
   $('imOut').disabled=false
  }catch(e){if(tok===revision)$('imResult').innerHTML='<div class="empty"><div><h2>Проверьте модель</h2><p>'+esc(e.message)+'</p><p class="hint">Для первого расчёта можно выбрать «Примеры» → «Лазер на кремнии» и открыть «Импеданс».</p></div></div>'}
 }
 return {open}
}
