import {api,chart,csv,dialog,download,esc,icon,legend,num,toast} from './common.js'

const initial={
 rtd:{dim:3,x:1,a:5,b:2.26,temp:77,contact:5e18,well:1e16,width:6,height:6,rough:.3,phonon:36,mass:.067,barrierMass:.15,vmax:.7,count:141,points:801,thermal:true,optical:true,impurity:true,interface:true,scheme:'paper',bias:'centered'},
 qfet:{d:10,H:40,W:10,h:15,vg0:.5,scale:1,vg:.5,vd:.25,vmax_g:.6,vmax_d:.5,ef:.2,temp:300,count:31,nodes:161,energies:320}
}
const defaults=()=>({kind:'rtd',...structuredClone(initial)})
const label={
 a:'Яма a, нм',b:'Барьер b, нм',x:'Доля Al',temp:'Температура, К',contact:'В контактах, см⁻³',well:'В яме, см⁻³',width:'Ширина, нм',height:'Высота, нм',rough:'Неровности, нм',phonon:'ℏω, мэВ',mass:'m* ямы / m₀',barrierMass:'m* барьера / m₀',vmax:'До U, В',count:'Точек ВАХ',points:'Точек спектра',thermal:'Тепловые флуктуации',optical:'Оптические фононы',impurity:'Ионизованные примеси',interface:'Шероховатость границ',
 d:'Диаметр d, нм',H:'Длина H, нм',W:'Диэлектрик W, нм',h:'Отступ h, нм',vg0:'Опорное Vɢ₀, В',scale:'Множитель x',vg:'Затвор Vɢ, В',vd:'Сток Vᴅ, В',vmax_g:'До Vɢ, В',vmax_d:'До Vᴅ, В',ef:'Eꜰ истока, эВ',nodes:'Узлов по z',energies:'Точек энергии'
}
const range={
 a:[2,15],b:[.5,5],x:[.05,1],temp:[20,400],contact:[1e16,1e19],well:[0,1e18],width:[2,15],height:[2,15],rough:[0,2],phonon:[10,60],mass:[.04,.2],barrierMass:[.04,.2],vmax:[.05,1.2],count:[11,401,1],points:[101,2001,1],
 d:[6,16],H:[20,80],W:[3,20],h:[3,35],vg0:[0,.65],scale:[0,1.5],vg:[0,.8],vd:[0,.8],vmax_g:[.01,.8],vmax_d:[.01,.8],ef:[.05,.3],nodes:[81,321,2],energies:[128,768,1]
}
const fmt=x=>Number.isFinite(x)?(Math.abs(x)>=1e5||x&&Math.abs(x)<.001?x.toExponential(3).replace('.',','):num(+x.toPrecision(5),6)):'—'
const sources={
 rtd:'Д. В. Поздняков, В. М. Борздов, Ф. Ф. Комаров. Физика и техника полупроводников, 38 (9), 1097–1100 (2004).',
 qfet:'Д. В. Поздняков, А. В. Борздов, В. М. Борздов. Микроэлектроника, 52 (6), 459–468 (2023). DOI 10.31857/S0544126923600227.'
}
const names={rtd:'Двойной барьер',qfet:'Нанотранзистор'}
function read(s){
 const out=defaults()
 if(s.kind==='qfet')out.kind=s.kind
 for(const kind of Object.keys(initial))for(const [k,v] of Object.entries(initial[kind])){
  const n=s[kind]?.[k]
  if(typeof n===typeof v&&(typeof n!=='string'||(k==='scheme'?['paper','flux']:['printed','centered']).includes(n)))out[kind][k]=n
 }
 return out
}
function diagram(isR,d){
 let body='',footer=''
 const rect=(x,y,w,h,fill,rx=0)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="${fill}"/>`
 const txt=(x,y,v,color='#344c6b')=>`<text x="${x}" y="${y}" fill="${color}" font-size="12" font-weight="550" text-anchor="middle">${esc(v)}</text>`
 if(isR){
  let b=147*d.b/(d.a+2*d.b)
  body+=rect(10,27,246,36,'#dfeafa',5)+rect(59,27,b,36,'#326acf')+rect(206-b,27,b,36,'#326acf')+rect(59+b,27,147-2*b,36,'#85dbca')
  body+=txt(34,49,'Э')+txt(232,49,'К')+txt(132,17,'GaAs · '+fmt(d.a)+' нм')+txt(133,82,'Два барьера по '+fmt(d.b)+' нм')
  footer='Эмиттер → AlₓGa₁₋ₓAs / GaAs / AlₓGa₁₋ₓAs → коллектор'
 }else{
  const w=Math.min(196,196*Math.max(0,d.H-2*d.h)/d.H)
  body+=rect(35,21,196,48,'#dce9fe',5)+rect(35,37,196,16,'#55cbb4',2)+rect(10,24,25,42,'#305184',3)+rect(231,24,25,42,'#305184',3)
  for(const z of [16,64])body+=rect(133-w/2,z,w,10,'#2865da',2)
  body+=txt(22,49,'И','white')+txt(243,49,'С','white')+txt(133,12,'Затвор · '+fmt(d.H-2*d.h)+' нм')+txt(133,49,'AlₓGa₁₋ₓAs')+txt(133,88,'H = '+fmt(d.H)+' нм')
  footer='Осевое сечение нанопроволоки в Al₂O₃. Затвор охватывает канал.'
 }
 return `<svg viewBox="0 0 266 94" role="img" aria-label="${esc(footer)}">${body}</svg><small>${esc(footer)}</small>`
}
export function createQuantum(root,ctx){
 let state,kind,S,isR,busy=false,res=null,stamp=0
 const el=k=>root.querySelector('#qt-'+k)
 const dispose=()=>root.querySelectorAll('.qt-chart').forEach(e=>e._observer?.disconnect())
 function open(){
  const cfg=read(ctx.getSettings())
  if(JSON.stringify(cfg)===JSON.stringify(state)){render();return}
  stamp++;busy=false;res=null;state=cfg;choose(state.kind,false)
 }
 function choose(k,save=true){
  if(k!==kind)res=null
  kind=state.kind=k;isR=k==='rtd';S=state[k]
  if(save)ctx.saveSettings(state)
  render()
 }
 function field(k){
  if(typeof S[k]==='boolean')return `<label class="qt-toggle"><input data-k="${k}" type="checkbox" ${S[k]?'checked':''}>${label[k]}</label>`
  let [lo,hi,step]=!isR&&k==='temp'?[100,400]:!isR&&k==='count'?[3,61,1]:range[k]
  return `<label>${label[k]}<input data-k="${k}" type="number" step="${step||'any'}" min="${lo}" max="${hi}" required value="${S[k]>=1e8?S[k].toExponential().replace('e+','e'):S[k]}" title="${lo} – ${hi}${step===2?' · нечётное число':''}"></label>`
 }
 const pair=(...keys)=>'<div class="pair">'+keys.map(field).join('')+'</div>'
 const group=(title,body)=>'<div class="block"><h3>'+title+'</h3>'+body+'</div>'
 const opt=(key,title,on)=>`<option value="${key}" ${on?'selected':''}>${esc(title)}</option>`
 function controls(){
  let dim=`<label>Газ в контактах<select data-k="dim">${['1D · провод','2D · слой','3D · объём'].map((t,i)=>opt(i+1,t,S.dim===i+1)).join('')}</select></label>`
  if(isR)return group('Геометрия',pair('a','b')+pair('x','temp')+dim+'<div id="qt-size" class="pair">'+field('width')+field('height')+'</div>')+
    group('Концентрация примесей',pair('contact','well'))+
    group('Потеря когерентности',`<label>Отсчёт энергии<select data-k="bias">${opt('centered','Общий нуль',S.bias==='centered')+opt('printed','Как напечатано в (3)',S.bias==='printed')}</select></label><label>Модель тока<select data-k="scheme">${opt('paper','Уравнение (3) · статья',S.scheme==='paper')+opt('flux','С учётом прошедшей волны',S.scheme==='flux')}</select></label>`+['thermal','optical','impurity','interface'].map(field).join('')+pair('rough','phonon'))+
    group('Параметры расчёта',pair('mass','barrierMass')+pair('vmax','count')+field('points'))
  return group('Канал и затвор',pair('d','H')+pair('W','h')+pair('vg0','scale')+'<small>При множителе 0 весь канал состоит из GaAs. При 1 состав подбирается для плоской подзоны.</small>')+
    group('Рабочая точка',pair('vg','vd')+pair('temp','ef'))+
    group('Развёртка ВАХ',pair('vmax_g','vmax_d')+field('count'))+
    group('Расчётная сетка',pair('nodes','energies')+'<small>Число узлов вдоль канала должно быть нечётным.</small>')
 }
 function toggleDims(){
  if(!isR)return
  const w=el('size')
  w.hidden=S.dim===3
  for(const i of w.querySelectorAll('input')){
   const active=S.dim===1||S.dim===2&&i.dataset.k==='width'
   i.parentNode.hidden=!active;i.disabled=busy||!active
  }
 }
 function render(){
  dispose()
  root.innerHTML=`<div class="row qt-bar"><div class="seg">${Object.entries(names).map(([v,n])=>`<button data-q="${v}" class="${v===kind?'active':''}">${n}</button>`).join('')}</div>
  <span class="qt-tag">${isR?'GaAs · AlGaAs':'AlGaAs · Al₂O₃'}</span><div class="push"></div>
  <button id="qt-help">${icon('help')} Метод</button><button id="qt-reset">Пример</button><button id="qt-run" class="primary">${icon('play')} Рассчитать</button></div>
  <div class="qt-area"><div class="qt-side"><div id="qt-sketch"></div><form id="qt-input">${controls()}</form></div><div id="qt-out"></div></div>`
  el('sketch').innerHTML=diagram(isR,S)
  root.querySelectorAll('[data-q]').forEach(b=>b.onclick=()=>{if(kind!==b.dataset.q)choose(b.dataset.q)})
  el('run').onclick=run;el('input').onsubmit=e=>{e.preventDefault();run()}
  el('reset').onclick=()=>{state[kind]=structuredClone(initial[kind]);res=null;choose(kind);run()}
  el('help').onclick=method
  el('input').oninput=e=>{
   const t=e.target,k=t.dataset.k;if(!k)return
   if(res){res=null;display()}
   if(t.type==='number'&&!Number.isFinite(t.valueAsNumber))return
   S[k]=t.type==='checkbox'?t.checked:(k==='scheme'||k==='bias')?t.value:Number(t.value)
   if(k==='dim')toggleDims()
   if(el('input').checkValidity()){
    el('sketch').innerHTML=diagram(isR,S);ctx.saveSettings(state)
   }
  }
  toggleDims();display()
 }
 function method(){
  dialog(names[kind]+' · метод',`<p>${isR?'Одинаковые барьеры окружают яму GaAs. Сравните ВАХ с учётом потери когерентности и без неё. Для изучения отрицательной дифференциальной проводимости найдите участок с dj/dU < 0. Отношение пикового тока к току долины выводится при наличии обоих экстремумов. Четыре флажка управляют механизмами потери когерентности. По умолчанию выбран общий нуль энергии. Второй режим сохраняет запись формулы (3) из статьи. Барьерная масса 0,15 m₀ выбрана при сопоставлении с графиком авторов.':'Баллистический перенос в основном поперечном состоянии цилиндрической нанопроволоки. Сравните характеристики стока и затвора. Профиль Al подбирается при опорном напряжении и остаётся фиксированным во время развёрток. Уменьшите множитель до нуля для сравнения с однородным GaAs.'}</p>
  <p>Проверьте сходимость по сетке. Режимы и допущения описаны в docs/${isR?'RTD':'QFET'}.md. Обе задачи выполняются на процессоре.</p>
  <p class="note">«В TMM» создаёт оптический расчёт свободных плоских слоёв в воздухе. Переносятся геометрия вдоль z и состав Al. Изменения n, k при охлаждении, квантовое ограничение, контакты и электростатические эффекты не учитываются.</p>
  <p>${sources[kind]}</p>`,650)
 }
 async function run(){
  if(busy||!el('input').reportValidity())return
  const id=++stamp;busy=true;res=null;ctx.saveSettings(state);display()
  try{
   const r=await api(kind,S)
   if(id!==stamp)return
   res=r;busy=false;display()
  }catch(e){if(id===stamp){busy=false;display(e.message)}}
 }
 async function transfer(){
  const id=stamp,source=res
  try{
   el('transfer').disabled=true
   const data=await api('quantum-stack',isR?{kind,a:S.a,b:S.b,x:S.x}:{kind,profile:res.profile})
   if(id!==stamp||source!==res||root.hidden)return
   data.settings={quantum:structuredClone(state)}
   ctx.importModel(data)
  }catch(e){toast(e.message)}finally{if(el('transfer'))el('transfer').disabled=false}
 }

 function display(error=''){
  dispose()
  root.querySelectorAll('input,select,[data-q],#qt-run,#qt-reset').forEach(t=>t.disabled=busy)
  toggleDims()
  const dest=el('out')
  if(!res){
   dest.innerHTML=`<div class="qt-intro"><div class="qt-group">Квантовый транспорт · ${isR?'2004':'2023'}</div>
    <h2>${isR?'Резонансное туннелирование через два барьера':'Баллистический перенос в нанопроволоке'}</h2>
    <p>${isR?'Задайте толщину барьеров, размер ямы и температуру. На одной диаграмме можно сравнить ток с потерей когерентности и без неё.':'Задайте размеры канала, затвора и напряжения на стоке и затворе. Рассчитайте профиль алюминия, энергетическую диаграмму и ток стока.'}</p>
    <small>${sources[kind]}</small>
    ${error?'<p class="error">'+esc(error)+'</p>':''}
    <div class="row">${busy?'<span class="qt-tag">Проверка ресурсов и расчёт…</span>':'<button id="qt-go" class="primary">'+icon('play')+' Рассчитать</button><button id="qt-demo">'+(isR?'Пример · 1D, 77 К':'Пример · h = W = 5 нм')+'</button>'}</div></div>`
   if(!busy){
    el('go').onclick=run
    el('demo').onclick=()=>{state[kind]={...initial[kind],...(isR?{dim:1}:{h:5,W:5,vg0:.4,vg:.4,vd:.2})};choose(kind);run()}
   }
   return
  }
  const r=res
  const metrics=isR?[['Первый резонанс, мэВ',r.resonance],['Пик, В',r.peak.v],['j пика, кА/см²',r.peak.j==null?null:r.peak.j/1000],['Пик / долина',r.peak.pvcr]]:
   [['Ток стока, мкА',r.current],['Iᴏɴ / Iᴏꜰꜰ',r.ratio],['SS, мВ/дек',r.ss],['G₀, мкСм',r.g0]]
  const extra=isR?[['Eꜰ, мэВ',r.Ef],['Сдвиг δE, мэВ',r.delta],['Барьер, мэВ',r.barrier],['Долина, В',r.peak.valleyV],['j долины, А/см²',r.peak.valleyJ],['Когерентный пик, В',r.coherentPeak.v]]:
   [['Iᴏɴ, мкА',r.ion],['Iᴏꜰꜰ, мкА',r.ioff],['Предел, мкА',r.imax],['Макс. x',r.xmax],['E₁₀, мэВ',r.e10*1000],['E₁₁, мэВ',r.e11*1000],['E₂₀, мэВ',r.e20*1000],['Затвор, нм',r.w]]
  const warnings=[...(r.warnings||[])]
  if(!isR)warnings.push('Для исходного примера отношение токов отличается от публикации. Прежде чем оценивать утечку, сверьтесь с измерениями и разделом сравнения в docs/QFET.md.')
  dest.innerHTML=`<div class="qt-sum"><div class="row"><b>${isR?'Туннельная структура · '+S.dim+'D':'Канал · Vɢ = '+fmt(S.vg)+' В · Vᴅ = '+fmt(S.vd)+' В'} · ${fmt(S.temp)} К</b><div class="push"></div>
  <button id="qt-json">${icon('export',15)} JSON</button><button id="qt-transfer">${icon('layers',15)} В TMM</button></div>
  <div class="qt-metrics">${metrics.map(([n,v])=>`<div><small>${n}</small><b>${fmt(v)}</b></div>`).join('')}</div></div>
  <div class="qt-note">${isR?'В оптику передаются два барьера и яма.':'В TMM передаётся плоское приближение профиля Al без контактов, затвора и боковых границ.'} Оптические константы берутся независимо от температуры и тока.</div>
  <div class="qt-grid"></div><div class="qt-box"><div class="qt-extra">${extra.map(([a,b])=>`<span>${a}<b>${fmt(b)}</b></span>`).join('')}</div>
  <p>${sources[kind]} Независимый расчёт. Допущения и сравнение с публикацией приведены в docs/${isR?'RTD':'QFET'}.md.</p></div>`
  if(warnings.length)dest.querySelector('.qt-note').insertAdjacentHTML('beforebegin','<div class="qt-warn">'+warnings.map(esc).join('<br>')+'</div>')
  el('json').onclick=()=>download(kind+'-result.json',JSON.stringify({input:S,source:sources[kind],result:r},null,2))
  el('transfer').onclick=transfer
  const series=(name,rows,labels,cols,log=false)=>({name,labels,rows:rows.map(row=>[row[cols[0]],...cols.slice(1).map(k=>log?(row[k]>0?Math.log10(row[k]):null):row[k])])})
  function card(key,unit,opts){
   const box=document.createElement('div')
   box.className='qt-box'
   box.innerHTML=`<div class="row">${opts.length===1?`<h3>${opts[0].name}</h3>`:`<select aria-label="График ${key}">${opts.map((a,i)=>opt(i,a.name,false)).join('')}</select>`}<div class="push"></div><button title="Выгрузить точки графика" data-csv="${key}">${icon('export',14)} CSV</button></div>
   <div class="qt-chart"></div><div class="qt-key"></div>`
   dest.querySelector('.qt-grid').append(box)
   const select=box.querySelector('select'),line=box.querySelector('.qt-key')
   function redraw(){
    const a=opts[+(select?.value||0)]
    chart(box.querySelector('.qt-chart'),a.rows,a.labels,false,z=>line.innerHTML=`<b>${fmt(z[0])} ${unit}</b> ${legend(a.labels,z.slice(1).map(fmt))}`,unit)
    box.querySelector('button').onclick=()=>csv(kind+'-'+key+'-'+a.name,[key+' ('+unit+')',...a.labels.map(n=>n+' · '+a.name)],a.rows)
   }
   if(select)select.onchange=redraw
   redraw()
  }
  if(isR){
   const d=r.spectrum
   card('U','В',[series('Плотность тока, А/см²',r.iv,['Расчёт','Когерентно'],['v','j','coherent']),series('lg(j / [А/см²])',r.iv,['Расчёт','Когерентно'],['v','j','coherent'],true)])
   card('E','мэВ',[series('Прохождение электронов',d,['T','Tg','Tэфф'],['energy','T','Tg','Teff']),series('Отражение электронов',d,['R','Rg'],['energy','R','Rg'])])
   card('U','В',[series('dj/dU, А/(см²·В)',r.iv,['dj/dU'],['v','derivative'])])
   card('E','мэВ',[series('Длина когерентности, нм',d,['L'],['energy','L']),series('Тепло и фононы, нм',d,['L₁','L₂'],['energy','L1','L2']),series('Примеси и границы, нм',d,['L₃','L₄'],['energy','L3','L4'])])
  }else{
   const vd=['Vɢ '+fmt(S.vg),'Vɢ 0','Vɢ₀ '+fmt(S.vg0)],vg=['Vᴅ '+fmt(S.vd),'Vᴅ 0,08','Vᴅ 0,5']
   function curves(key,rows,labels,volts){
    const idx=[0,1,2,3].filter(i=>!i||volts.indexOf(volts[i-1])===i-1),names=idx.slice(1).map(i=>labels[i-1]+' В')
    card(key,'В',[series('Ток по '+(key==='VD'?'Vᴅ':'Vɢ')+', мкА',rows,names,idx),series('lg(I / мкА)',rows,names,idx,true)])
   }
   curves('VD',r.drain,vd,[S.vg,0,S.vg0]);curves('VG',r.gate,vg,[S.vd,.08,.5])
   card('z','нм',[series('Потенциальная энергия, эВ',r.profile,['U','uφ','ΔEΓΓ'],[0,2,3,4]),series('Доля алюминия',r.profile,['x'],[0,1]),series('Энергия подзоны, эВ',r.profile,['E₁₀'],[0,5])])
   card('Ek','эВ',[series('Прохождение и отражение',r.energy,['T','R'],[0,1,2]),series('Заполнение состояний',r.energy,['Исток','Сток'],[0,3,4]),series('Вклад в ток, мкА/эВ',r.energy,['dI/dE'],[0,5])])
  }
 }
 return {open}
}

