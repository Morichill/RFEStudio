import {$,esc,num,pct,icon,api,toast,dialog,csv,table,legend,chart} from './common.js'

const labels={
 slab:'Пластина · T и R',film:'Тонкая плёнка · T и R',
 alpha:'Одна граница · α и R',ellipsometry:'Полупространство · Ψ и Δ'
}
const about={
 slab:'Однородная пластина в воздухе. Толщина известна, интерференционные полосы усреднены. Учитываются многократные отражения.',
 film:'Одна однородная плёнка известной толщины. Свет падает из воздуха со стороны плёнки. Для свободной плёнки задайте воздух вместо подложки.',
 alpha:'Коэффициент объёмного поглощения α в см⁻¹ и отражение только передней грани при нормальном падении. Оптическая плотность D = −lg T требует отдельного пересчёта.',
 ellipsometry:'Однородный изотропный образец с одной гладкой границей. Атмосфера принята за воздух. На слоистом образце получатся лишь псевдоконстанты.'
}
const headers={slab:'λ, T, R',film:'λ, T, R',alpha:'λ, α, R',ellipsometry:'λ, Ψ, Δ'}
const val=k=>$('iv'+k).value
const set=(k,v)=>$('iv'+k).value=v
const asNum=k=>{
 let x=val(k)
 if(!x.trim()||!Number.isFinite(+x))throw Error('Заполните числовые поля модели.')
 return +x
}
const show=(k,b)=>$('iv'+k).hidden=!b
const numInput=(k,title,init)=>`<label>${title}<input type="number" step="any" id="iv${k}" value="${init}"></label>`
const sel=(k,title,list)=>`<label>${title}<select id="iv${k}">${list.map(([id,text])=>`<option value="${esc(id)}">${esc(text)}</option>`).join('')}</select></label>`
const pair=(a,b)=>'<div class="pair">'+a+b+'</div>'
const scaleField=sel('scale','Шкала T, R',[[1,'Доли единицы'],[100,'Проценты']])
const fmt=(x,n=6)=>x!=null?Number(x.toPrecision(n)).toString().replace('.',','):'—'
const light=x=>x>0?'+'+fmt(x):fmt(x)

function readTable(text,expected){
 let hasA=false
 const rows=[]
 for(const [i,l] of text.replace(/^\uFEFF/,'').split(/\r?\n/).entries()){
  const s=l.split('#')[0].trim()
  if(!s)continue
  if(!rows.length&&!/^[\d+.,-]/.test(s)){
   if(expected===3&&/^\S+?[;,\s]+T[;,\s]+R[;,\s]+A$/i.test(s))hasA=true
   continue
  }
  const p=(/[;\t]/.test(s)?s.split(/[;\t]/).map(v=>v.trim().replace(',','.')):s.split(/\s*,\s*|\s+/)).map(v=>v===''?NaN:Number(v))
  if(hasA&&p.length===4)p.pop()
  if(p.length!==expected||p.some(x=>!Number.isFinite(x)))throw Error('Строка '+(i+1)+'. Ожидается числовых столбцов — '+expected+'.')
  rows.push(p)
 }
 if(rows.length<2||rows.length>5001)throw Error('Загрузите от 2 до 5001 спектральной точки.')
 rows.sort((a,b)=>a[0]-b[0])
 if(rows.some((r,i)=>r[0]<=0||i>0&&r[0]===rows[i-1][0]))throw Error('Длины волн должны быть положительными и разными.')
 return rows
}
export function parseInverse(text,mode,unit,scale,flip=false){
 const rows=readTable(text,3)
 for(let p of rows){
  if(flip)[p[1],p[2]]=[p[2],p[1]]
  p[0]*=unit
  if(mode==='slab'||mode==='film')p[1]/=scale
  if(mode!=='ellipsometry')p[2]/=scale
 }
 return rows
}
export function joinTR(t,r){
 const T=readTable(t,2),R=readTable(r,2)
 let j=0,interpolated=0
 const rows=T.filter(([w])=>w>=R[0][0]&&w<=R.at(-1)[0]).map(([w,t])=>{
   while(j<R.length-2&&R[j+1][0]<w)j++
   const [x,a]=R[j],[y,b]=R[j+1]
   if(w!==x&&w!==y)interpolated++
   return [w,t,a+(b-a)*(w-x)/(y-x)]
 })
 if(rows.length<2)throw Error('На общем диапазоне файлов нужны минимум две точки T.')
 return {rows,interpolated,discarded:T.length-rows.length}
}

function demo(){
 const rows=[]
 for(let w=400;w<=800;w+=5){
  const n=1.48+.012*(550/w)**2,k=1.8e-6+3e-6*Math.exp(-((w-560)**2)/2400)
  const r=((n-1)**2+k*k)/((n+1)**2+k*k)
  const p=Math.exp(-4*Math.PI*1e6*k/w)
  const t=(1-r)**2*(1+(k/n)**2)*p/(1-(r*p)**2)
  rows.push([w,t,r*(1+t*p)])
 }
 return 'lambda_nm;T;R\n'+rows.map(a=>a.join(';')).join('\n')
}

export function createInverse(container,{getCustom,add,getProject,getResult,getMaterial}){
 let result=null,measure=[],data=null,sourceName='',generation=0,sourceData='',mounted=false,subs={}
 function open(){
  if(!mounted)mount()
  let previous=val('sub')
  subs={constant:{name:'Постоянные n и k'},air:{name:'Воздух · свободная плёнка'},'main/SiO2/Malitson':{name:'SiO₂ · Malitson'},'glass/soda-lime/Rubin-clear':{name:'Оконное стекло · Rubin'},'specs/SCHOTT-optical/N-BK7':{name:'SCHOTT · N-BK7'}}
  for(const [i,l] of getProject().layers.entries()){
   const mat=getMaterial(l.mat)
   subs['p'+i]={name:'Из модели · '+l.name,mat}
  }
  for(const m of Object.values(getCustom()).filter(m=>m.id.startsWith('user:')))subs[m.id]={name:'Мои данные · '+m.name,mat:m}
  $('ivsub').innerHTML=Object.entries(subs).map(([v,d])=>`<option value="${esc(v)}">${esc(d.name)}</option>`).join('')
  if(Object.hasOwn(subs,previous))set('sub',previous)
  if(previous&&previous!==val('sub'))invalidate()
  refresh()
 }
 function mount(){
  mounted=true
  container.innerHTML=`<style>
  .ivPanel{padding:18px 22px;background:var(--bg);height:100%;display:flex;flex-direction:column;gap:14px}
  .ivBody{display:grid;grid-template-columns:clamp(312px,29vw,420px) minmax(0,1fr);gap:14px;min-height:0;flex:1}
  .ivSide,.ivMain{border:1px solid var(--line);border-radius:11px;background:white;min-width:0;overflow:auto;padding:16px 18px}
  .ivSide .block{padding:11px 0}.ivSide .block:first-child{padding-top:0}
  .ivPanel .row{flex-wrap:wrap}.ivPanel .ivMain h3{margin:4px 0 7px}.ivPanel .ivMain p{margin:8px 0}
  .ivPanel input[type=file]{padding:4px;font-size:12px}.ivPanel textarea{padding:9px 10px;width:100%;font:12px/1.5 Consolas,monospace;border:1px solid var(--line);border-radius:6px;resize:vertical;min-height:68px;color:var(--ink)}
  .ivPanel textarea:focus{outline:2px solid #5997f9}.ivPanel .ivLegend{min-height:26px;gap:15px}
  .ivPanel .plot{height:clamp(190px,29vh,315px)}.ivPanel .ivCards{margin:12px 0}.ivPanel .ivCards b{font-size:16px}
  .ivPanel .ivIntro{max-width:660px;margin:6vh auto;padding:10px 24px}.ivPanel .ivIntro h2{margin-bottom:13px}
  .ivPanel .ivIntro p{line-height:1.55}.ivPanel .ivIntro .block{margin-top:16px}
  .ivPanel .ivError{background:#ffedef;color:#95243d;white-space:pre-line;padding:10px;border-radius:6px}
  .ivPanel .ivScroll{max-height:320px;overflow:auto}.ivPanel .ivParams{display:grid;gap:10px}
  </style><div class="ivPanel">
  <div class="row"><h1>Восстановление n и k</h1><span class="push"></span><button id="ivdemo">${icon('grid')}Пример пластины</button><button id="ivfrom">Из модели</button><button id="ivgo" class="primary">${icon('play')}Восстановить</button></div>
  <div class="ivBody"><div class="ivSide" id="ivside">
  <div class="block">${sel('mode','Образец и измерения',Object.entries(labels))}<div class="hint" id="ivhelp"></div>
  <input type="file" id="ivfile" accept=".txt,.csv,.tsv,.dat">
  <button id="ivpair">Два отдельных файла T и R</button>
  <div class="row"><label for="ivtext" id="ivheaders"></label><span class="push"></span><label class="check" id="ivswap"><input type="checkbox" id="ivflip">R перед T</label></div>
  <textarea id="ivtext" spellcheck="false" rows="4" placeholder="λ;T;R"></textarea>
  <div class="hint">Вставьте таблицу или откройте CSV, TXT, DAT. Разделитель — точка с запятой, табуляция, пробел или запятая. Для десятичной запятой используйте «;» или табуляцию.</div>
  ${pair(sel('unit','Длина волны',[[1,'нм'],[1000,'мкм'],[.1,'Å'],[1e9,'м']]),'<div id="ivscaleBox">'+scaleField+'</div>')}</div>
  <div class="block" id="ivthickness">${pair(numInput('d','Толщина образца',1),sel('dunit','Единицы',[[1e6,'мм'],[1000,'мкм'],[1,'нм']]))}
  ${numInput('tol','Допуск T и R, процентных пунктов',0.2)}</div>
  <div class="block" id="ivbranchBox">${sel('branch','Корень уравнения Френеля',[['high','Больший n'],['low','Меньший n']])}</div>
  <div class="block" id="ivangleBox">${numInput('angle','Угол падения от нормали, °',70)}</div>
  <div class="block" id="ivfilm">
  <span class="kicker">Подложка</span>${sel('sub','Материал',[])}
  <div id="ivsubBox">${pair(numInput('ns','n подложки',1.5),numInput('ks','k подложки',0))}</div>
  <div id="ivrearBox" class="ivParams"><label class="check"><input type="checkbox" id="ivrear"> Учитывать заднюю грань</label>
  <div id="ivdsBox">${numInput('ds','Толщина подложки, мм',1)}</div><p class="hint" id="ivrearText"></p></div>
  <span class="kicker">Поиск ветви</span>${pair(numInput('n0','Начальное n',1.8),numInput('k0','Начальное k',.03))}
  ${pair(numInput('nmin','Минимум n',1),numInput('nmax','Максимум n',4))}
  ${pair(numInput('kmax','Максимум k',3),numInput('smooth','Вес гладкости',.2))}
  ${numInput('curvature','Масштаб второй разности n, k',0)}
  <p class="hint">0 отключает регуляризацию. Для сглаживания начните с 0,001. Уменьшение положительного значения усиливает сглаживание.</p>
  <p class="hint">Начальную пару задайте на самой короткой длине волны. Попробуйте несколько вариантов и проверьте остатки.</p></div>
  </div>
  <div class="ivMain" id="ivmain"><div id="iverror" class="ivError" hidden></div>
  <div id="ivintro" class="ivIntro"><span class="kicker">Обратная задача</span><h2>Начните с двух измеренных величин</h2>
  <p>Для пластины или плёнки нужны спектры абсолютного пропускания T и отражения R, полученные при нормальном падении, и известная толщина. По одному T одновременно определить n и k в общем случае нельзя.</p>
  <p>Доступны также пары «коэффициент поглощения α и отражение» и «эллипсометрические углы Ψ и Δ». Для многослойных образцов и структур с рассеянием упрощённые модели могут дать ошибочные константы.</p>
  <div class="block"><h3>Проверка на примере</h3><p class="hint">Откройте синтетический спектр пластины толщиной 1 мм. При 550 нм эталонные значения равны n = 1,492 и k ≈ 4,68 × 10⁻⁶. Переключите график на k, чтобы увидеть полосу поглощения.</p><button id="ivtry">Загрузить и рассчитать пример</button></div>
  <p class="hint">Методика, контрольные данные и ограничения приведены в docs/Inverse.md.</p></div>
  <div id="ivout" hidden>
  <div class="row"><h2>Оптические константы</h2><span class="push"></span><button id="ivexport">CSV n, k</button><button id="ivreport">Диагностика</button><button id="ivstore" class="primary">В библиотеку</button></div>
  <div id="ivstats" class="stats ivCards"></div>
  <div id="ivtabs" class="row seg"></div><div class="row ivLegend" id="ivlegend"></div><div class="plot" id="ivplot"></div>
  <div id="ivwarn"></div><h3>Результаты по длинам волн</h3><div id="ivtable"></div>
  </div></div></div></div>`
  $('ivmode').onchange=()=>{
   if(val('mode')==='film'){set('dunit',1);set('d',120)}
   if(val('mode')==='slab'){set('dunit',1e6);set('d',1)}
   invalidate();refresh()
  }
  $('ivside').addEventListener('input',e=>{
   if(e.target.id==='ivtext')sourceName='Ручной ввод'
   invalidate()
  })
  $('ivside').addEventListener('change',()=>refresh())
  $('ivfile').onchange=async e=>{
   try{
    const f=e.target.files[0];if(!f)return
    if(f.size>4000000)throw Error('Файл превышает 4 МБ. Для расчёта выберите до 5001 точки.')
    set('text',await f.text());sourceName=f.name;invalidate()
   }catch(e){issue(e.message)}finally{e.target.value=''}
  }
  $('ivpair').onclick=()=>{
   dialog('Объединить спектры T и R',`<div class="block">
    <p>Нужны два файла с одинаковыми единицами длины волны и шкалой долей или процентов. Сетка T сохраняется в пределах общего диапазона. R при необходимости интерполируется линейно.</p>
    <label>λ и T<input type="file" id="ivT" accept=".txt,.csv,.tsv,.dat"></label>
    <label>λ и R<input type="file" id="ivR" accept=".txt,.csv,.tsv,.dat"></label>
    <p class="error" id="ivpairError"></p>
    <button id="ivjoin" class="primary">Объединить</button></div>`)
   $('ivjoin').onclick=async()=>{
    try{
     const T=$('ivT').files[0],R=$('ivR').files[0]
     if(!T||!R)throw Error('Укажите оба файла.')
     if(T.size>4000000||R.size>4000000)throw Error('Каждый файл должен быть меньше 4 МБ.')
     const q=joinTR(await T.text(),await R.text())
     sourceName=T.name+' + '+R.name+' · линейная интерполяция R, точек '+q.interpolated
     set('text',q.rows.map(r=>r.join(';')).join('\n'));$('ivflip').checked=false;invalidate();refresh()
     $('dialog').close()
     toast('Общих точек '+q.rows.length+'. Интерполировано R — '+q.interpolated+'. Отброшено точек T — '+q.discarded+'. Проверьте шкалу и единицы.')
    }catch(e){$('ivpairError').textContent=e.message}
   }
  }
  $('ivfrom').onclick=()=>{
   const r=getResult()
   if(!r?.done||r.error||r.rows?.length<2)return issue('Сначала завершите расчёт минимум двух спектральных точек на вкладке модели.')
   const p=getProject(),l=p.layers[0]
   if(p.layers.length!==1||l.shape!=='film')return issue('Поддерживается перенос однородного однослойного образца. Для плёнки на подложке введите T и R отдельно и укажите параметры подложки.')
   set('mode',l.incoherent?'slab':'film');set('d',l.thickness);set('dunit',1);set('sub','air')
   set('text',r.rows.map(a=>[a.wavelength,a.T,a.R].join(';')).join('\n'))
   set('scale',1);set('unit',1);$('ivflip').checked=false;sourceName='Модель · '+p.name
   if(l.mat?.id==='constant'){set('n0',l.mat.n);set('k0',l.mat.k)}
   invalidate();refresh()
  }
  $('ivdemo').onclick=$('ivtry').onclick=()=>{
   set('mode','slab');set('d',1);set('dunit',1e6);set('unit',1);set('scale',1);set('branch','high');set('tol',.2)
   $('ivflip').checked=false;set('text',demo());sourceName='Синтетическая пластина';invalidate();refresh();run()
  }
  $('ivgo').onclick=run
  $('ivexport').onclick=()=>csv('Reconstructed_nk',['lambda_nm','n','k'],result.rows)
  $('ivreport').onclick=()=>csv('Inverse_diagnostics',report().head,report().rows)
  $('ivstore').onclick=store
 }
 function refresh(){
  const m=val('mode'),tr=['film','slab'].includes(m)
  $('ivhelp').textContent=about[m]
  $('ivheaders').textContent=tr&&$('ivflip').checked?'λ, R, T':headers[m]
  $('ivtext').placeholder=$('ivheaders').textContent.replaceAll(', ',';')
  show('pair',tr);show('swap',tr);show('thickness',tr);show('branchBox',m==='slab'||m==='alpha');show('angleBox',m==='ellipsometry');show('film',m==='film');show('scaleBox',m!=='ellipsometry')
  show('subBox',val('sub')==='constant');show('rearBox',val('sub')!=='air');show('dsBox',$('ivrear').checked)
  $('ivrearText').textContent=$('ivrear').checked?'Фаза в толстой подложке усредняется. На вход подайте спектры всего образца.':'Подложка считается полубесконечной. T относится к потоку на входе в подложку.'
 }
 function issue(msg){show('error',true);$('iverror').textContent=msg;$('ivmain').scrollTop=0}
 function invalidate(){generation++;result=null;show('out',false);show('intro',true);show('error',false)}
 async function run(){
  invalidate()
  const token=generation
  try{
   const mode=val('mode'),tr=mode==='slab'||mode==='film'
   measure=parseInverse(val('text'),mode,asNum('unit'),asNum('scale'),tr&&$('ivflip').checked)
   data={mode,rows:measure,branch:val('branch')}
   if(tr)Object.assign(data,{thickness:asNum('d')*asNum('dunit'),tolerance:asNum('tol')/100})
   if(mode==='ellipsometry')data.angle=asNum('angle')
   if(mode==='film'){
    const sub=val('sub')
    data.substrate=sub==='air'?{id:'constant',n:1,k:0}:sub==='constant'?{id:'constant',n:asNum('ns'),k:asNum('ks')}:subs[sub].mat||getMaterial(sub)
    data.substrateThickness=sub!=='air'&&$('ivrear').checked?asNum('ds')*1e6:0
    if(sub!=='air'&&$('ivrear').checked&&data.substrateThickness<=0)throw Error('Укажите положительную толщину подложки.')
    for(const k of ['n0','k0','nmin','nmax','kmax','smooth','curvature'])data[k]=asNum(k)
   }
   $('ivgo').disabled=true;$('ivgo').textContent='Расчёт…'
   const response=await api('inverse',data)
   if(token!==generation)return
   result=response;sourceData=sourceName||'Таблица измерений'
   display()
  }catch(e){if(token===generation)issue(e.message)}
  finally{$('ivgo').disabled=false;$('ivgo').innerHTML=icon('play')+'Восстановить'}
 }


 function display(){
  show('intro',false);show('out',true);$('ivmain').scrollTop=0
  const rr=result.rows,hasTr=result.rmseT!=null
  const metrics=[['Длины волн, нм',num(rr[0][0])+'–'+num(rr.at(-1)[0])]]
  if(hasTr)metrics.push(['СКО по T, п. п.',fmt(result.rmseT*100,4)],['СКО по R, п. п.',fmt(result.rmseR*100,4)])
  else metrics.push(['Значения n',range(1)],['Значения k',range(2)])
  function range(i){const v=rr.map(r=>r[i]);return fmt(Math.min(...v),4)+'…'+fmt(Math.max(...v),4)}
  $('ivstats').innerHTML=metrics.map(([k,v])=>`<div><small>${k}</small><b>${v}</b></div>`).join('')
  const plots=[['nk','n и k'],['n','n'],['k','k']]
  if(hasTr)plots.push(['t','T'],['r','R'],['diff','Остатки'])
  $('ivtabs').innerHTML=plots.map(([id,n])=>`<button data-iv="${id}">${n}</button>`).join('')
  $('ivtabs').querySelectorAll('button').forEach(b=>b.onclick=()=>plot(b.dataset.iv))
  $('ivwarn').innerHTML=result.warnings.map(x=>`<p class="warning">${esc(x)}</p>`).join('')+(hasTr?'<p class="hint">Малая невязка T и R сама по себе не подтверждает точность n и k. Для проверки используйте независимые измерения.</p>':'')
  const rows=rr.map((r,i)=>{
   let cells=r.map(v=>fmt(v,7))
   if(hasTr)cells.push(light(100*(result.prediction[i][1]-measure[i][1])),light(100*(result.prediction[i][2]-measure[i][2])))
   cells.push([result.alternative[i]?'Ветви':'',result.weak[i]?'Чувствительность':'',result.boundary[i]?'Граница':''].filter(Boolean).join(' · ')||'—')
   return cells
  })
  $('ivtable').innerHTML=table(['λ, нм','n','k',...(hasTr?['δT, п. п.','δR, п. п.']:[]),'Диагностика'],rows)
  plot('nk')
 }
 function plot(key){
  $('ivtabs').querySelectorAll('button').forEach(b=>b.classList.toggle('active',key===b.dataset.iv))
  const ratio=['t','r'].includes(key)
  const names={nk:['n','k'],n:['n'],k:['k'],t:['T изм.','T расч.'],r:['R изм.','R расч.'],diff:['δT, п. п.','δR, п. п.']}[key]
  const points=result.rows.map(([w,n,k],i)=>{
   if(key==='nk')return [w,n,k]
   if(key==='n'||key==='k')return [w,key==='n'?n:k]
   const fit=result.prediction[i],obs=measure[i]
   if(key==='diff')return [w,100*(fit[1]-obs[1]),100*(fit[2]-obs[2])]
   let j=key==='t'?1:2
   return [w,obs[j],fit[j]]
  })
  // Preserve readability for low extinction coefficients and tiny residuals.
  let largest=0
  for(const p of points)for(let y of p.slice(1))largest=Math.max(largest,Math.abs(y))
  let exp=!ratio&&largest>0&&largest<.001?Math.floor(Math.log10(largest)):0
  if(exp)for(const p of points)for(let i=1;i<p.length;i++)p[i]/=10**exp
  chart($('ivplot'),points,names,ratio,r=>$('ivlegend').innerHTML='<b>'+num(r[0],4)+' нм</b>'+legend(names,r.slice(1).map(v=>ratio?pct(v):fmt(v*10**exp)))+(exp?'<small>Ось Y × 10<sup>'+exp+'</sup></small>':''))
 }
 function report(){
  const m=result.mode
  let col=m==='ellipsometry'?['psi_deg','delta_deg']:m==='alpha'?['alpha_cm-1','R']:['T','R']
  const head=['lambda_nm','n','k',...col,...(result.prediction?col.map(s=>s+'_model'):[]),'other_solution','weak_sensitivity','search_boundary']
  const rows=result.rows.map((r,i)=>[...r,...measure[i].slice(1),...(result.prediction?result.prediction[i].slice(1):[]),+result.alternative[i],+result.weak[i],+result.boundary[i]])
  return {head,rows}
 }
 function store(){
  const isRisk=result.mode==='film'&&!!result.warnings.length
  const {rows,substrate,...params}=data
  let source=[sourceData,labels[result.mode],JSON.stringify(params)]
  if(substrate)source.push('Подложка '+(substrate.id==='constant'?JSON.stringify(substrate):substrate.id))
  if(result.rmseT!=null)source.push('СКО T = '+fmt(result.rmseT)+', R = '+fmt(result.rmseR))
  source.push(...result.warnings)
  dialog('Сохранить в библиотеке',`<div class="block">
   <label>Название материала<input id="ivname" maxlength="160" value="${esc(sourceData.replace(/\.[a-z]+$/i,'')+' · n, k')}"></label>
   <label>Библиотека<input id="ivgroup" maxlength="100" value="Восстановленные"></label>
   <label>Описание измерения<input id="ivref" maxlength="400" placeholder="Образец, прибор, условия измерения"></label>
   <p class="hint">Сохранится таблица n и k с параметрами восстановления и диагностикой. Диапазон ${num(rows[0][0])}–${num(rows.at(-1)[0])} нм. Исходные измерения можно скачать отдельно кнопкой «Диагностика».</p>
   ${isRisk?'<p class="warning">У плёнки есть замечания к восстановлению. Проверьте выбранную ветвь перед использованием этих данных.</p>':''}
   <p id="ivsaveError" class="error"></p>
   <button id="ivsave" class="primary">Сохранить таблицу</button></div>`)
  $('ivsave').onclick=async()=>{
   try{
    if(!val('name').trim())throw Error('Введите название материала.')
    await add({id:'user:'+crypto.randomUUID(),name:val('name').trim(),rows:result.rows,source:source.concat(val('ref').trim()).filter(Boolean).join(' · '),group:val('group').trim()||'Восстановленные'})
    $('dialog').close();toast('Таблица сохранена. Откройте «Материалы» и выберите свои данные.')
   }catch(e){$('ivsaveError').textContent=e.message}
  }
 }
 return {open}
}

