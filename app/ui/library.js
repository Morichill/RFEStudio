import {laserReferences} from './laserStudies.js'
import {calHeader,parseSeries,atFluence} from './calibration.js'
import {localCalculation,$,esc,num,icon,toast,dialog,download,table,legend,chart} from './common.js'
const sets=[
 ['Теплоперенос',[['rho','Плотность ρ','кг/м³'],['cp','Теплоёмкость cₚ','Дж/(кг·К)'],['kappa','Теплопроводность κ','Вт/(м·К)'],['Tm','Температура плавления','К']]],
 ['Электрофизика',[['sigma','Проводимость σ','См/м'],['alphaR','ТК сопротивления α','К⁻¹'],['eps_r','Проницаемость εᵣ',''],['Eg','Ширина запрещённой зоны','эВ'],['Ea','Энергия активации','эВ'],['mu_n','Подвижность μₙ','м²/(В·с)'],['mu_p','Подвижность μₚ','м²/(В·с)'],['ni','Собственная концентрация','м⁻³'],['tau_n','Время жизни τₙ','с'],['tau_p','Время жизни τₚ','с']]],
 ['Температурные коэффициенты и условия',[['dn_dT','dn/dT','К⁻¹'],['dk_dT','dk/dT','К⁻¹'],['lambda_ref_nm','Опорная длина волны','нм'],['Tref','Опорная температура','К'],['Tmin','Нижняя граница','К'],['Tmax','Верхняя граница','К']]]
]
const fields=sets.flatMap(a=>a[1])
const kinds={semiconductor:'Полупроводник',dielectric:'Диэлектрик',metal:'Металл',polymer:'Полимер',other:'Другой материал'}
const uid=prefix=>prefix+':'+crypto.randomUUID()
const fmt=x=>!Number.isFinite(x)?'—':Math.abs(x)>=1e5||Math.abs(x)<.001&&x!==0?x.toExponential(4):num(x,7)
const opt=(v,n,c)=>`<option value="${esc(v)}" ${v===c?'selected':''}>${esc(n)}</option>`
const btn=(id,t,primary=false)=>`<button id="${id}" class="${primary?'primary':''}">${t}</button>`
const inp=(id,title,val='',type='text')=>`<label>${title}<input id="${id}" value="${esc(val)}" type="${type}" ${type==='number'?'step="any"':''}></label>`
const type=d=>d.id.startsWith('unit:')?'glass':d.id.startsWith('user:')?'nk':'phys'
const listFor=(a,c)=>a.map(v=>opt(v,v,c)).join('')
const tag=d=>type(d)==='phys'?kinds[d.kind]||d.kind:type(d)==='glass'?'Спектр T, R':'Оптика n, k'
const sources=d=>Array.isArray(d.sources)?d.sources:[]
function check(d){
 if(typeof d.name!=='string'||!d.name.trim())throw Error('Укажите название образца')
 if(type(d)==='phys'){
  if(!fields.some(([k])=>Number.isFinite(d[k])))throw Error(d.name+' — нет числовых свойств')
  for(let [k,label] of fields)if(d[k]!=null&&(!Number.isFinite(d[k])||(!['dn_dT','dk_dT','alphaR'].includes(k)&&(k==='sigma'?d[k]<0:d[k]<=0))))throw Error('Недопустимое значение «'+label+'»')
  if(d.intrinsic!=null&&typeof d.intrinsic!=='boolean')throw Error('Проверьте флаг собственной проводимости')
  const t=d.thermo_pair
  if(t&&!(typeof t.cold==='string'&&typeof t.hot==='string'&&Number.isFinite(t.T1)&&Number.isFinite(t.T2)&&t.T1>0&&t.T2>t.T1))throw Error('Проверьте опорные спектры')
  if(d.Tmin!=null&&d.Tmax!=null&&d.Tmin>d.Tmax)throw Error('Неверные границы температуры')
  if(!sources(d).every(x=>x&&Array.isArray(x.fields)&&x.fields.every(t=>typeof t==='string')&&typeof x.title==='string'))throw Error('Проверьте источники свойств')
 }else{
  let unit=type(d)==='glass'
  if(!Array.isArray(d.rows)||d.rows.length<2||d.rows.length>100000||d.rows.some((a,i)=>!Array.isArray(a)||a.length!==(unit?4:3)||a.some(x=>!Number.isFinite(x)||x<0)||!a[0]||(!unit&&!a[1])||(i&&a[0]<=d.rows[i-1][0])))throw Error('Проверьте строки спектра '+d.name)
 }
}
export function parsePhysicsCSV(text,source){
 let lines=text.replace(/^\uFEFF/,'').split(/\r?\n/).filter(t=>t.trim()&&!t.trim().startsWith('#'))
 if(lines.length<2)throw Error('Нужны заголовок и строки параметров')
 let sep=lines[0].includes(';')?';':lines[0].includes('\t')?'\t':','
 const names=lines.shift().split(sep).map(x=>x.trim())
 if(new Set(names).size!==names.length)throw Error('Повторяются заголовки столбцов')
 const flags=['intrinsic','name','formula','kind','notes','source','url','group']
 const keys=fields.map(a=>a[0])
 if(!names.includes('name')||!names.some(k=>keys.includes(k)))throw Error('Примените заголовок из шаблона CSV')
 for(let n of names)if(![...flags,...keys].includes(n))throw Error('Неизвестный столбец '+n)
 return lines.map((row,i)=>{
  let v=row.split(sep).map(s=>s.trim())
  if(v.length!==names.length)throw Error('Проверьте строку '+(i+2)+'. Не используйте разделитель внутри поля.')
  let m={id:uid('phys'),kind:'other'}
  names.forEach((n,j)=>{if(v[j])m[n]=keys.includes(n)?Number(v[j].replace(',','.')):v[j]})
  if(m.intrinsic!=null){
   if(!/^(true|false|1|0)$/i.test(m.intrinsic))throw Error('В колонке intrinsic укажите 0 или 1')
   m.intrinsic=/^(1|true)$/i.test(m.intrinsic)
  }
  if(!Object.hasOwn(kinds,m.kind))throw Error('Неверный тип '+m.kind)
  m.sources=[{fields:keys.filter(k=>m[k]!=null),title:m.source||source,url:m.url||''}]
  check(m);return m
 })
}
export function createLibrary(root,ctx){
 let group='',id='',filter='',q='',index=0
 const phys=ctx.getPhysics, own=ctx.getOwn, mats=ctx.getCustom, groups=ctx.getGroups
 const isOwn=d=>/^(phys|unit|user):/.test(d.id)
 const defaultGroup=()=>groups().includes(group)?group:groups()[0]
 function records(){return [...Object.values(mats()).reverse(),...phys()]}
 function commit(m=mats(),ph=own(),gs=groups()){
  const all=[...new Set([...gs,...Object.values(m).map(x=>x.group),...ph.map(x=>x.group)].filter(x=>typeof x==='string'&&x.trim()))]
  ctx.commitLibrary(m,ph,all.length?all:['Мои материалы'])
 }
 function open(){
  let target=ctx.getTarget();index=target?.i??ctx.getLayer()
  if(target){id=target.focus||'';group='';filter='phys';q=''}
  else{group='';filter='';q='';id=ctx.getProject().layers[index]?.physics||id||'si'}
  render()
 }
 function render(){
  root.innerHTML=`<div class="ws-bar"><h1>Библиотеки</h1><span class="push"></span>${btn('libWaves','Волны и порты')}${btn('libModels','Модели лазера')}${btn('libAfter','После лазера')}${btn('libNewGroup','+ Коллекция')}${btn('libNew','+ Свойства',true)}${btn('libImport','Импорт')}${btn('libSave','Экспорт JSON')}${btn('libBack',icon('prev')+' Назад')}</div>
  <div class="ws-layout"><aside class="ws-card" id="libList"><div class="row"><select id="libGroup">${opt('','Все коллекции',group)}${opt('builtin','Справочные данные',group)}${listFor(groups(),group)}</select><button title="Переименовать коллекцию" id="libRename" class="icon" ${groups().includes(group)?'':'disabled'}>•••</button></div>
  <div class="seg">${[['','Все'],['phys','Свойства'],['nk','n, k'],['glass','T, R']].map(([v,n])=>`<button data-lf="${v}" class="${filter===v?'active':''}">${n}</button>`).join('')}</div>
  <input id="libQ" placeholder="Поиск по названию или формуле" value="${esc(q)}"><small id="libCount"></small><div id="libResults"></div>
  <div class="hint">Полный каталог n, k открыт во вкладке «Материалы». Здесь собраны собственные спектры и данные для тепловых и электрических расчётов.</div></aside><div id="libDetail" class="ws-card"></div></div>`
  $('libModels').onclick=laserReferences
  $('libWaves').onclick=()=>dialog('Волны и порты',`
   <h3>Как сравнить расчёты RCWA и Meep</h3>
   <p>Откройте «3D CAD → Анализ 3D → Пример ИК-поглотителя». Запустите RCWA, закрепите спектр и повторите расчёт с другим числом гармоник или в режиме Флоке. Выберите ось, порядок (m, n) и канал Rs, Rp, Ts или Tp.</p>
   <p>В воздухе мощность порядка Rₘₙ = |rₛ|² + |rₚ|², аналогично для Tₘₙ. В RCWA A = 1 − ΣRₘₙ − ΣTₘₙ. В Meep A определяется по потокам. Плоскости R и T отсчитываются в нм от передней границы.</p>
   <p>Для совпавших точек ΔA = 100(A − A₀) в процентных пунктах. |ΔS| — модуль разности комплексных амплитуд. Проверьте геометрию, материалы и плоскости отсчёта. Изменение при одном уточнении ещё не доказывает сходимость.</p>
   <p><a href="https://doi.org/10.1016/j.cpc.2012.04.026" target="_blank" rel="noopener noreferrer">Liu и Fan · RCWA</a> ·
   <a href="https://meep.readthedocs.io/en/latest/Mode_Decomposition/" target="_blank" rel="noopener noreferrer">Meep · нормировка мод</a></p>
   <h3>Память на мелкой сетке Йи</h3>
   <p>Для сравнения поглощения и комплексных порядков выберите «Только спектр, без карты поля» и проверьте ресурсы. Инструмент проверки полной решётки Meep разделяет сетку на блоки по границам материалов. Размеры ячеек Йи, материалы и плоскости портов остаются прежними.</p>
   <p><a href="https://github.com/Morichill/RFEStudio/blob/main/docs/MeepInterfaceMemory.md" target="_blank" rel="noopener noreferrer">Проверка памяти и сравнение с RCWA</a> ·
   <a href="https://doi.org/10.1016/j.cpc.2009.11.008" target="_blank" rel="noopener noreferrer">Oskooi и др. · структура данных Meep</a></p>
   <h3>Как проверить Touchstone</h3>
   <p>В разделе «Радиофизика» откройте «Проверка матрицы S». При единичной суммарной мощности когерентной подачи на оба порта остаток 1 − ‖Sa‖² лежит между 1 − σ²ₘₐₓ и 1 − σ²ₘᵢₙ. Здесь σ — сингулярные числа матрицы S. Для взаимного образца S₁₂ = S₂₁ при согласованной нормировке волн.</p>
   <p>Учитываются только частоты файла и положительные действительные опорные сопротивления. Остаток включает мощность во всех неучтённых каналах. Порог 10⁻⁹ служит для численного контроля. Неопределённость прибора оценивайте отдельно.</p>
   <p><a href="https://doi.org/10.1103/PhysRevB.108.155418" target="_blank" rel="noopener noreferrer">Guo и др. · сингулярные числа и когерентное поглощение</a> ·
   <a href="https://ibis.org/touchstone_ver2.0/" target="_blank" rel="noopener noreferrer">Спецификация Touchstone</a></p>
   <h3>Поляризация и сверка с прибором</h3>
   <p>Матрицы Джонса показывают выход в s и p для каждого порядка. Диапазон поглощения задают собственные значения I − Σ(Jᵣ†Jᵣ + Jₜ†Jₜ). Для сверки с прибором передайте нулевой порядок исходной поляризации и укажите соглашение о фазе и плоскости отсчёта.</p>
   <p><a href="https://doi.org/10.1364/JOSAA.24.002880" target="_blank" rel="noopener noreferrer">Schuster и др. · векторный расчёт решёток</a> ·
   <a href="https://eprints.whiterose.ac.uk/id/eprint/113948/" target="_blank" rel="noopener noreferrer">Naftaly и др. · метрология фазы в ТГц</a></p>
   <h3>Плоскости портов и отражения во времени</h3>
   <p>Перенос плоскости исключает задержку согласованного участка без потерь. При равном шаге Δf полосное преобразование показывает задержки в пределах периода 1/Δf. Окно Ханна подавляет боковые лепестки и расширяет основной.</p>
   <p><a href="https://doi.org/10.1109/TMTT.1965.1125964" target="_blank" rel="noopener noreferrer">Kurokawa · волны мощности</a> ·
   <a href="https://doi.org/10.1109/PROC.1978.10837" target="_blank" rel="noopener noreferrer">Harris · окна ДПФ</a></p>`,720)
  $('libBack').onclick=ctx.returnToProject
  $('libGroup').onchange=e=>{group=e.target.value;q='';filter='';id='';render()}
  $('libAfter').onclick=()=>afterLaser()
  $('libNewGroup').onclick=()=>nameGroup(false)
  $('libRename').onclick=()=>nameGroup(true)
  $('libNew').onclick=()=>editPhysics()
  $('libSave').onclick=exportLib;$('libImport').onclick=importLib
  $('libQ').oninput=e=>{q=e.target.value;list()}
  root.querySelectorAll('[data-lf]').forEach(b=>b.onclick=()=>{filter=b.dataset.lf;q='';render()})
  list()
 }
 function list(){
  let rs=records().filter(d=>(!group||(group==='builtin'?!isOwn(d):(d.group||groups()[0])===group&&isOwn(d)))&&(!filter||type(d)===filter)&&[d.name,d.id,d.formula,d.group,d.kind].join(' ').normalize('NFKC').toLowerCase().includes(q.trim().normalize('NFKC').toLowerCase()))
  $('libCount').textContent='Записей в выборке — '+rs.length
  $('libResults').innerHTML=rs.map((d,i)=>`<button data-li="${i}" class="match">${esc(d.name)}<small>${esc(tag(d))} · ${esc(isOwn(d)?d.group||groups()[0]:d.formula||d.id)}</small></button>`).join('')
  let selected=Math.max(0,rs.findIndex(d=>d.id===id))
  root.querySelectorAll('[data-li]').forEach(b=>b.onclick=()=>{
   id=rs[+b.dataset.li].id
   root.querySelectorAll('[data-li]').forEach(a=>a.classList.toggle('active',a===b))
   detail(rs[+b.dataset.li])
  })
  let b=root.querySelector('[data-li="'+selected+'"]')
  if(b){b.click();b.scrollIntoView({block:'nearest'})}
  else $('libDetail').innerHTML='<div class="empty">Выборка пуста. Добавьте свойства или импортируйте спектр.</div>'
 }
 function detail(d){
  $('userPlot')?._observer?.disconnect()
  const physical=type(d)==='phys', used=isOwn(d), optical=type(d)==='nk'
  let s=`<div class="ws-mark">${esc(tag(d))} · ${esc(used?d.group||groups()[0]:'Справочник')}</div>
  <div class="ws-top"><h2>${esc(d.name)}</h2><div class="ws-actions">${used?btn('libEdit','Изменить')+btn('libDrop','Удалить'):''}${btn('libClone',used?'Копия':'В свою коллекцию')}</div></div>`
  if(physical||optical)s+=`<div class="assignment">Слой<select id="libLayer">${ctx.getProject().layers.map((l,i)=>opt(i,(i+1)+' · '+l.name,index)).join('')}</select>${btn('libAssign',physical?'Назначить свойства':'Назначить спектр',true)}${physical?btn('libClear','Снять'):''}</div>`
  if(physical){
   const src=sources(d)
   if(d.notes)s+='<p class="hint">'+esc(d.notes)+'</p>'
   s+=sets.map(([title,items])=>items.some(([k])=>d[k]!=null)?`<h3>${title}</h3><div class="phys-grid">${items.filter(([k])=>d[k]!=null).map(([k,name,unit])=>{
    let ref=src.map((r,j)=>r.fields?.includes(k)?j+1:0).filter(Boolean).join(', ')
    return `<div><span>${name} ${ref?'<sup>['+ref+']</sup>':''}</span><b>${fmt(d[k])}</b> <small>${unit}</small></div>`
   }).join('')}</div>`:'').join('')
   if(d.intrinsic)s+='<p class="hint">Для σ(T) задана модель собственной проводимости полупроводника.</p>'
   if(d.thermo_pair){let a=d.thermo_pair;s+=`<p class="note">Опорные спектры для dn/dT и dk/dT — ${esc(a.cold)} (${esc(a.T1)} К) и ${esc(a.hot)} (${esc(a.T2)} К). Явно заданные производные имеют приоритет.</p>`}
   s+='<p class="hint">Показаны только заполненные параметры. Для лазерного расчёта нужны ρ, cₚ, κ. Проводимость и температурные коэффициенты зависят от состояния образца.</p><h3>Источники</h3>'
   s+=src.map((a,i)=>`<div class="srcLine">[${i+1}] ${esc(a.title)}<small class="hint">${esc(a.note||'')}</small>${/^https?:\/\//i.test(a.url)?`<a href="${esc(a.url)}" target="_blank" rel="noopener noreferrer">${esc(a.url)}</a>`:esc(a.url||'')}</div>`).join('')||'<p class="hint">Личные данные без ссылки.</p>'
  }else{
   s+=`<div class="row"><span class="ws-flag">${d.rows.length} точек</span>${num(d.rows[0][0])}–${num(d.rows.at(-1)[0])} нм<span class="push"></span>${btn('libCsv','Скачать CSV')}</div>
   <div id="userLegend" class="row" style="margin-top:20px"></div><div class="plot" id="userPlot"></div>
   <h3>Источник</h3><p class="hint">${esc(d.source||'Импортированный спектр')}</p>`
   if(optical&&d.afterLaser?.data)s+=btn('libAgain','Выбрать другую плотность энергии')
   if(optical)s+='<h3>Связанные свойства</h3><p>'+esc(phys().find(a=>a.id===d.physics)?.name||'Не назначены. В режиме редактирования можно выбрать карточку электрофизики.')+'</p>'
  }
  $('libDetail').innerHTML=s;$('libDetail').scrollTop=0
  if(physical||optical){
   $('libLayer').onchange=e=>index=+e.target.value
   $('libAssign').onclick=()=>ctx.assign(index,optical?d:null,physical?d.id:d.physics)
   if(physical)$('libClear').onclick=()=>ctx.assign(index,null,'')
  }
  if($('libAgain'))$('libAgain').onclick=()=>afterLaser(d)
  if(!physical){
   let names=optical?['n','k']:['T','Rf','Rb']
   chart($('userPlot'),d.rows,names,!optical,r=>$('userLegend').innerHTML='<b>'+num(r[0])+' нм</b>'+legend(names,r.slice(1).map(fmt)))
   $('libCsv').onclick=()=>download(d.name+'.csv',['lambda_nm;'+names.join(';'),...d.rows.map(a=>a.join(';'))].join('\r\n'),'text/csv')
  }
  if(used){
   $('libEdit').onclick=()=>physical?editPhysics(d):editSpectrum(d)
   $('libDrop').onclick=()=>drop(d)
  }
  $('libClone').onclick=()=>physical?editPhysics(d,true):editSpectrum(d,true)
 }
 function focus(d){id=d.id;group=d.group||groups()[0];q=filter='';render()}
 function protect(d){
  if(ctx.getProject().layers.some(l=>l.mat===d.id||l.physics===d.id))throw Error('Эта запись назначена слою. Сначала выберите другой материал для слоя.')
  if(Object.values(mats()).some(m=>m.physics===d.id))throw Error('Сначала снимите привязку к спектру в его карточке.')
 }
 function drop(d){
  try{protect(d)}catch(e){return toast(e.message)}
  dialog('Удалить запись?',`<p>${esc(d.name)}</p><p>Удаление затронет только локальную коллекцию. Сохранённые файлы останутся на диске.</p>${btn('confirmRemove','Удалить')}`)
  $('confirmRemove').onclick=()=>{const m={...mats()};delete m[d.id];commit(m,own().filter(v=>v.id!==d.id));$('dialog').close();id='';render()}
 }
 function nameGroup(rename){
  dialog(rename?'Название коллекции':'Новая коллекция',`<div class="physform">${inp('libName','Название',rename?group:'')}<p class="error" id="libErr"></p><div class="row">${rename?btn('eraseGroup','Удалить пустую'):''}<span class="push"></span>${btn('libOK','Сохранить',true)}</div></div>`)
  $('libOK').onclick=()=>{
   let name=$('libName').value.trim()
   if(!name||name==='builtin'||groups().includes(name))return $('libErr').textContent='Введите новое уникальное название'
   if(rename){for(let d of [...own(),...Object.values(mats())])if((d.group||groups()[0])===group)d.group=name}
   let g=rename?groups().map(k=>k===group?name:k):[...groups(),name]
   commit(mats(),own(),g);group=name;filter=q='';$('dialog').close();render()
  }
  if(rename)$('eraseGroup').onclick=()=>{
   if(groups().length<2||records().some(d=>isOwn(d)&&(d.group||groups()[0])===group))return $('libErr').textContent='Можно удалить только пустую коллекцию, если есть ещё одна.'
   commit(mats(),own(),groups().filter(g=>g!==group));group='';$('dialog').close();render()
  }
 }
 function editSpectrum(d,copy=false){
  dialog('Свой спектр',`<div class="physform">${inp('libName','Название',d.name+(copy?' · копия':''))}
   <label>Коллекция<select id="libBucket">${listFor(groups(),d.group||defaultGroup())}</select></label>
   ${inp('libSource','Происхождение данных',d.source||'')}
   ${type(d)==='nk'?`<label>Карточка физических свойств<select id="linkPhysics">${opt('','Не назначено',d.physics)}${phys().map(v=>opt(v.id,v.name,d.physics)).join('')}</select></label>`:''}
   <p class="error" id="libErr"></p>${btn('libOK','Сохранить',true)}</div>`)
  $('libOK').onclick=()=>{
   let a={...d,id:copy?uid(d.id.split(':')[0]):d.id,group:$('libBucket').value,name:$('libName').value.trim(),source:$('libSource').value,physics:$('linkPhysics')?.value}
   try{check(a);commit({...mats(),[a.id]:a});$('dialog').close();focus(a)}catch(e){$('libErr').textContent=e.message}
  }
 }
 function editPhysics(d={},copy=false){
  dialog(d.id?'Свойства образца':'Новая карточка свойств',`<div class="physform">
  <div class="pair">${inp('libName','Название',(d.name||'')+(copy?' · копия':''))}${inp('libFormula','Формула или марка',d.formula)}</div>
  <div class="pair"><label>Коллекция<select id="libBucket">${listFor(groups(),d.group||defaultGroup())}</select></label><label>Класс<select id="libKind">${Object.entries(kinds).map(([k,n])=>opt(k,n,d.kind||'other')).join('')}</select></label></div>
  ${sets.map(([t,arr])=>'<h3>'+t+'</h3><div class="trio">'+arr.map(([k,n,u])=>inp('phys_'+k,n+(u?', '+u:''),d[k]??'','number')).join('')+'</div>').join('')}
  <label class="check"><input type="checkbox" style="width:auto" id="libIntrinsic" ${d.intrinsic?'checked':''}>Модель собственной проводимости σ(T) для указанного σ</label>
  ${d.thermo_pair?'<label class="check"><input type="checkbox" style="width:auto" id="libPair" checked>Сохранить опорные спектры для температурных производных</label>':''}
  <div class="note">Оставьте неизвестные величины пустыми. Исходные ссылки сохранятся для неизменённых полей. Для изменённых укажите свой источник.</div>
  <label>Образец и условия<textarea id="libNotes">${esc(d.notes)}</textarea></label>
  <div class="pair">${inp('libSource','Новый источник или метод измерения')+inp('libURL','URL или DOI')}</div>
  <div class="stick row"><span class="error push" id="libErr"></span>${btn('libOK','Сохранить свойства',true)}</div></div>`,780)
  $('libOK').onclick=()=>{
   let a={id:copy||!d.id?uid('phys'):d.id,name:$('libName').value.trim(),group:$('libBucket').value,kind:$('libKind').value,formula:$('libFormula').value,notes:$('libNotes').value}
   let changed=[]
   for(let [k] of fields){
    let el=$('phys_'+k)
    if(el.validity.badInput)return $('libErr').textContent='Проверьте число '+k
    if(el.value!==''){a[k]=Number(el.value);if(a[k]!==d[k])changed.push(k)}
   }
   if($('libIntrinsic').checked)a.intrinsic=true
   if($('libPair')?.checked)a.thermo_pair=structuredClone(d.thermo_pair)
   a.sources=sources(d).map(s=>({...s,fields:s.fields.filter(k=>(a[k]!=null||a.thermo_pair&&['dn_dT','dk_dT'].includes(k))&&!changed.includes(k))})).filter(s=>s.fields.length)
   if(changed.length||$('libSource').value||$('libURL').value)a.sources.push({fields:changed,title:$('libSource').value||'Пользовательские параметры',url:$('libURL').value})
   try{check(a);commit(mats(),[...own().filter(v=>v.id!==a.id),a]);$('dialog').close();focus(a)}catch(e){$('libErr').textContent=e.message}
  }
 }
 function exportLib(){
  if(group==='builtin')return toast('Сначала скопируйте справочные карточки в свою коллекцию.')
  let list=records().filter(d=>isOwn(d)&&(!group||group==='builtin'||(d.group||groups()[0])===group))
  if(!list.length)return toast('Выберите непустую пользовательскую коллекцию.')
  let key=groups().includes(group)?group:'Все коллекции'
  const extra=own().filter(d=>!list.includes(d)&&list.some(a=>a.physics===d.id))
  download(key+'.optlib.json',JSON.stringify({format:'OpticsLibrary',version:1,name:key,items:[...list,...extra]},null,1))
 }
 function importLib(){
  dialog('Импорт в библиотеку',`<div class="physform"><p>Выберите библиотеку .optlib.json или CSV физических свойств в СИ. Для CSV заголовок name и хотя бы одно числовое поле обязательны. Разделитель «;». Пустые ячейки допустимы.</p>
  <div class="row">${btn('libSchema','Шаблон CSV')+btn('libNK','Спектры n, k')+btn('libTR','Спектры T, R')}</div>
  <input type="file" id="libFile" accept=".json,.csv,.tsv,.txt">
  <label>Назначение<select id="libDest">${opt('','Сохранить имена коллекций',group)}${listFor(groups(),group)}</select></label>
  <p class="hint">При импорте формируются новые идентификаторы. Исходные карточки остаются на месте.</p>
  <div id="libErr" class="error"></div>${btn('libOK','Импортировать',true)}</div>`,570)
  $('libSchema').onclick=()=>download('physics-template.csv','\uFEFFname;formula;kind;'+fields.map(f=>f[0]).join(';')+';intrinsic;notes;source;url;group\r\n','text/csv')
  for(let [key,k] of [['libNK','ri'],['libTR','glass']])$(key).onclick=()=>{$('dialog').close();ctx.showPage(k);$('import').click()}
  $('libOK').onclick=async()=>{
   try{
    let f=$('libFile').files[0];if(!f||f.size>64*1024**2)throw Error('Выберите файл до 64 МБ')
    let raw=await f.text(),items
    if(f.name.toLowerCase().endsWith('.json')){
     let data=JSON.parse(raw.replace(/^\uFEFF/,''))
     if(data.format!=='OpticsLibrary'||data.version!==1||!Array.isArray(data.items))throw Error('Ожидается формат OpticsLibrary 1')
     items=data.items
    }else items=parsePhysicsCSV(raw,f.name)
    if(!items.length)throw Error('Библиотека пуста')
    let remap=new Map()
    for(let d of items){
     if(!/^(user|unit|phys):[a-z0-9-]+$/i.test(d.id)||remap.has(d.id))throw Error('Повторяющийся или недопустимый идентификатор')
     check(d);remap.set(d.id,uid(d.id.split(':')[0]))
    }
    let mm={...mats()},ph=[...own()]
    for(let d of items){
     d.id=remap.get(d.id);d.group=$('libDest').value||String(d.group||defaultGroup())
     if(d.physics)d.physics=remap.get(d.physics)||d.physics
     if(type(d)==='phys')ph.push(d);else mm[d.id]=d
    }
    commit(mm,ph);$('dialog').close();focus(items[0]);toast('Добавлено записей — '+items.length)
   }catch(e){$('libErr').textContent=e.message}
  }
 }
 function afterLaser(previous){
  const laser=ctx.getLaser(),old=previous?.afterLaser
  let data=old?.data||'',series
  dialog('Свойства после остывания',`<div class="physform">
  <p>Загрузите измеренные n и k после обработки при разных плотностях энергии F. Для каждой F можно указать проводимость постоянного тока. Все условия, кроме F, должны быть одинаковыми.</p>
  <div class="row">${btn('libCalTemplate','Шаблон CSV')}<small>F, Дж/см² · λ зонда, нм · n · k · σ, См/м</small></div>
  <input type="file" id="calFile" accept=".csv,.txt,.tsv"><div class="hint" id="calSpan"></div>
  <div class="pair">${inp('calName','Образец',old?.name||'')}<label>Коллекция<select id="calGroup">${listFor(groups(),previous?.group||defaultGroup())}</select></label></div>
  <div class="trio">${inp('calWave','Лазер, нм',old?.wave??laser?.laser.wavelength,'number')+inp('calTime','Длительность, нс',old?.time??laser?.laser.duration,'number')+inp('calF','F на образце, Дж/см²',old?.F??laser?.beam.fluence_J_cm2,'number')}</div>
  ${laser?btn('calUse','Взять пиковую F из расчёта лазера'):''}
  ${inp('calInfo','Источник и условия обработки, число импульсов',old?.info)}
  <div class="note">Значения между измерениями интерполируются по F. Проверьте соответствие режима, профиля пучка и числа импульсов эксперименту. Модель не предсказывает фазовые переходы.</div>
  <small id="calPreview"></small><div class="stick row"><span class="error push" id="libErr"></span>${btn('calSave','Создать материал',true)}</div></div>`,675)
  $('libCalTemplate').onclick=()=>download('after-laser.csv','\ufeff'+calHeader+'\r\n','text/csv')
  function read(){
   let wave=$('calWave').valueAsNumber,time=$('calTime').valueAsNumber,F=$('calF').valueAsNumber
   if(!series)throw Error('Загрузите серию измерений.')
   if(!(wave>0&&time>0))throw Error('Укажите длину волны лазера и длительность импульса или экспозиции.')
   return {wave,time,F,sample:atFluence(series,F)}
  }
  function preview(){
   $('libErr').textContent='';$('calPreview').textContent=''
   if(!series)return
   try{
    const {sample}=read(),v=sample.rows[0]
    $('calPreview').textContent=`${sample.method} · при ${v[0]} нм   n = ${fmt(v[1])}   k = ${fmt(v[2])}  ·  σ = ${fmt(sample.sigma)} См/м`
   }catch(e){$('libErr').textContent=e.message}
  }
  function loadSeries(){
   series=null;$('calSpan').textContent='';$('calPreview').textContent=''
   try{
    series=parseSeries(data)
    $('calSpan').textContent=`Состояний — ${series.length} · F от ${series[0].F} до ${series.at(-1).F} Дж/см² · длин волн — ${series[0].rows.length}`
    if(!$('calF').value)$('calF').value=series[0].F
    preview()
   }catch(e){$('libErr').textContent=e.message}
  }
  if(data)loadSeries()
  $('calFile').onchange=async e=>{
   series=null
   const f=e.target.files[0];if(!f||f.size>8*1024**2)return $('libErr').textContent='Выберите файл до 8 МБ.'
   data=await f.text();$('calInfo').value=f.name;$('calName').value=f.name.replace(/\.[^.]+$/,'');loadSeries()
  }
  for(const k of ['calWave','calTime','calF'])$(k).oninput=preview
  if(laser)$('calUse').onclick=()=>{
   if($('calWave').valueAsNumber!==laser.laser.wavelength||$('calTime').valueAsNumber!==laser.laser.duration)return $('libErr').textContent='Длина волны или длительность отличается от режима лазера.'
   $('calF').value=laser.beam.fluence_J_cm2;preview()
  }
  $('calSave').onclick=async()=>{
   try{
    const {wave,time,F,sample}=await localCalculation('calibration',series?.[0]?.rows.length||1,read),name=$('calName').value.trim(),info=$('calInfo').value.trim(),group=$('calGroup').value
    if(!name||!info)throw Error('Укажите образец и источник.')
    const label=name+' · '+F+' Дж/см²',source=`После остывания · ${wave} нм · ${time} нс · F = ${F} Дж/см² · ${sample.method} · ${info}`
    const a={id:uid('user'),name:label,group,source,rows:sample.rows,afterLaser:{wave,time,F,name,info,data}}
    let ph=own()
    if(sample.sigma!=null){
     const prop={id:uid('phys'),kind:'other',name:label,group,sigma:sample.sigma,notes:source,sources:[{fields:['sigma'],title:info,note:sample.method}]}
     check(prop);a.physics=prop.id;ph=[...ph,prop]
    }
    check(a);commit({...mats(),[a.id]:a},ph);$('dialog').close();focus(a)
   }catch(e){$('libErr').textContent=e.message}
  }
 }
 return {open}
}
