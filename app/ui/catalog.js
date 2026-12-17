import {localCalculation,$,esc,num,pct,icon,api,toast,dialog,csv,table,legend,chart} from './common.js'
const sections={main:'Неорганические',organic:'Органические',glass:'Стекло',popular_glass:'Популярные стёкла',other:'Другие',specs:'Производители','3d':'3D-материалы',EC:'ЭХ-окно',n2:'Нелинейная оптика · n₂',user:'Мои данные',unit:'Конструкции',window:'Окна, двери и плёнки',spectral:'Спектры NFRC',model:'Расчётные стеклопакеты'}
const limits=d=>num(d.lo*1000,4)+'–'+num(d.hi*1000,4)+' нм'
const userMeta=m=>({...m,shelf:'user',lo:m.rows[0][0]/1000,hi:m.rows.at(-1)[0]/1000,has_n:true,has_k:true,source:m.source||'Импортированный файл',curve:m.rows.map(([w,...r])=>[w/1000,...r]),spectrum:m.rows.map(([w,...r])=>[w/1000,...r])})
export function catalog({db,getCustom,getProject,getGroups,add,choose,back,layerName,loadGlass}){
 let glass=false,q='',shelf='',offset=0,seq=0,detailSeq=0,timer,target,compare=[],assembly=[]
 function open(g,t){
  clearTimeout(timer);glass=g;target=t;q='';shelf='';offset=0
  $('catHead').innerHTML=`<h1>${g?'Остекление':'Оптические материалы'}</h1><span class="hint">${g?db.glass+' карточек':'refractiveindex.info · '+num(db.ri,0)+' карточек'}</span><div class="push"></div>${g?'<button id="compare">Сравнение</button><button id="assembly">Сборка</button>':''}<button id="import" class="primary">${icon('plus')}Импорт ${g?'T, R':'n, k'}</button><button id="back">${icon('prev')}${t?.ec?'ЭХ-окно':t?.volume!=null?'3D CAD':'Модель'}</button>`
  if(g){$('compare').onclick=showComparison;$('assembly').onclick=showAssembly;counts()}
  $('back').onclick=back;$('import').onclick=importFile
  let opts=[...(g?db.gs:[...db.shelves,'EC','n2']),'user']
  $('filters').innerHTML=`<input id="query" type="search" placeholder="${g?'Найти Low-E, аргон, NFRC…':'Найти SiO2, Ag, Rubin, BK7…'}"><div class="row"><select id="shelf"><option value="">${g?'Все типы':'Все разделы'}</option>${opts.map(v=>`<option value="${esc(v)}">${esc(sections[v]||v)}</option>`).join('')}</select><span class="push"></span><small id="count"></small></div>`
  $('query').oninput=e=>{q=e.target.value.trim();offset=0;clearTimeout(timer);timer=setTimeout(search,170)}
  $('shelf').onchange=e=>{shelf=e.target.value;offset=0;search()}
  search()
 }
 function counts(){if($('compare'))$('compare').textContent='Сравнение · '+compare.length;if($('assembly'))$('assembly').textContent='Сборка · '+assembly.length}
 async function search(){
  let token=++seq;++detailSeq
  try{
   let users=Object.values(getCustom()).filter(m=>m.id.startsWith(glass?'unit:':'user:')).reverse().map(userMeta)
   let local=[...users,...(glass?[]:db.ec)].filter(a=>(!shelf||a.shelf===shelf)&&(a.name+' '+a.id).toLowerCase().includes(q.toLowerCase()))
   let r={rows:[],total:0}
   if(shelf==='n2')local=db.n2.filter(a=>(a.title+' '+a.path).toLowerCase().includes(q.toLowerCase())).map(a=>({...a,name:a.title,shelf:'n2'}))
   if(!['EC','user','n2'].includes(shelf))r=await api('search',{glass,q,shelf,offset:Math.max(0,offset-local.length)})
   if(token!==seq)return
   let items=[...local.slice(offset,offset+60),...r.rows].slice(0,60),total=r.total+local.length
   $('count').textContent='Найдено '+num(total,0)
   $('matches').innerHTML=items.map((d,i)=>`<button class="match" data-row="${i}">${esc(d.name)}<small>${esc(sections[d.shelf]||d.shelf)} · ${glass?(d.thickness_mm!=null?num(d.thickness_mm)+' мм · ':'')+'T вид. '+pct(d.visible_t):d.shelf==='n2'?'справка':limits(d)+' · '+(d.has_n?(d.has_k?'n, k':'только n'):d.has_k?'только k':'справка')}</small></button>`).join('')
   $('matches').scrollTop=0
   $('paging').innerHTML=`<button class="icon" id="prev" ${!offset?'disabled':''}>${icon('prev')}</button><span>${total?offset+1:0}–${offset+items.length} из ${total}</span><div class="push"></div><button class="icon" id="next" ${offset+60>=total?'disabled':''}>${icon('next')}</button>`
   $('prev').onclick=()=>{offset-=60;search()};$('next').onclick=()=>{offset+=60;search()}
   document.querySelectorAll('[data-row]').forEach(b=>b.onclick=()=>load(items[+b.dataset.row],b))
   if(items.length)$('matches').firstChild.click();else $('detail').innerHTML='<div class="empty">Ничего не найдено. Измените запрос или раздел.</div>'
  }catch(e){toast(e.message)}
 }
 async function load(a,b){
  let token=++detailSeq
  document.querySelectorAll('[data-row]').forEach(el=>el.classList.toggle('active',el===b))
  try{
   if(a.shelf==='n2'){
    $('plot')?._observer?.disconnect()
    $('detail').innerHTML='<div class="kicker">'+esc(a.path)+'</div><h2>'+esc(a.name)+'</h2><p class="note">Нелинейный показатель n₂. Справочные данные из оригинального файла. В линейном расчёте n и k они не используются.</p><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+esc(a.yaml)+'</pre>'
    return
   }
   let d=a.shelf==='user'?a:await api('detail',{id:a.id,glass})
   if(token!==detailSeq)return
   details(d)
  }catch(e){if(token===detailSeq)$('detail').textContent=e.message}
 }
 function keepReference(d,data){
  const windowData=glass, project=getProject()
  let lo=+Number(d.lo*1000).toPrecision(12),hi=+Number(d.hi*1000).toPrecision(12)
  if(project.count>1&&project.lo>=lo&&project.hi<=hi&&project.hi>project.lo){lo=project.lo;hi=project.hi}
  dialog('Копия в библиотеку',`<div class="physform"><label>Образец<input id="refName" value="${esc(d.name)}"></label>
  <label>Коллекция<select id="refGroup">${getGroups().map(k=>'<option>'+esc(k)+'</option>').join('')}</select></label>
  ${windowData?'<p>Будут сохранены исходные табличные T, R снаружи и R изнутри вместе с указанием источника.</p>':`<div class="trio"><label>От, нм<input type="number" step="any" id="refLo" value="${lo}"></label><label>До, нм<input type="number" step="any" id="refHi" value="${hi}"></label><label>Число точек<input type="number" id="refN" value="501"></label></div>
  <p class="hint">Допустимый диапазон ${limits(d)}. Сохранится таблица на равномерной сетке. Для узких особенностей увеличьте число точек. В копии n и k линейно интерполируются между отсчётами. ${d.has_k?'':'В источнике отсутствует k, будет принят ноль.'}</p>`}
  <div id="refErr" class="error"></div><button id="refKeep" class="primary">Сохранить в коллекцию</button></div>`,580)
  const button=$('refKeep'),err=$('refErr')
  button.onclick=async()=>{
   try{
    const name=$('refName').value.trim(),group=$('refGroup').value
    if(!name)throw Error('Введите название')
    let rows=data,note=''
    if(!windowData){
     const x=$('refLo').valueAsNumber,y=$('refHi').valueAsNumber,n=$('refN').valueAsNumber
     if(!(x>0&&y>x&&Number.isInteger(n)&&n>=2&&n<=10001))throw Error('Задайте возрастающий интервал и от 2 до 10 001 точки.')
     const ws=Array.from({length:n},(_,i)=>+(x+(y-x)*i/(n-1)).toPrecision(13))
     button.disabled=true
     const nk=await api('sample',{mat:{id:d.id},ws})
     if(!button.isConnected||!$('dialog').open)return
     if(nk.some(v=>!v))throw Error('Нет данных при '+ws[nk.findIndex(v=>!v)]+' нм. Сократите интервал.')
     rows=nk.map((a,i)=>[ws[i],...a])
     note=`Табличная копия, ${x}–${y} нм, точек ${n}. ${d.has_k?'':'Принято k = 0.'}`
    }
    if(rows.length<2||rows.some((v,i)=>v.length!==(windowData?4:3)||v.some(t=>!Number.isFinite(t)||t<0)||(i&&v[0]<=rows[i-1][0])))throw Error('Таблица неполная или есть повторяющиеся длины волн.')
    add({id:(windowData?'unit:':'user:')+crypto.randomUUID(),group,name,source:[d.id,d.name,d.source,d.comments,note].filter(Boolean).join(' · '),rows})
    $('dialog').close();toast('Сохранено в «'+group+'»')
   }catch(e){button.disabled=false;err.textContent=e.message}
  }
 }
 function details(d){
  $('plot')?._observer?.disconnect()
  const data=((glass?d.spectrum:d.curve)||[]).map(([w,...v])=>[+(w*1000).toPrecision(12),...v])
  const names=glass?['T','R снаружи','R изнутри']:['n','k']
  let label=target?.ec?'Для ЭХ-окна'+('AW'.includes(target.ec)?' · состояние '+(target.first?'B':'A'):''):'В слой «'+layerName()+'»'
  const metrics=[['Видимое T',pct(d.visible_t)],['Солнечное T',pct(d.solar_t)],['U, Вт/(м²·К)',num(d.u_value)],['Видимое R',pct(d.visible_r)],['Солнечное R',pct(d.solar_r)],['SHGC',num(d.shgc)]]
  $('detail').innerHTML=`<span class="kicker">${esc(d.id)}</span><h2>${esc(d.name)}</h2>
  <div class="row">${glass?`<button id="pinGlass">+ К сравнению</button>${data.length?'<button id="build">+ В стеклопакет</button>':''}${d.preset?'<button class="primary" id="toModel">Аналог Rubin → TMM</button>':''}`:`<button class="primary" id="apply" ${!d.has_n?'disabled':''}>${esc(label)}</button><small>${limits(d)}</small>`}
  <div class="push"></div>${d.shelf!=='user'&&(glass?data.length>1:d.has_n&&d.hi>d.lo)?'<button id="refCopy">В библиотеку</button>':''}${data.length?'<button id="curveCsv">CSV</button>':''}</div>
  ${glass?`<h3>Характеристики</h3><div class="stats">${metrics.map(([k,v])=>`<div><small>${k}</small><b>${v}</b></div>`).join('')}</div>
  ${d.layer_data?.length?`<h3>От улицы к помещению · ${d.thickness_mm!=null?num(d.thickness_mm)+' мм':'слои'}</h3><div class="stacked">${d.layer_data.map(x=>`<div>${esc(x.name)}<strong>${x.thickness_mm==null?'':num(x.thickness_mm)+' мм'}</strong></div>`).join('')}</div>`:''}`:
  (!d.has_n?'<p class="warning">Набор не содержит полного показателя n. Доступен для справки.</p>':!d.has_k?'<p class="warning">Коэффициент экстинкции не указан. Программа примет k = 0.</p>':'')}
  ${data.length?'<h3>Спектральные данные</h3><div class="row" id="series"></div><div class="plot" id="plot"></div>':''}
  ${glass?'<p class="note">Здесь приводятся характеристики изделий. Для переноса в TMM используются только приближённые аналоги с известными n и k. Пропуски в таблице означают отсутствие данных.</p>':''}
  ${d.comments?'<h3>Условия и допущения</h3><p>'+esc(d.comments)+'</p>':''}
  <h3>Источник</h3><p class="hint">${esc(d.source)}</p>`
  if($('refCopy'))$('refCopy').onclick=()=>keepReference(d,data)
  $('detail').scrollTop=0
  if(glass){
   $('pinGlass').onclick=()=>{if(compare.some(x=>x.id===d.id))return showComparison();if(compare.length>=8)return toast('Можно сравнить до 8 изделий');compare.push(d);counts();toast('Добавлено к сравнению')}
   if($('build'))$('build').onclick=()=>{if(assembly.length>=8)return toast('Максимум 8 элементов');assembly.push({d,flip:false});counts();toast('Добавлено в сборку. Нажмите «Сборка» для расчёта.')}
   if($('toModel'))$('toModel').onclick=()=>loadGlass(d)
  }else $('apply').onclick=()=>choose(d)
  if(data.length){
   $('curveCsv').onclick=()=>csv(d.name,glass?['lambda_nm','T','Rf','Rb']:['lambda_nm','n','k'],data)
   chart($('plot'),data,names,glass,r=>$('series').innerHTML='<b>'+num(r[0],4)+' нм</b>'+legend(names,r.slice(1).map(v=>glass?pct(v):v==null?'—':String(+v.toPrecision(6)))))
  }
 }
 function showComparison(){
  dialog('Сравнение остекления',compare.length?table(['Изделие','мм','T вид.','R вид.','T солн.','R солн.','U','SHGC'],compare.map(d=>[d.name,num(d.thickness_mm),pct(d.visible_t),pct(d.visible_r),pct(d.solar_t),pct(d.solar_r),num(d.u_value),num(d.shgc)]))+'<p class="hint">U в Вт/(м²·К). Условия измерения и источники приведены в карточках.</p><button id="resetComp">Очистить список</button>':'Добавьте изделия кнопкой «К сравнению».',900)
  if($('resetComp'))$('resetComp').onclick=()=>{compare=[];counts();$('dialog').close()}
 }
 function showAssembly(){
  dialog('Стеклопакет по спектрам T и R',`<p>Порядок от улицы к помещению. Добавляйте элементы из раздела спектров или из своих таблиц. Между стёклами принята прозрачная воздушная прослойка. Фазы усредняются.</p>
  ${assembly.map(({d,flip},i)=>`<div class="row" style="margin:9px 0"><b>${i+1}</b><span class="push">${esc(d.name)}</span><button data-flip="${i}">${flip?'Перевёрнуто':'Перевернуть'}</button><button data-del="${i}">${icon('trash')}</button></div>`).join('')}
  <div class="row"><button id="clearStack">Очистить</button><div class="push"></div><button class="primary" id="make" ${assembly.length<2?'disabled':''}>Рассчитать и сохранить</button></div><p class="error" id="stackerror"></p>`,620)
  document.querySelectorAll('[data-flip]').forEach(b=>b.onclick=()=>{let x=assembly[b.dataset.flip];x.flip=!x.flip;showAssembly()})
  document.querySelectorAll('[data-del]').forEach(b=>b.onclick=()=>{assembly.splice(+b.dataset.del,1);counts();showAssembly()})
  $('clearStack').onclick=()=>{assembly=[];counts();showAssembly()}
  $('make').onclick=async()=>{
   try{
    let rows=await localCalculation('glazing',Math.max(...assembly.map(x=>x.d.spectrum.length)),()=>stack(assembly))
    let name='Сборка · '+assembly.map(a=>a.d.name+(a.flip?' ↑':'')).join(' / ')
    store(name,rows,'Расчёт по спектрам, нормальное падение, без учёта интерференции между изделиями. ↑ означает обратную ориентацию. T принято одинаковым в обоих направлениях.')
   }catch(e){$('stackerror').textContent=e.message}
  }
 }
 function store(name,rows,source){
  let m={id:(glass?'unit:':'user:')+crypto.randomUUID(),name,rows,source}
  add(m);$('dialog').close();$('query').value=q='';offset=0;$('shelf').value=shelf='user';search().then(()=>{let b=Array.from(document.querySelectorAll('[data-row]')).find(el=>el.textContent.startsWith(name));if(b)b.click()})
 }
 function importFile(){
  dialog(glass?'Импорт характеристик изделия':'Импорт оптических констант',`<div class="block">
  <p>Ожидаются столбцы <b>${glass?'λ, T, R снаружи, R изнутри':'λ, n, k'}</b>. TXT, CSV или DAT. Разделитель — пробел, табуляция, запятая или точка с запятой. Для десятичной запятой используйте «;» или табуляцию.</p>
  <input type="file" id="dataFile" accept=".csv,.txt,.dat,.tsv"><label>Название<input id="dataName" maxlength="160"></label>
  <label>Единицы длины волны<select id="unit"><option value="1">нм</option><option value="1000">мкм</option><option value=".1">Å</option><option value="1000000000">м</option></select></label>
  ${glass?'<label>Шкала<select id="scale"><option value="1">Доли единицы</option><option value="100">Проценты</option></select></label>':'<label class="check"><input type="checkbox" id="onlyN"> Два столбца λ, n. Принять k = 0</label>'}
  <p class="hint">Пример строк</p><code>${glass?'400;0.82;0.09;0.08<br>700;0.85;0.10;0.09':'400;1.52;0.001<br>700;1.48;0.0003'}</code>
  <p class="error" id="fileError"></p><button class="primary" id="readFile">Добавить в мои данные</button></div>`)
  $('dataFile').onchange=e=>$('dataName').value=e.target.files[0]?.name.replace(/\.[^.]+$/,'')||''
  $('readFile').onclick=async()=>{
   try{
    let f=$('dataFile').files[0];if(!f||!$('dataName').value.trim())throw Error('Выберите файл и укажите название')
    if(f.size>8000000)throw Error('Максимальный размер файла 8 МБ')
    let rows=parseData(await f.text(),glass,+$('unit').value,+$('scale')?.value||1,!!$('onlyN')?.checked)
    store($('dataName').value.trim(),rows,f.name+($('onlyN')?.checked?' · k = 0 принято при импорте':''))
   }catch(e){$('fileError').textContent=e.message}
  }
 }
 return {open}
}
export function parseData(text,glass,unit,scale,onlyN){
 let rows=[],cols=glass?4:onlyN?2:3
 for(let [i,line] of text.replace(/^\uFEFF/,'').split(/\r?\n/).entries()){
  let s=line.split('#')[0].trim();if(!s)continue
  if(!rows.length&&!/^[\d+.,-]/.test(s))continue
  let arr=(/[;\t]/.test(s)?s.split(/[;\t]/).map(v=>v.trim().replace(',','.')):s.split(/\s*,\s*|\s+/)).map(v=>v===''?NaN:Number(v))
  if(arr.length!==cols||arr.some(v=>!Number.isFinite(v)||v<0)||!arr[0]||(!glass&&!arr[1]))throw Error('Проверьте строку '+(i+1)+'. Ожидается числовых столбцов — '+cols+'.')
  arr[0]*=unit
  if(glass){for(let j=1;j<4;j++)arr[j]/=scale;if(arr[1]+Math.max(arr[2],arr[3])>1.000001)throw Error('T + R больше единицы в строке '+(i+1))}
  if(onlyN)arr.push(0)
  rows.push(arr)
 }
 rows.sort((a,b)=>a[0]-b[0])
 if(rows.length<2||rows.length>100000||rows.some((a,i)=>i&&rows[i-1][0]===a[0]))throw Error('Нужно от 2 до 100 000 разных длин волн')
 return rows
}
function stack(items){
 let min=Math.max(...items.map(a=>a.d.spectrum[0][0])),max=Math.min(...items.map(a=>a.d.spectrum.at(-1)[0]))
 if(!(min<max))throw Error('Спектральные диапазоны не пересекаются')
 let grid=[...new Set(items.flatMap(a=>a.d.spectrum.map(r=>r[0])))].filter(x=>x>=min&&x<=max).sort((a,b)=>a-b)
 if(grid.length>100000)throw Error('Слишком много точек')
 let idx=items.map(()=>0)
 return grid.map(x=>{
  let T=1,F=0,B=0
  items.forEach(({d,flip},i)=>{
   let s=d.spectrum;while(idx[i]<s.length-2&&s[idx[i]+1][0]<x)idx[i]++
   let a=s[idx[i]],b=s[idx[i]+1],u=(x-a[0])/(b[0]-a[0])
   let [,t,f,r]=a.map((v,k)=>v+u*(b[k]-v));if(flip)[f,r]=[r,f]
   let den=1-B*f;if(!(den>0))throw Error('Нулевой знаменатель для полностью отражающих поверхностей')
   ;[T,F,B]=[T*t/den,F+T*T*f/den,r+t*t*B/den]
  })
  return [x*1000,T,F,B]
 })
}
