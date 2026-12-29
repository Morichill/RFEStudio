import {computeGPU,deviceChoice,configure,updateBadge} from './hardware.js'
import {$,esc,num,pct,icon,api,toast,dialog,download,csv,table,legend,chart} from './common.js'
import {createViewport,halfExtents} from './viewport.js'
import {catalog} from './catalog.js'
const SH={film:'Сплошной слой',circle:'Круг',square:'Квадрат',ellipse:'Эллипс',sphere:'Шар',cone:'Конус',pyramid:'Пирамида'}
let p,db,result,custom={},selected=0,lastLayer=0,busy=false,page='model',saveTimer,history=[],future=[],demo,demoResult,lib,target=null,rev=0
let reference=null,panes=[]
function filterNodes(){
 const q=$('findNode').value.toLowerCase().trim()
 for(let n of document.querySelectorAll('#nodes .node,#domain .node'))n.style.display=n.innerText.toLowerCase().includes(q)||n.textContent.toLowerCase().includes(q)?'':'none'
}
$('findNode').oninput=filterNodes
function setLayout(mode){
 const quad=mode==='quad'
 $('view').hidden=quad;$('mosaic').hidden=!quad
 $('scene').classList.toggle('four',quad)
 if(quad&&!panes.length){
  for(const key of ['xy','iso','xz','yz']){
   let box=document.createElement('div')
   box.className='pane';if(key!=='iso')box.dataset.lock=key
   $('mosaic').append(box)
   let camera=createViewport(box,select)
   let btn=document.createElement('button')
   btn.textContent=(key==='iso'?'3D':key.toUpperCase())+'  ⤢'
   btn.title='Развернуть проекцию';btn.onclick=()=>setLayout(key);box.append(btn)
   if(!$('array').classList.contains('active'))camera.toggleArray()
   if(!$('planes').classList.contains('active'))camera.togglePlanes()
   camera.view(key);camera.update(p,selected);panes.push(camera)
  }
 }
 if(!quad)view.view(mode)
 document.querySelectorAll('[data-v]').forEach(a=>a.classList.toggle('active',a.dataset.v===mode))
}
document.addEventListener('keydown',e=>{
 if(!p||page!=='model'||$('dialog').open||e.ctrlKey||e.altKey||e.metaKey||/INPUT|TEXTAREA|SELECT/.test(e.target.tagName))return
 if(e.code==='KeyQ'&&!e.repeat)setLayout($('mosaic').hidden?'quad':'iso')
 if(e.code==='Slash'){e.preventDefault();$('findNode').focus()}
})
let view=createViewport($('view'),select,(i,v)=>{if(!busy){edit(()=>p[i]=v);select(i)}})
document.querySelectorAll('[data-i]').forEach(e=>e.insertAdjacentHTML('afterbegin',icon(e.dataset.i)))
const clone=structuredClone
const has3=()=>p.layers.some(l=>l.shape!=='film')
const getWs=()=>Array.from({length:p.count},(_,i)=>+(p.lo+(p.hi-p.lo)*i/Math.max(1,p.count-1)).toPrecision(12))
let ownPhysics=[],groups=['Мои материалы'],settings={},laserResult=null,modules={},navigation=0,libTarget=null
const getPhysics=()=>[...db.physics,...ownPhysics]
const session=()=>({version:3,workspace:page==='volume'?'volume':'model',project:p,materials:custom,result,ownPhysics,groups,settings})
function clearLaser(){laserResult=null}
function add(m){
 if(!m.group)m.group='Мои материалы'
 if(!groups.includes(m.group))groups.push(m.group)
 custom[m.id]=m;save()
}
function setLayerPhysics(i,id){
 if(!p.layers[i])return
 edit(()=>p.layers[i].physics=id,true)
}
function openPhysics(i){
 libTarget={i,back:page,focus:p.layers[i]?.physics}
 show('library')
}
function installDevice(){
 if(busy)return toast('Остановите расчёт для смены проекта')
 const si={...layer('Кремний',10000,'main/Si/Franta-300K','#799be9'),physics:'si'}
 settings.laser={}
 replace({...demo,lo:532,hi:1064,count:1,mode:'tmm',dx:5,name:'Кремний · лазер 532 нм',layers:[si]})
 show('laser')
}
function context(k){return {
 importModel:data=>{
  if(busy)throw Error('Сначала завершите текущий расчёт.')
  validate(data.project)
  const cfg=settings,old=p
  load(data);linkFile()
  settings={...cfg,...settings}
  history.push(old);future=[]
  show('model');render();setLayout('iso');$('findNode').value='';filterNodes();save()
  toast('Загружено слоёв — '+p.layers.length+'. Проверьте проект и нажмите «Рассчитать».')
 },
 pickVolume:(i,name)=>{target={volume:i,name};show("ri")},
 getCustom:()=>custom,getProject:()=>p,getMaterial:material,getPhysics,getResult:()=>result,getLaser:()=>laserResult,
 getSettings:()=>settings[k]||{},saveSettings:o=>{settings[k]=o;save()},showPage:show,
 study, stopStudy, studyCheck:(kind,project,options)=>api('capacity',{kind,data:{...taskInput(project),options}}),
 applyProject:project=>{
  if(busy||studyJob){toast('Дождитесь завершения расчёта.');return false}
  validate(project)
  return edit(()=>{p=clone(project);lastLayer=Math.min(lastLayer,p.layers.length-1);selected=lastLayer})
 },
 onResult:o=>{laserResult=o},setLayerPhysics,openPhysics,loadLaserDemo:installDevice,add,
 getOwn:()=>ownPhysics,getGroups:()=>groups,getTarget:()=>libTarget,getLayer:()=>lastLayer,
 commitLibrary:(mats,phys,gs)=>{
  const changes=p.layers.some(l=>custom[l.mat]!==mats[l.mat]||ownPhysics.find(d=>d.id===l.physics)!==phys.find(d=>d.id===l.physics))
  if(changes)clearLaser()
  if(Object.keys(custom).some(k=>!mats[k])||ownPhysics.some(d=>!phys.find(v=>v.id===d.id))){history=[];future=[]}
  custom=mats;ownPhysics=phys;groups=gs;render();save()
 },
 assign:(i,mat,phys)=>{if(!p.layers[i])return;const back=libTarget?.back||'model'
  if(edit(()=>{if(mat){p.layers[i].mat=mat.id;p.layers[i].name=mat.name.split(' · ')[0];p.layers[i].physics=phys||''}else p.layers[i].physics=phys||''},!mat)){
   select(i);libTarget=null;show(back)
  }
 },
 returnToProject:()=>{const back=libTarget?.back||'model';libTarget=null;show(back)}
}}
const plugins={volume:"mount",adaptive:"mount",editor:"mount",nearfield:"mount",refine:"mount",design:"mount",quantum:'createQuantum',transport:'createTransport',pin:'createPin',doping:'createDoping',inverse:'createInverse',charge:'createCharge',laser:'createLaser',library:'createLibrary',impedance:'createImpedance',rf:'mount'}
async function workspace(k,seq){
 let el=$(k)
 try{
 if(!modules[k]){
  if(["volume","adaptive","editor","nearfield",'refine','design','charge','laser','doping','pin','transport','quantum','rf'].includes(k)&&!document.getElementById('css-'+k)){
   let css=document.createElement('link');css.id='css-'+k;css.rel='stylesheet';css.href=k+'.css';document.head.append(css)
  }
  let mod=await import('./'+k+'.js')
  modules[k]=mod[plugins[k]](el,context(k))
 }
 if(seq===navigation)await modules[k].open()
 }catch(err){console.error(err);el.innerHTML='<div class="empty">'+esc(err.message)+'</div>'}
}
function save(){
 clearTimeout(saveTimer)
 $('autosave').textContent='Сохранение…'
 saveTimer=setTimeout(async()=>{try{await api('save',session());$('autosave').textContent='Сессия сохранена'}catch(e){$('autosave').textContent='Ошибка автосохранения';toast(e.message)}},300)
}
function validate(a){
 if(!a||!Array.isArray(a.layers)||!a.layers.length||a.layers.length>100||!['Ex','Ey'].includes(a.pol)||!['tmm','meep'].includes(a.mode)||typeof a.name!=='string')throw Error('Неверный формат проекта')
 const pos=v=>Number.isFinite(v)&&v>0&&v<=1e10
 for(let k of ['px','py','dx','pad','r','t','pml','decay','lo','hi','count'])if(!pos(a[k]))throw Error('Проверьте положительное значение '+k)
 if(a.count>5001||!Number.isInteger(a.count))throw Error('Укажите от 1 до 5001 спектральной точки')
 for(const [i,l] of a.layers.entries()){
  for(const key of ['cx','cy','angle'])if(l[key]!==undefined&&(!Number.isFinite(l[key])||Math.abs(l[key])>1e10))throw Error('Проверьте смещение и поворот слоя.')
  const [hx,hy]=halfExtents(l)
  if(l.shape!=='film'&&(Math.abs(l.cx||0)+hx>a.px/2+1e-8||Math.abs(l.cy||0)+hy>a.py/2+1e-8))
   throw Error('Слой '+(i+1)+' выходит за границы периода. Уменьшите смещение или размер объекта.')
 }
 for(let l of a.layers)if(!Object.hasOwn(SH,l.shape)||![l.thickness,l.x,l.y].every(pos)||!/^#[0-9a-f]{6}$/i.test(l.color)||typeof l.name!=='string'||!(typeof l.mat==='string'||l.mat?.id==='constant'&&pos(l.mat.n)&&Number.isFinite(l.mat.k)&&l.mat.k>=0))throw Error('Проверьте форму, размеры и параметры материала слоя')
}
function remember(){history.push(clone(p));if(history.length>60)history.shift();future=[]}
function edit(fn,keep=false){
 if(busy){toast('Остановите расчёт для изменения модели');return false}
 let old=clone(p)
 try{fn();validate(p)}catch(e){p=old;toast(e.message);render();return false}
 if(JSON.stringify(old)===JSON.stringify(p))return true
 let next=p;p=old;remember();p=next;clearLaser()
 if(!keep)result=null
 render();save();return true
}
function replace(project,res=null){
 if(busy)return toast('Сначала остановите расчёт')
 validate(project);linkFile();clearLaser();remember();p=clone(project);result=res;selected=lastLayer=0;show('model');render();setLayout('iso');$('findNode').value='';filterNodes();save()
}
function select(i){selected=i;if(typeof i==='number')lastLayer=i;tree();inspector();view.update(p,selected);panes.forEach(v=>v.update(p,selected));$('settings').scrollTop=0}
function closeMenu(){
 $('otherMenu').hidden=true
 $('otherToggle').setAttribute('aria-expanded','false')
}
$('sharedComponents').onclick=async()=>{
 closeMenu()
 dialog(globalThis.StudyPanels.title.ru,'<div id="sharedComponentsRoot" role="status">Загрузка каталога…</div>',760)
 const root=$('sharedComponentsRoot')
 try{
  const response=await fetch('./shared-components.json')
  if(!response.ok)throw Error('catalog')
  const source=await response.text()
  if(!root.isConnected||!$('dialog').open)return
  root.replaceChildren()
  root.removeAttribute('role')
  globalThis.StudyPanels.mount(root,source,{download})
 }catch{
  if(root.isConnected)root.textContent='Не удалось открыть каталог компонентов'
 }
}
$('otherToggle').onclick=()=>{
 $('otherMenu').hidden=!$('otherMenu').hidden
 $('otherToggle').setAttribute('aria-expanded',String(!$('otherMenu').hidden))
}
document.addEventListener('pointerdown',e=>{if(!$('otherGroup').contains(e.target))closeMenu()})
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!$('otherMenu').hidden){closeMenu();$('otherToggle').focus()}})
function show(k,confirmed=false){
 closeMenu()
 if(studyJob){if(k!==page)toast('Сначала завершите исследование или нажмите «Остановить».');return}
 if(target?.volume!=null&&k!=="ri")target=null
 if(page===k && $('tabs').querySelector('[data-page="'+k+'"]') && !['ri','glass','library','model'].includes(k))return
 if(!confirmed&&page!==k&&modules[page]?.leave?.()===false)return
 const active=$('otherMenu').querySelector('[data-page="'+k+'"]')
 $('otherToggle').classList.toggle('active',!!active)
 $('otherToggle').firstElementChild.textContent=active?.textContent||'Ещё'
 page=k;navigation++;updateBadge(k)
 if(k!=='library')libTarget=null
 for(let id of ['model','catalog','ec',...Object.keys(plugins)])$(id).hidden=(['ri','glass'].includes(k)?'catalog':k)!==id
 document.querySelectorAll('[data-page]').forEach(b=>b.classList.toggle('active',b.dataset.page===k||(k==="adaptive"&&b.dataset.page==="refine")))
 if(k==='ec'){if(!$('ec').src)$('ec').src='ec.html';else requestAnimationFrame(()=>$('ec').contentWindow.dispatchEvent(new Event('resize')))}
 if(k==='ri'||k==='glass')lib.open(k==='glass',target)
 if(k==='model'){view.update(p,selected);panes.forEach(v=>v.update(p,selected))}
 if(plugins[k])workspace(k,navigation)
}
function material(m){return typeof m==='string'?(custom[m]||db.ec.find(v=>v.id===m)||{id:m}):m}
function matTitle(m){let o=material(m);return o.id==='constant'?'Постоянные n и k':o.name||o.id}
function choose(m){
 if(target?.volume!=null){modules.volume.assign(target.volume,m);target=null;show("volume");return}
 if(target?.ec){
  const c=target.ec
  if('AW'.includes(c)&&!target.first){
    target.first=m;lib.open(false,target);toast('Состояние A выбрано. Теперь укажите материал для B.');return
  }
  const ws=Array.from({length:1161},(_,i)=>400+i*10)
  const mats=target.first?[target.first,m]:[m]
  Promise.all(mats.map(mat=>api('sample',{mat,ws}))).then(arr=>{
   if(!ws.some((_,i)=>arr.every(t=>t[i])))throw Error('Нет общих данных на сетке ЭХ-окна 400–12000 нм с шагом 10 нм')
   $('ec').contentWindow.setFromLibrary(c,arr.length===1?arr[0]:arr,mats.map(a=>a.name||a.id).join(' → '))
   target=null;show('ec')
  }).catch(e=>toast(e.message));return
 }
 const i=target?.index??lastLayer
 if(edit(()=>{p.layers[i].mat=m.id;p.layers[i].physics=m.physics||'';p.layers[i].name=m.book&&m.book!=='ЭХ-окно'?m.book:m.name.split(' · ')[0]})){target=null;select(i);show('model')}
}
window.pickForEC=c=>{target={ec:c};show('ri')}
function tree(){
 let node=(i,label,hint,ic,color,n='',bg='')=>`<button class="node ${i===selected?'active':''}" data-node="${i}" title="${esc(label)}"><span class="swatch" style="background:${bg||color+'23'};color:${color}">${icon(ic,18)}</span><span class="txt"><b>${esc(label)}</b>${hint?'<small>'+esc(hint)+'</small>':''}</span><span class="nm">${esc(n)}</span></button>`
 $('nodes').innerHTML=node('source','Источник',p.pol+' · нормальное падение','source','#7962c1')+node('r','Отражение R','','screen','#008b9b',num(p.r))+
 p.layers.map((l,i)=>node(i,l.name,l.shape==='film'?'Плёнка':SH[l.shape]+' · решётка',l.shape,'#213d55',num(l.thickness),l.color)).join('')+node('t','Прохождение T','','screen','#ad6311',num(p.t))
 $('domain').innerHTML=node('grid','Сетка и границы',p.mode==='meep'?'Δ = '+p.dx+' нм · PML по Z':'Плоские слои · воздух','grid','#4e678b')+node('wave','Спектр',p.count===1?p.lo+' нм':p.lo+'–'+p.hi+' нм · '+p.count+' т.','source','#4e678b')
 document.querySelectorAll('[data-node]').forEach(b=>b.onclick=()=>select(isNaN(+b.dataset.node)?b.dataset.node:+b.dataset.node))
 filterNodes();$('up').disabled=busy||!lastLayer;$('down').disabled=busy||lastLayer===p.layers.length-1
 $('remove').disabled=busy||p.layers.length<2;$('copy').disabled=$('add').disabled=busy||p.layers.length>=100
}
function inspector(){
 let i=selected,l=p.layers[i],id=++rev
 let shifted=(k,title)=>`<label>${title}<input type="number" step="any" data-f="${k}" value="${l[k]??0}"></label>`
 let f=(k,title,obj=p)=>`<label>${title}<input type="number" step="${k==='count'?1:'any'}" min="0" data-f="${k}" value="${obj[k]}"></label>`
 const pair=(a,b)=>'<div class="pair">'+a+b+'</div>'
 const block=html=>'<div class="block">'+html+'</div>'
 const hint=t=>'<div class="hint">'+t+'</div>'
 const header=(a,b='')=>`<div class="section"><h3>${a}</h3><span class="push"></span><small>${b}</small></div>`
 const period=pair(f('px','Период X, нм'),f('py','Период Y, нм'))
 const wave=block('<h3>Диапазон, нм</h3>'+pair(f('lo',p.count===1?'Длина волны':'От'),p.count===1?'':f('hi','До'))+f('count','Число точек')+hint('Линейная сетка по λ. Для одной длины волны задайте одну точку.'))
 const pol=block(`<label>Поляризация<select id="pol"><option value="Ex">E вдоль X</option><option value="Ey">E вдоль Y</option></select></label>`+hint('Плоская волна идёт из воздуха вдоль +Z. В Meep на каждой длине волны выполняются опорный расчёт и расчёт образца.'))
 let html
 if(l){
  const cons=typeof l.mat!=='string'
  html=header('Свойства слоя','№ '+(i+1))+block(`<div class="row"><input id="color" type="color" value="${l.color}" title="Цвет в модели"><input id="lname" aria-label="Имя слоя" value="${esc(l.name)}" maxlength="70"></div>
  <div class="row"><span class="kicker">Материал</span><span class="push"></span><button id="constant" style="font-size:11px;height:24px">Задать n, k</button></div><button class="matcard" id="material"><span>${esc(matTitle(l.mat))}</span>${icon('next')}</button>`+
  (cons?pair(f('n','Показатель n',l.mat),f('k','Поглощение k',l.mat)):'<div class="hint" id="sample"></div>'))+
  block('<span class="kicker">Геометрия</span><div class="shapes">'+Object.entries(SH).map(([v,n])=>`<button data-shape="${v}" class="${v===l.shape?'active':''}">${icon(v,20)}${n}</button>`).join('')+'</div>'+
  (l.shape==='sphere'?'':f('thickness','Толщина / высота, нм',l))+
  (l.shape==='film'?`<label class="check"><input type="checkbox" id="incoherent" ${l.incoherent?'checked':''}> Усреднить фазу · TMM</label>`:
  (l.shape==='ellipse'?pair(f('x','Ось X, нм',l),f('y','Ось Y, нм',l)):f('x',['square','pyramid'].includes(l.shape)?'Сторона, нм':'Диаметр, нм',l))+pair(shifted('cx','Центр X, нм'),shifted('cy','Центр Y, нм'))+(['square','ellipse','pyramid'].includes(l.shape)?shifted('angle','Поворот от X к Y, °'):'')+period+'<button id="jumpEdit">Открыть 3D-редактор</button>'+hint('Отсчёт от центра периода. Между островками воздух. Периоды общие для всех слоёв.')))+
  block('<div class="kicker">Электрофизика и тепло</div><button id="physPick" class="matcard">'+icon('layers')+'<span>'+esc(getPhysics().find(d=>d.id===l.physics)?.name||'Назначить свойства')+'</span>'+icon('next')+'</button>')+
  block('<button id="toGrid">Сетка и границы</button><button id="toWave">Источник и спектр</button>')
 }else if(i==='r'||i==='t'){
  html=header('Экраны потока')+block(pair(f('r','До образца R, нм'),f('t','После образца T, нм'))+f('pad','От источника до R, нм')+hint('Перетаскивайте метки R и T на виде 3D или XZ. Отступы измеряются от внешних граней образца. Экраны охватывают всю ячейку.'))+
  block('<h3>Баланс мощности</h3><div class="note">A = 1 − R − T</div>'+hint('Meep вычитает падающее поле на экране R. В прошедший и отражённый потоки входят все распространяющиеся порядки дифракции. В TMM положение экранов не влияет на результат.'))+wave
 }else if(i==='grid'){
  let cells=Math.ceil((p.layers.reduce((n,l)=>n+l.thickness,0)+p.r+p.t+3*p.pad+2*p.pml)/p.dx)*(has3()?Math.round(p.px/p.dx)*Math.round(p.py/p.dx):1)
  html=header('Сетка и границы')+block(period+pair(f('dx','Шаг Δ, нм'),f('pml','Толщина PML, нм'))+f('pad','Воздушный отступ, нм')+f('decay','Затухание, периодов')+hint('Отступ действует между источником и R, а также от PML до источника и от T до PML. Для периодической структуры X и Y должны быть кратны Δ.')+`<div class="note">${has3()?'3D · периодичность X, Y':'1D · только ось Z'}<br>До учёта симметрии ≈ ${num(cells,0)} ячеек</div>`)+wave
 }else html=header('Источник и спектр')+wave+pol+block(pair(f('r','Экран R, нм'),f('t','Экран T, нм'))+f('pad','От источника до R, нм')+hint('Источник и мониторы находятся в воздухе. Для плёнок можно сравнить результат FDTD с TMM.'))
 $('inspector').innerHTML=html
 const on=(key,fn)=>{if($(key))$(key).onchange=e=>fn(e.target)}
 on('color',e=>edit(()=>l.color=e.value,true));on('lname',e=>edit(()=>l.name=e.value||'Слой',true))
 on('incoherent',e=>edit(()=>{l.incoherent=e.checked;if(e.checked)p.mode='tmm'}))
 if($('pol')){$('pol').value=p.pol;on('pol',e=>edit(()=>p.pol=e.value))}
 document.querySelectorAll('[data-f]').forEach(el=>el.onchange=()=>edit(()=>{
  if(el.value==='')throw Error('Введите число')
  let k=el.dataset.f,v=+el.value,obj=['n','k'].includes(k)?l.mat:['x','y','thickness','cx','cy','angle'].includes(k)?l:p
  obj[k]=v;if(k==='x'&&l.shape==='sphere')l.thickness=v
 }))
 document.querySelectorAll('[data-shape]').forEach(el=>el.onclick=()=>edit(()=>{
  l.shape=el.dataset.shape;if(l.shape==='sphere')l.thickness=l.x
  if(l.shape==='film'){l.cx=0;l.cy=0}
  if(!['square','pyramid','ellipse'].includes(l.shape))l.angle=0
  if(l.shape!=='film'){l.incoherent=false;p.mode='meep'}
 }))
 if(l){
  $('material').onclick=()=>{target={index:i};show('ri')}
  $('constant').onclick=()=>edit(()=>l.mat={id:'constant',n:1.5,k:0})
  $('physPick').onclick=()=>openPhysics(i)
  if($('jumpEdit'))$('jumpEdit').onclick=()=>show('editor')
  $('toGrid').onclick=()=>select('grid');$('toWave').onclick=()=>select('wave')
  if($('sample')){
   let w=getWs()[Math.floor(p.count/2)]
   api('sample',{mat:material(l.mat),ws:[w]}).then(([v])=>{if(id===rev)$('sample').textContent=v?`${num(w)} нм   ·   n = ${num(v[0],5)}   ·   k = ${+v[1].toPrecision(4)}`:'Нет данных при '+w+' нм'}).catch(e=>{if(id===rev)$('sample').textContent=e.message})
  }
 }
 if(busy)$('inspector').querySelectorAll('input,button,select').forEach(e=>e.disabled=true)
}
function render(){
 lastLayer=Math.min(p.layers.length-1,Math.max(0,lastLayer))
 if(typeof selected==='number')selected=lastLayer
 $('title').value=p.name;$('mode').value=p.mode
 $('undo').disabled=busy||!history.length;$('redo').disabled=busy||!future.length
 for(let k of ['mode','title','open','preset'])$(k).disabled=busy
 $('run').innerHTML=busy?icon('stop')+'Остановить':icon('play')+'Рассчитать'
 $('run').classList.toggle('danger',busy)
 $('vinfo').textContent=has3()?`Ячейка ${num(p.px)} × ${num(p.py)} нм`:'Плоская структура'
 const gpuSelected=deviceChoice()==='GPU'
 $('mode').querySelector('[value="meep"]').textContent=gpuSelected?'FDTD · WebGPU':'Meep · FDTD'
 $('mode').querySelector('[value="tmm"]').textContent=gpuSelected?'TMM · WebGPU':'Плёнки · TMM'
 updateBadge()
 $('env').textContent=gpuSelected?'GPU · WebGPU · '+(p.mode==='tmm'?'TMM':has3()?'FDTD 3D':'FDTD 1D'):(db.meep?'PyMeep доступен':'PyMeep не найден')+'  ·  '+(p.mode==='meep'?(has3()?'3D':'1D'):'TMM')
 tree();inspector();view.update(p,selected);panes.forEach(v=>v.update(p,selected));spectrum()
}
const rows=()=>result?.rows.map(r=>[r.wavelength,r.T,r.R,r.A])||[]
$('refPin').onclick=()=>{
 reference=reference?null:{data:rows(),name:p.name}
 $('refMode').hidden=!reference;$('refMode').value=reference?'2':''
 $('refPin').textContent=reference?'Снять':'Эталон'
 $('refPin').title=reference?'Снять эталон · '+reference.name:'Запомнить текущий спектр'
 spectrum()
}
$('refMode').onchange=spectrum
function spectrum(){
 let data=rows(),msg=result?.warnings||[],title=result?.backend||(result?.demo?'Пример · Meep':p.mode==='meep'?'Meep '+(has3()?'3D':'1D'):'TMM')
 $('refPin').disabled=!reference&&(!data.length||busy||!!result?.error)
 $('tag').textContent=data.length?title+' · '+data.length+' т.':''
 $('legend').innerHTML=''
 $('warn').style.color=msg.length?'#bd7109':''
 $('warn').disabled=!result
 $('table').disabled=$('csv').disabled=!data.length
 $('dot').style.background=result?.error?'#bd3a30':busy?'#1963ef':'#12a389'
 $('progress').firstElementChild.style.width=(busy?100*(result?.progress||0):0)+'%'
 $('status').textContent=result?.error|| (busy?`${result?.stage||'Подготовка'} · ${num(100*(result?.progress||0),1)} % · ${data.length} из ${p.count}`:
  (result?.demo?'Открыт пример с готовым расчётом':data.length?'Расчёт завершён':'Модель готова к расчёту')+(msg.length?'  ·  Замечаний к расчёту — '+msg.length+'  ·  Подробнее ⓘ':''))
 $('status').title=$('status').textContent
 if(!data.length){$('chart')._observer?.disconnect();$('chart').innerHTML='<div class="empty">'+esc(result?.error||(busy?'Расчёт первой точки…':'Нажмите «Рассчитать», чтобы получить T, R и A'))+'</div>';return}
 const j=+$('refMode').value
 if(reference&&j){
  const r0=new Map(reference.data.map(r=>[r[0],r[j]]))
  const paired=data.filter(r=>r0.has(r[0])).map(r=>[r[0],r[j],r0.get(r[0])])
  const names=['TRA'[j-1],'Эталон']
  $('tag').textContent=paired.length+' общих из '+data.length
  if(!paired.length){$('chart')._observer?.disconnect();$('chart').innerHTML='<div class="empty">Нет общих длин волн. Совместите спектральные сетки.</div>';return}
  chart($('chart'),paired,names,true,r=>$('legend').innerHTML='<b>'+num(r[0])+' нм</b>'+legend(names,r.slice(1).map(pct))+' <b>Δ '+num((r[1]-r[2])*100,4)+' п. п.</b>')
  return
 }
 let names=['Прохождение','Отражение','Поглощение']
 chart($('chart'),data,names,true,r=>$('legend').innerHTML='<b>'+num(r[0])+' нм</b>'+legend(names,r.slice(1).map(pct)))
}
let tick,runId=0,gpuAbort=null
let studyJob=null
async function stopStudy(){
 const job=studyJob
 if(!job)return
 job.stopping=true
 if(job.token)try{await api('study-stop',{token:job.token})}catch(e){toast(e.message)}
}
async function study(kind,project,options,report=()=>{}){
 if(busy||studyJob)throw Error('Дождитесь завершения предыдущего расчёта.')
 const rf=kind==='rf_network'
 if(!rf){
  if(deviceChoice()==='GPU'&&!options?.coupled&&!['floquet','rcwa'].includes(options?.lab?.kind)&&!window.confirm('В этом разделе используется процессор. Запустить расчёт на CPU? Для обычного спектра останется выбран GPU.'))throw Error('Расчёт отменён.')
  validate(project)
  if(project.count>1&&project.hi<=project.lo)throw Error('Верхняя граница спектра должна быть больше нижней.')
 }
 const job=studyJob={kind,stopping:false}
 $('open').disabled=true
 try{
  report(0,'Проверка памяти и диска')
  let answer=await api(kind,rf?{options}:{...taskInput(project),options})
  job.token=answer.token
  if(job.stopping)await stopStudy()
  while(!answer.done&&!job.stopping){
   report(answer.progress*100,answer.stage,answer.partial)
   await new Promise(resolve=>setTimeout(resolve,300))
   if(!job.stopping)answer=await api('study-poll',{token:job.token})
  }
  if(job.stopping)throw Error('Расчёт остановлен.')
  if(answer.error)throw Error(answer.error)
  report(100,'Готово')
  return answer.value
 }catch(e){
  if(job.token&&!job.stopping)await api('study-stop',{token:job.token}).catch(()=>{})
  throw e
 }finally{studyJob=null;$('open').disabled=busy}
}
function taskInput(model=p){
 const materials={}
 for(const l of model.layers){
  if(typeof l.mat==='string'&&custom[l.mat]){
   const {id,name,rows}=custom[l.mat];materials[id]={id,name,rows}
  }
 }
 const wavelengths=Array.from({length:model.count},(_,i)=>+(model.lo+(model.hi-model.lo)*i/Math.max(1,model.count-1)).toPrecision(12))
 return {project:{...model,wavelengths},materials}
}
$('resources').onclick=()=>page==='volume'&&modules.volume?modules.volume.hardware():configure(taskInput(),page,!!(busy||studyJob),render)
async function calculate(){
 if(busy){
  if(gpuAbort){gpuAbort.abort();return}
  runId++;clearTimeout(tick);try{result=await api('stop')}catch(e){toast(e.message)}busy=false;render();save();return
 }
 if(p.count>1&&p.hi<=p.lo){select('wave');return toast('Верхняя граница должна быть больше нижней')}
 if(p.mode==='tmm'&&has3())return toast('TMM доступен для плоских слоёв. Выберите FDTD для островков.')
 let run=++runId
 const previous=result,task=taskInput(),gpu=deviceChoice()==='GPU'
 busy=true;result={stage:'Проверка памяти и диска',progress:0,rows:[]};render()
 function failed(e){
  if(runId!==run)return
  const reason=e.name==='AbortError'?'Расчёт остановлен':e.message
  busy=false;result=previous||{error:reason,done:true,rows:[]};render();toast(reason)
  if(previous){$('status').textContent=reason+' · сохранён предыдущий спектр';$('status').title=reason;$('dot').style.background='#bd3a30'}
 }
 if(gpu){
  gpuAbort=new AbortController()
  try{
   result=await computeGPU(task,gpuAbort.signal,(part,text)=>{
    if(run===runId){result={stage:text,progress:part,rows:[]};spectrum()}
   })
   busy=false;render();save()
  }catch(e){failed(e)}finally{gpuAbort=null}
  return
 }
 async function update(first=false){
  try{
   const answer=first?await api('run',task):await api('poll')
   if(!busy||runId!==run)return
   result=answer
   result.device='CPU'
   result.backend=p.mode==='meep'?'Meep '+(has3()?'3D':'1D')+' · CPU':'TMM · CPU'
   if(result.done){busy=false;render();save();if(result.error)toast(result.error);return}
   spectrum();tick=setTimeout(update,450)
  }catch(e){failed(e)}
 }
 await update(true)
}
$('run').onclick=calculate
$('warn').onclick=()=>dialog('Сведения о расчёте',`<p>${esc(p.name)} · ${esc(result.backend||(p.mode==='meep'?'PyMeep':'TMM'))}${result.device==='GPU'?' · '+esc(result.adapter)+' · float32':p.mode==='meep'?' '+esc(result.meep):''}${p.mode==='meep'?' · Δ = '+p.dx+' нм':''}</p><p>${p.lo}–${p.count===1?p.lo:p.hi} нм · ${p.pol} · ${result.rows.length} из ${p.count} точек</p>`+(result.error?'<p class="error">'+esc(result.error)+'</p>':'')+(result.warnings||[]).map(t=>'<p class="warning">'+esc(t)+'</p>').join('')+'<p class="hint">A получено по остатку баланса. Для проверки сходимости FDTD повторите расчёт при меньшем Δ и большем времени затухания.</p>')
$('csv').onclick=()=>csv(p.name,['wavelength_nm','T','R','A'],rows())
$('table').onclick=()=>dialog('Спектр · доли единицы',table(['λ, нм','T','R','A'],rows().map(a=>a.map(v=>num(v,7)))),610)
$('title').onchange=e=>edit(()=>p.name=e.target.value.trim()||'Проект',true)
$('mode').onchange=e=>edit(()=>p.mode=e.target.value)
$('undo').onclick=()=>{if(history.length){future.push(p);p=history.pop();clearLaser();result=null;render();save()}}
$('redo').onclick=()=>{if(future.length){history.push(p);p=future.pop();clearLaser();result=null;render();save()}}
function layer(name='Новый слой',d=100,mat={id:'constant',n:1.5,k:0},color='#b4a1ea',incoherent=false){
 return {name,color,shape:'film',x:180,y:120,thickness:d,mat,incoherent}
}
function moveLayer(action){
 const j=lastLayer
 edit(()=>{
  let ls=p.layers
  if(action==='remove'){ls.splice(j,1);lastLayer=Math.max(0,j-1)}
  if(['add','copy'].includes(action)){ls.splice(j+1,0,action==='add'?layer():clone(ls[j]));lastLayer=j+1}
  if(action==='up'||action==='down'){lastLayer=j+(action==='up'?-1:1);[ls[j],ls[lastLayer]]=[ls[lastLayer],ls[j]]}
  selected=lastLayer
 })
}
for(let a of ['up','down','add','copy','remove'])$(a).onclick=()=>moveLayer(a)
document.querySelectorAll('[data-page]').forEach(b=>b.onclick=()=>{target=null;libTarget=null;show(b.dataset.page)})
document.querySelectorAll('[data-v]').forEach(b=>b.onclick=()=>{setLayout(b.dataset.v)})
$('fit').onclick=()=>{view.view('fit');panes.forEach((v,i)=>v.view(['xy','iso','xz','yz'][i]))}
$('planes').onclick=()=>{panes.forEach(v=>v.togglePlanes());$('planes').classList.toggle('active',view.togglePlanes())}
$('array').onclick=()=>{panes.forEach(v=>v.toggleArray());$('array').classList.toggle('active',view.toggleArray())}
$('sizer').onpointerdown=e=>{
 const m=$('mid').getBoundingClientRect();$('sizer').setPointerCapture(e.pointerId)
 $('sizer').onpointermove=ev=>$('mid').style.gridTemplateRows=`minmax(0,1fr) 5px ${Math.max(175,Math.min(m.height-220,m.bottom-ev.clientY))}px`
 $('sizer').onpointerup=()=>$('sizer').onpointermove=null
}
$('preset').onclick=()=>{
 const items=[
 ['Нанодиски TiO₂ на ITO','Готовый спектр Meep 3D · 450–750 нм','circle'],
 ['Быстрая проверка 3D','Круглый островок · одна точка 600 нм','grid'],
 ['Поглощающая плёнка','Meep 1D · n = 1,7 и k = 0,15 · 120 нм','film'],
 ['Однокамерный стеклопакет','Стекло Rubin 4 мм, воздух 16 мм, стекло 4 мм · TMM','layers'],
 ['Электрохромное покрытие','ITO / WO₃ / гель / PEDOT:PSS / ITO · TMM','square'],
 ['Пустой проект','Один слой с постоянными n и k','plus'],['Лазер на кремнии','Слой Si 10 мкм · параметры теплопереноса и оптики','source'],['Нагрев покрытия WO₃','ITO 100 нм / HₓWO₃ 200 нм / SiO₂ 10 мкм · 532 нм','layers']]
 dialog('Примеры и новый проект',items.map(([t,h,ic],j)=>`<button class="wide" data-ex="${j}">${icon(ic,23)}<div>${t}<small>${h}</small></div></button>`).join('')+'<p class="hint">Текущий проект можно вернуть стрелкой отмены. Для сохранения результатов сначала экспортируйте файл проекта.</p>')
 document.querySelectorAll('[data-ex]').forEach(b=>b.onclick=()=>{
  let j=+b.dataset.ex,a=clone(demo);$('dialog').close()
  if(!j)return replace(a,demoResult)
  if(j===6)return installDevice()
  if(j===7){
   settings.laser={power:.01}
   let layers=[{...layer('ITO',100,'ec:ito','#99e2cc'),physics:'ito'},{...layer('WO₃ · оценка H⁺',200,'ec:pro1','#77a9ef'),physics:'wo3'},{...layer('SiO₂',10000,'main/SiO2/Malitson','#d1efee'),physics:'sio2'}]
   replace({...demo,name:'ITO / WO₃ / SiO₂ · 532 нм',mode:'tmm',lo:532,hi:1064,count:1,dx:5,layers})
   show('laser')
   return
  }
  Object.assign(a,{name:items[j][0],lo:400,hi:800,count:81,mode:'tmm',dx:5,decay:24})
  if(j===1)Object.assign(a,{mode:'meep',lo:600,count:1,px:240,py:240,dx:20,r:200,t:200,pad:180,pml:420,layers:[{...layer('Диск',120,{id:'constant',n:1.7,k:0.03},'#68c9e6'),shape:'circle',x:120}]})
  if(j===2)Object.assign(a,{mode:'meep',lo:500,hi:700,count:5,dx:2,layers:[layer('Плёнка',120,{id:'constant',n:1.7,k:.15})]})
  if(j===3)a.layers=[layer('Стекло',4e6,'ec:glass','#90caeb',true),layer('Воздух',16e6,{id:'constant',n:1,k:0},'#d1efee',true),layer('Стекло',4e6,'ec:glass','#90caeb',true)]
  if(j===4)a.layers=[layer('ITO',100,'ec:ito','#99e2cc'),layer('WO₃',200,'ec:pro0','#77a9ef'),layer('Гель',100000,{id:'constant',n:1.4,k:0},'#cef3fd',true),layer('PEDOT:PSS',75,'ec:pe0','#9c90de'),layer('ITO',100,'ec:ito','#99e2cc')]
  if(j===5)a.layers=[layer()]
  replace(a);if(a.mode==='tmm')calculate()
 })
}
let bound=null,writing=false
const fileMenu=$('fileMenu')
function linkFile(h=null,stamp=null){
 bound=h?{h,stamp}:null
 $('fileName').textContent=h?h.name:'Файл не выбран'
 $('save').title=h?'Сохранить в '+h.name:'Сохранить проект в файл'
 document.title=(h?h.name+' · ':'')+'RFE Studio 0.1'
}
function menuState(open){
 fileMenu.hidden=!open;$('fileToggle').setAttribute('aria-expanded',String(open))
}
$('fileToggle').onclick=()=>menuState(fileMenu.hidden)
document.addEventListener('click',e=>{if(!e.target.closest('#fileGroup')||e.target.closest('#fileMenu button'))menuState(false)})
document.addEventListener('keydown',e=>{if(e.key==='Escape')menuState(false)})
const pickerOpts={id:'rfe-projects',types:[{description:'Проект RFE Studio',accept:{'application/json':['.json']}}]}
function snapshot(){
 const draft=page==='editor'?modules.editor?.draft?.():null
 return draft?{...session(),project:draft,result:null}:session()
}
function suggestion(file){
 return (file.project.name.replace(/[<>:"/\\|?*\x00-\x1f]/g,'-').trim().slice(0,90)||'RFE')+'.optics.json'
}
function showFailure(e){
 if(e.name!=='AbortError')toast(e.name==='NotAllowedError'?'Нет доступа к файлу. Используйте «Сохранить как…».':e.message)
}
async function writeProject(file,as=false,creating=false){
 if(writing)return
 writing=true
 try{
  let text=JSON.stringify(file)
  const target=as?null:bound
  if(!target&&!window.showSaveFilePicker){
   download(suggestion(file),text);toast('Проект передан в загрузки. Выбор папки доступен в Edge и Chrome.')
   if(creating)commitProject(file)
   return
  }
  const h=target?.h||await window.showSaveFilePicker({...pickerOpts,suggestedName:suggestion(file),...(bound?{startIn:bound.h}:{})})
  if(creating){file.project.name=h.name.replace(/(\.optics)?\.json$/i,'').slice(0,90)||file.project.name;text=JSON.stringify(file)}
  if(target){
   const f=await h.getFile()
   if(target.stamp!==f.lastModified&&!confirm('Файл изменён вне RFE Studio. Перезаписать его?'))return
  }
  const w=await h.createWritable()
  try{await w.write(text);await w.close()}catch(e){try{await w.abort()}catch{}throw e}
  if(creating)commitProject(file)
  linkFile(h,(await h.getFile()).lastModified)
  toast('Записано в '+h.name)
 }catch(e){showFailure(e)}finally{writing=false}
}
function saveProject(as){
 try{writeProject(snapshot(),as)}catch(e){showFailure(e)}
}
function maySwitch(){
 if(writing||studyJob||busy){toast('Дождитесь окончания операции.');return false}
 if(modules[page]?.leave?.()===false)return false
 return !bound||confirm('Перейти к другой модели? Текущий файл не будет перезаписан. Если остались правки, сначала сохраните их.')
}
function commitProject(data,h=null,stamp=null){
 load(data);history=[];future=[];linkFile(h,stamp)
 $('findNode').value='';show('model',true);render();save();if(data.workspace!=='model'&&data.settings?.volume?.config)show('volume')
}
async function readProject(f,h=null){
 const data=JSON.parse((await f.text()).replace(/^\uFEFF/,''))
 if(maySwitch())commitProject(data,h,f.lastModified)
}
$('save').onclick=()=>saveProject(false)
$('open').onclick=async()=>{
 if(!window.showOpenFilePicker)return $('projectFile').click()
 try{
  const [h]=await window.showOpenFilePicker({...pickerOpts,multiple:false,...(bound?{startIn:bound.h}:{})})
  await readProject(await h.getFile(),h)
 }catch(e){showFailure(e)}
}
$('newFile').onclick=()=>{
 if(!maySwitch())return
 const name='Новая модель'
 const project={...clone(demo),name:name.slice(0,90),layers:[layer()],mode:'tmm',lo:400,hi:800,count:81,dx:5}
 writeProject({...session(),project,result:null,settings:{}},true,true)
}
$('saveAs').onclick=()=>saveProject(true)
$('fileOpen').onclick=()=>$('open').click()
$('fileSave').onclick=()=>$('save').click()
$('exportFile').onclick=()=>{
 try{const f=snapshot();download(suggestion(f),JSON.stringify(f))}catch(e){showFailure(e)}
}
function load(data){
 if(![1,2,3].includes(data.version))throw Error('Неподдерживаемая версия проекта')
 validate(data.project)
 if(!data.materials||typeof data.materials!=='object')throw Error('Не найдены материалы')
 for(let [k,v] of Object.entries(data.materials))if(!/^(user|unit):[a-zA-Z0-9-]+$/.test(k)||v.id!==k||typeof v.name!=='string'||!Array.isArray(v.rows))throw Error('Повреждён пользовательский материал')
 if(data.result&&(!Array.isArray(data.result.rows)||data.result.rows.length>5001||data.result.rows.some(r=>!r||![r.wavelength,r.T,r.R,r.A].every(Number.isFinite))||!Array.isArray(data.result.warnings||[])))throw Error('Некорректный спектр')
 for(let m of Object.values(data.materials))if(!m.rows.length||m.rows.length>100000||m.rows.some(r=>!Array.isArray(r)||r.length!==(m.id.startsWith('unit:')?4:3)||!r.every(Number.isFinite)))throw Error('Повреждены спектральные данные')
 const imported=data.ownPhysics||[],collections=data.groups||[]
 if(!Array.isArray(imported)||!Array.isArray(collections)||!collections.every(a=>typeof a==='string')||imported.some(d=>typeof d?.name!=='string'||!/^phys:[a-z0-9-]+$/i.test(d.id)||!Array.isArray(d.sources||[])))throw Error('Повреждена библиотека')
 const merged=[...ownPhysics.filter(d=>!imported.some(a=>a.id===d.id)),...imported]
 ownPhysics=merged;groups=[...new Set([...groups,...collections])];settings=data.settings&&typeof data.settings==='object'?data.settings:{}
 clearLaser();p=data.project;custom={...custom,...data.materials};result=data.result
 if(result&&!result.done)result={...result,done:true,error:'Неполный расчёт из файла'}
 lastLayer=selected=0
}
$('projectFile').onchange=async e=>{
 try{if(e.target.files[0])await readProject(e.target.files[0])}
 catch(e){showFailure(e)}finally{e.target.value=''}
}
let diagnostics=null
function selftest(){
 if(busy||studyJob)return toast('Дождитесь конца расчёта или остановите его.')
 dialog('Проверка вычислительной среды',`<p>Будет выполнено тестов — ${db.testCount}. В проверку входят задачи Meep для плёнок и шести форм островков. Данные текущего проекта не меняются.</p><div id="testSummary" class="note">Выполняется проверка на ${esc(db.arch)}. Это может занять несколько минут.</div><pre id="testLog" style="white-space:pre-wrap;overflow-wrap:anywhere;max-height:42vh;overflow:auto;font-size:12px"></pre><button id="testSave" disabled>Сохранить журнал</button>`,730)
 const status=$('testSummary'),log=$('testLog'),btn=$('testSave')
 if(!diagnostics)diagnostics=api('selftest').finally(()=>diagnostics=null)
 diagnostics.then(r=>{
  status.textContent=(r.ok?'Проверка пройдена':'Есть ошибки или пропущенные тесты')+' · '+r.arch+' · тестов выполнено — '+r.count
  log.textContent=r.log
  btn.disabled=false;btn.onclick=()=>download('Optics-'+r.arch+'.txt',status.textContent+'\r\n'+r.log,'text/plain')
 }).catch(e=>status.textContent=e.message)
}
$('help').onclick=()=>{dialog('RFE Studio · 0.1',`<p><b>Среда</b> · ${esc(db.arch)} · ${db.meep?'Meep доступен':'Meep не найден'}</p><p>«n, k» восстанавливает оптические параметры из измерений. В «Библиотеках» создайте коллекцию, добавьте теплофизические свойства и свяжите их со спектром. В «Примерах» откройте «Лазер на кремнии». Вкладка p–n моделирует одномерный переход, вкладка «Импеданс» — электрический отклик плоских слоёв.</p><p>Выберите слой на схеме или в списке. Справа задайте толщину, форму и материал. Для замены материала нажмите на его название. Кнопка «+» добавляет слой после выбранного.</p>
<h3>От геометрии к полю</h3><p>Откройте «Примеры» → «Быстрая проверка 3D». В 3D-редакторе настройте смещение и размеры. В разделе «Поля» задайте длину волны и положение сечения. Для плёнок доступен профиль по Z. «Сетка» последовательно уменьшает шаг и сравнивает R, T и A. Для когерентных плёнок кнопка «Локальная сетка 1D» открывает метод конечных элементов со сверкой по TMM. Раздел «Оптимизация» подбирает размеры в заданных пределах. Эти расчёты выполняются на CPU. Применённые изменения можно отменить в модели.</p><h3>Физические модели</h3><p>«Транспорт» — электронная подвижность и рассеяние на примесях. «Профили» — распределение бора в кремнии после термообработки, спектры и эллипсометрия. PIN — спектральная чувствительность и электрические характеристики кремниевого фотодиода. В разделе «Квантовые приборы» можно рассчитать двухбарьерную структуру и баллистический полевой транзистор, затем перенести состав слоёв в оптическую модель.</p>
<h3>Настройки вычислений</h3><p>Нажмите CPU или GPU в верхней строке. Перед запуском проверяются оперативная память и диск. На CPU доступен Meep, для GPU включаются отдельные алгоритмы WebGPU. Программа не переключает устройство автоматически.</p>
<h3>Навигация</h3><p>Мышь вращает образец. Колёсико меняет масштаб, Shift и перетаскивание смещают вид. За метки R и T можно перемещать экраны. Двойной щелчок возвращает общий вид.</p>
<h3>Два метода</h3><p>Meep выполняет отдельную пару расчётов для каждой длины волны. Быстрый пример 3D рассчитан на одну точку. Для тонких плёнок сравните результат с TMM. На миллиметровых стёклах включите усреднение фазы в каждом толстом слое.</p>
<p>Каталог остекления хранит T и R изделия. Кнопка переноса в TMM доступна только при наличии приближённого аналога с известными n и k.</p>
<h3>Данные</h3><p>Импортируйте CSV или TXT во вкладке «Материалы». Проект сохраняется автоматически. Кнопка «Сохранить» выгружает JSON со спектром и импортированными данными. У ЭХ-окна отдельные настройки и экспорт.</p>
<div class="note">Нормальное падение из воздуха, скалярные n и k. Перед интерпретацией спектров проверьте сходимость по шагу, времени и толщине PML.</div><button style="margin-top:12px" id="testRun">Проверить установку · тестов ${db.testCount}</button>`,600)
 $('testRun').onclick=selftest
}
document.addEventListener('keydown',e=>{
 if($('dialog').open)return
 if(e.ctrlKey&&['KeyS','KeyO'].includes(e.code)){e.preventDefault();if(e.code==='KeyO')$('open').click();else saveProject(e.shiftKey);return}
 if(page!=='model'||/INPUT|SELECT/.test(e.target.tagName))return
 if(e.ctrlKey&&['s','z','y','o'].includes(e.key)){e.preventDefault();$(({s:'save',z:'undo',y:'redo',o:'open'})[e.key]).click()}
})
async function init(){
 ;[db,demo,demoResult]=await Promise.all([api('init'),fetch('demo.json').then(r=>r.json()),fetch('spectrum.json').then(r=>r.ok?r.json():null)])
 p=clone(demo);result=demoResult
 if(db.session)try{load(db.session)}catch(e){toast(e.message)}
 lib=catalog({db,getGroups:()=>groups,getProject:()=>p,getCustom:()=>custom,add,choose,back:()=>{let q=target?.ec?'ec':target?.volume!=null?'volume':'model';target=null;show(q)},layerName:()=>target?.name||p.layers[lastLayer].name,loadGlass:d=>{
  if(busy)return toast('Остановите расчёт')
  replace({...demo,layers:d.preset,mode:'tmm',name:d.name+' · аналог Rubin',lo:380,hi:780,count:81});calculate()
 }})
 render()
 if(innerWidth>=1320&&innerHeight>=820)setLayout("quad")
 if(db.session?.workspace==="volume"&&db.session.settings?.volume?.config)show("volume")
}
init().catch(e=>{$('status').textContent=e.message;toast(e.message);console.error(e)})
