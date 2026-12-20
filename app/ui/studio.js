// Browser-only workspace controls shared by the native and Linux launchers.
const byId=id=>document.getElementById(id)
const model=byId('model'), box=byId('commandBox'), search=byId('paletteSearch')
const modes=Array.from(document.querySelectorAll('[data-layout]'))
const key='rfe.studio.layout.v1'
const nodeCommands=()=>Array.from(document.querySelectorAll('#nodes .node'))
let prefs={}
try{prefs=JSON.parse(localStorage.getItem(key))||{}}catch{}
function remember(){
 try{localStorage.setItem(key,JSON.stringify(prefs))}catch{}
}
const panels=[['toggleTree','tree'],['toggleInspector','settings']]
for(const [id,panel] of panels){
 byId(id).onclick=()=>{
  const show=model.dataset.workspace==='scene'||model.dataset.workspace==='plot'||model.classList.contains('hide-'+panel)
  layout('edit',true)
  model.classList.toggle('hide-'+panel,!show)
  byId(id).setAttribute('aria-pressed',String(show))
 }
}
function layout(mode,keep=false){
 for(const [id,panel] of panels){
  if(!keep)model.classList.remove('hide-'+panel)
  byId(id).setAttribute('aria-pressed',String(mode==='edit'&&!model.classList.contains('hide-'+panel)))
 }
 model.dataset.workspace=mode
 for(const b of modes)b.setAttribute('aria-pressed',String(b.dataset.layout===mode))
 window.dispatchEvent(new Event('resize'))
}
for(const b of modes)b.onclick=()=>layout(b.dataset.layout)
for(const [id,panel,sign,min,max] of [['leftGrip','tree',1,205,410],['rightGrip','settings',-1,260,490]]){
 const grip=byId(id),prop='--'+panel+'-width'
 function set(width){
  if(width){
   prefs[panel]=Math.round(Math.min(max,Math.max(min,width)))
   model.style.setProperty(prop,prefs[panel]+'px')
  }else{
   delete prefs[panel]
   model.style.removeProperty(prop)
  }
  grip.setAttribute('aria-valuenow',String(Math.round(byId(panel).getBoundingClientRect().width)))
 }
 grip.setAttribute('aria-valuemin',min)
 grip.setAttribute('aria-valuemax',max)
 if(Number.isFinite(prefs[panel]))set(prefs[panel])
 else set()
 grip.ondblclick=()=>{set();remember()}
 grip.onpointerdown=e=>{
  const start=e.clientX,base=byId(panel).getBoundingClientRect().width
  grip.setPointerCapture(e.pointerId)
  grip.onpointermove=ev=>set(base+sign*(ev.clientX-start))
  grip.onlostpointercapture=()=>{grip.onpointermove=null;remember()}
 }
 grip.onkeydown=e=>{
  if(!['ArrowLeft','ArrowRight','Home'].includes(e.key))return
  e.preventDefault()
  set(e.key==='Home'?0:byId(panel).getBoundingClientRect().width+sign*(e.key==='ArrowLeft'?-12:12))
  remember()
 }
}
const normalize=s=>s.toLowerCase().replaceAll('ё','е').trim()
let actions=[],index=0
// VLSI Studio src/access.js consumes the same name / alt / invoke fields.
export function studioCommands(){
 const entries=[]
 function add(group,label,run,hint=''){entries.push({group,name:label,invoke:run,alt:hint})}
 for(const el of document.querySelectorAll('#tabs [data-page]'))
  add('Инструменты',el.textContent.trim(),()=>el.click(),el.title)
 if(!model.hidden){
  for(const [id,title] of [['run','Рассчитать модель'],['refPin','Сравнить с эталоном'],['preset','Примеры моделей'],['fit','Вписать сцену'],['csv','Экспорт спектра CSV']]){
   const button=byId(id)
   if(button&&!button.disabled)add('Модель',title,()=>button.click(),button.title)
  }
  for(const [id] of panels)add('Вид',byId(id).title,()=>byId(id).click())
  for(const el of modes)add('Вид',el.textContent.trim(),()=>el.click(),el.title)
  for(const el of nodeCommands())
   add('Объекты',el.innerText.replace(/\s+/g,' '),()=>{layout('edit');el.click();el.scrollIntoView({block:'nearest'})})
 }
 for(const el of document.querySelectorAll('body>section:not([hidden]) label')){
  const field=el.querySelector('input:not([type=hidden]):not([type=file]),textarea,select')
  if(!field||field.disabled||field.closest('[hidden]'))continue
  const name=Array.from(el.childNodes).filter(n=>n.nodeType===3).map(n=>n.textContent.trim()).join(' ').trim()
  if(!name)continue
  add('Параметры',name,()=>{
   if(!model.hidden)layout('edit')
   for(let p=el.parentElement;p;p=p.parentElement)if(p.tagName==='DETAILS')p.open=true
   field.scrollIntoView({block:'center'})
   field.focus({preventScroll:true})
  },field.id)
 }
 for(const [id,title] of [['resources','Устройство и ресурсы'],['open','Открыть проект'],['save','Сохранить проект'],['help','Справка']])
  add('Проект',title,()=>byId(id).click())
 return entries
}
function highlight(){
 const list=byId('paletteResults')
 for(const [i,b] of Array.from(list.children).entries())b.classList.toggle('chosen',i===index)
 list.children[index]?.scrollIntoView({block:'nearest'})
}
function render(commands){
 const words=normalize(search.value).split(/\s+/)
 const list=byId('paletteResults')
 list.replaceChildren()
 index=0
 actions=commands.filter(a=>words.every(w=>normalize([a.name,a.group,a.alt].join(' ')).includes(w)))
 const exact=normalize(search.value)
 if(exact)actions.sort((a,b)=>Number(normalize(b.name)===exact)-Number(normalize(a.name)===exact))
 for(const a of actions){
  const b=document.createElement('button'), tag=document.createElement('small'), label=document.createElement('span')
  tag.textContent=a.group
  label.textContent=a.name
  b.append(tag,label)
  b.onclick=()=>{box.close();a.invoke()}
  list.append(b)
 }
 if(!actions.length)list.textContent='Ничего не найдено. Попробуйте другое название.'
 highlight()
}
function open(){
 if(byId('dialog').open||box.open)return
 const commands=studioCommands()
 search.value=''
 search.oninput=()=>render(commands)
 box.showModal()
 render(commands)
 search.focus()
}
byId('palette').onclick=open
byId('paletteClose').onclick=()=>box.close()
document.addEventListener('keydown',e=>{
 if((e.ctrlKey||e.metaKey)&&e.code==='KeyK'){
  e.preventDefault()
  if(box.open)box.close()
  else open()
  return
 }
 if(!box.open){
  if(e.key==='Escape'&&!model.hidden&&!document.querySelector('dialog[open]')&&
     byId('otherMenu').hidden&&byId('fileMenu').hidden&&
     (model.matches('.hide-tree,.hide-settings')||['scene','plot'].includes(model.dataset.workspace)))layout('edit')
  return
 }
 e.stopImmediatePropagation()
 if(e.target!==search)return
 if(e.key==='Enter'){
  e.preventDefault()
  byId('paletteResults').children[index]?.click()
 }
 if(actions.length&&['ArrowDown','ArrowUp'].includes(e.key)){
  e.preventDefault()
  index=(index+actions.length+(e.key==='ArrowDown'?1:-1))%actions.length
  highlight()
 }
},true)
