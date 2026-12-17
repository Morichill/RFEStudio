import {esc,icon,num,toast} from './common.js'
import {createViewport,halfExtents} from './viewport.js'

const shapes={film:'Плёнка',circle:'Круг',square:'Квадрат',ellipse:'Эллипс',sphere:'Шар',cone:'Конус',pyramid:'Пирамида'}
const rotatable=l=>['square','ellipse','pyramid'].includes(l.shape)
const round=x=>Number(x.toFixed(7))
const bound=(v,a,b)=>Math.max(a,Math.min(v,b))
const deg=Math.PI/180
const clone=structuredClone
const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b)
const button=(id,label,pic,only=false)=>`<button data-ed="${id}" title="${label}" aria-label="${label}" ${only?'class="icon"':''}>${pic?icon(pic):''}${only?'':label}</button>`
const fields=(list,obj)=>list.map(([k,label])=>`<label>${label}<input type="number" step="any" data-prop="${k}" value="${obj[k]??0}"></label>`).join('')
const points=(x,y)=>num(x,3)+' × '+num(y,3)
const is3d=p=>p.layers.some(l=>l.shape!=='film')

function geometryIssue(p) {
 for(const k of ['px','py','dx','r','t','pad'])if(!(p[k]>0&&p[k]<=1e10))return 'Укажите положительный размер в нм.'
 for(const [i,l] of p.layers.entries()){
  const lead='Слой '+(i+1)+' · '
  if(![l.thickness,l.x,l.y].every(x=>x>0&&x<=1e10))return lead+'размер должен быть положительным.'
  if(![l.cx??0,l.cy??0,l.angle??0].every(Number.isFinite))return lead+'проверьте координаты.'
  if(l.shape==='film')continue
  const [hx,hy]=halfExtents(l)
  if(hx+Math.abs(l.cx||0)>p.px/2+1e-8||hy+Math.abs(l.cy||0)>p.py/2+1e-8)
   return lead+'объект выходит за пределы ячейки. Уменьшите размер или сдвиг.'
 }
 return ''
}

function constraints(p){
 const issue=geometryIssue(p)
 if(!issue&&(is3d(p)||p.mode==='meep')&&Math.min(p.r,p.t)<2*p.dx)
  return 'Для FDTD отодвиньте экраны R и T от образца минимум на 2Δ.'
 if(issue||!is3d(p))return issue
 if(p.layers.some(l=>l.incoherent))return 'Для Meep снимите усреднение фазы у всех плёнок.'
 for(const k of ['px','py']){
  const n=p[k]/p.dx
  if(n<4||Math.abs(n-Math.round(n))>1e-6)return 'Периоды должны быть кратны Δ и не меньше 4Δ.'
 }
 for(const [i,l] of p.layers.entries()){
  if(l.shape==='sphere'&&l.thickness!==l.x)return 'Слой '+(i+1)+' · задайте диаметр шара, чтобы выровнять его высоту.'
  if(l.thickness<p.dx||l.shape!=='film'&&(l.x<p.dx||l.shape==='ellipse'&&l.y<p.dx))
   return 'Слой '+(i+1)+' меньше Δ. Уменьшите шаг или увеличьте размер.'
 }
 return ''
}

export function mount(root,ctx){
 let p,initial,index=0,history=[],future=[],frame=null,grips=[],drag=null,mats=[],dirty=false
 let snap=ctx.getSettings?.()?.snap!==false,grid=true,array=false,planes=false,solo=false
 const $=s=>root.querySelector(s), b=id=>$('[data-ed="'+id+'"]')
 const L=()=>p.layers[index]
 root.classList.add('ed-work')
 root.innerHTML=`
 <div class="ed-bar row">
   <h2>3D-редактор</h2><i></i><span id="edTitle"></span><span id="edDirty"></span><span class="push"></span>
   ${button('undo','Отменить · Ctrl+Z','undo',true)}${button('redo','Повторить · Ctrl+Y','redo',true)}
   ${button('reset','Сбросить')}<button data-ed="apply" class="primary">Применить</button>
 </div>
 <div class="ed-body">
  <aside class="ed-left">
   <div class="row"><h3>Слои</h3><span class="push"></span>${button('add','Добавить','plus')}</div>
   <div class="ed-mini">От источника вдоль +Z <span class="push"></span>нм</div>
   <div id="edStack"></div>
   <div class="row ed-ops">${button('up','Выше','up',true)}${button('down','Ниже','down',true)}${button('copy','Дублировать','copy',true)}<span class="push"></span>${button('del','Удалить слой','trash',true)}</div>
   <div id="edPeriod" class="ed-block"></div>
   <div class="ed-block"><div class="row"><h3>Экраны</h3><span class="push"></span>${button('planes','Показать источник и экраны','layers',true)}</div><div class="ed-pair" id="edScreens"></div></div>
  </aside>
  <div class="ed-mid">
   <div class="ed-views row"><div class="row">${button('iso','3D')}${button('xy','XY')}${button('xz','XZ')}</div>
   <span class="push"></span>${button('solo','Только слой')}${button('array','3 × 3')}${button('grid','Сетка','grid',true)}${button('fit','Вписать','fit',true)}</div>
   <div id="edScene" tabindex="0"></div>
   <div id="edRead"></div>
   <div class="ed-tip" id="edTip"></div>
  </div>
  <aside id="edProps"></aside>
 </div>
 <div class="ed-foot row"><b id="edType"></b><span id="edStatus" role="status"></span><span class="push"></span><span class="ed-key">Колесо · масштаб &nbsp; Shift · панорама &nbsp; Alt · вращение камеры</span></div>`
 const scene=$('#edScene')
 const view=createViewport(scene,id=>{if(typeof id==='number'&&!solo)select(id)},(k,v)=>edit(()=>p[k]=v),overlay)
 view.toggleArray();view.togglePlanes()
 function camera(k){view.view(k)}
 function snapshot(){return {p:clone(p),index}}
 function restore(state){p=state.p;index=state.index}
 function record(before){
  if(equal(before.p,p))return
  history.push(before);if(history.length>80)history.shift();future=[]
 }
 function edit(fn,keepInputs=false){
  if(drag||!p)return
  const before=snapshot()
  try{
   fn()
   const issue=geometryIssue(p)
   if(issue)throw Error(issue)
   if(is3d(p))p.mode='meep'
   record(before)
  }catch(e){restore(before);toast(e.message)}
  // Keep the active DOM nodes stable between numeric edits so Tab and
  // clicking straight into the next input both preserve keyboard focus.
  if(keepInputs){
   for(const input of root.querySelectorAll('input[data-prop]')){
    const k=input.dataset.prop
    const target=['n','k'].includes(k)?L().mat:['px','py','dx','r','t'].includes(k)?p:L()
    if(k==='incoherent')input.checked=!!L().incoherent
    else if(k!=='snap')input.value=target[k]??0
   }
   const row=$('[data-item="'+index+'"]')
   row.querySelector('b').textContent=L().name
   row.querySelector('.nm').textContent=num(L().thickness)
   row.querySelector('.swatch').style.background=L().color
   updateStatus();readout();redraw()
  }else render()
 }
 function select(i){
  if(!drag&&i>=0&&i<p.layers.length){index=i;render();scene.focus({preventScroll:true})}
 }
 function undo(reverse){
  if(drag)return
  const src=reverse?future:history,dst=reverse?history:future
  if(!src.length)return
  dst.push(snapshot());restore(src.pop());render()
 }
 function redraw(){
  view.update(solo?{...p,layers:[L()]}:p,solo?0:index)
 }
 function updateStatus(text=''){
  const problem=constraints(p)
  $('#edType').textContent=is3d(p)?'Meep · 3D':p.mode==='meep'?'Meep · 1D':'TMM'
  const node=$('#edStatus')
  node.textContent=text||problem||'Ячейка '+points(p.px,p.py)+' нм · '+p.layers.length+' сл. · толщина '+num(p.layers.reduce((s,l)=>s+l.thickness,0))+' нм'
  node.classList.toggle('ed-alert',!!(problem||text))
  b('apply').disabled=!!problem||!!drag
  dirty=!equal(initial,p)
  $('#edDirty').textContent=dirty?'Есть изменения':''
  b('undo').disabled=!history.length;b('redo').disabled=!future.length;b('reset').disabled=!dirty
 }
 function materialMenu(l){
  const sources=[...initial.layers,...p.layers]
  const custom=ctx.getCustom?.()||{}
  const ids=new Set([...sources.map(l=>l.mat).filter(m=>typeof m==='string'),...Object.keys(custom).filter(id=>id.startsWith('user:'))])
  mats=[...ids]
  return '<label>Материал<select data-prop="material"><option value="-1">Постоянные n и k</option>'+mats.map((id,j)=>{
   const m=ctx.getMaterial?.(id)
   return '<option value="'+j+'" '+(l.mat===id?'selected':'')+'>'+esc(m?.name||id)+'</option>'
  }).join('')+'</select></label>'
 }
 function render(){
  const l=L(),film=l.shape==='film',ellipse=l.shape==='ellipse',sphere=l.shape==='sphere'
  $('#edTitle').textContent=p.name
  $('#edStack').innerHTML=p.layers.map((item,i)=>`<button data-item="${i}" class="node ${index===i?'active':''}"><span class="swatch" style="background:${esc(item.color)}">${icon(item.shape,17)}</span><span class="txt"><b>${esc(item.name)}</b><small>${i+1} · ${shapes[item.shape]}</small></span><span class="nm">${num(item.thickness)}</span></button>`).join('')
  $('[data-item="'+index+'"]').scrollIntoView({block:'nearest'})
  b('up').disabled=index===0;b('down').disabled=index===p.layers.length-1;b('del').disabled=p.layers.length<=1
  b('add').disabled=b('copy').disabled=p.layers.length>=100
  for(const [k,v] of Object.entries({grid,planes,array,solo}))b(k).classList.toggle('on',v)
  $('#edPeriod').innerHTML=`<h3>Ячейка и сетка</h3>
   <div class="ed-pair">${fields([['px','Период X, нм'],['py','Период Y, нм'],['dx','Шаг Δ, нм']],p)}
   <label class="ed-check" title="Привязка при перетаскивании. Ctrl временно отключает её."><input type="checkbox" data-prop="snap" ${snap?'checked':''}>Привязка</label></div>`
  $('#edScreens').innerHTML=fields([['r','До слоя R, нм'],['t','После T, нм']],p)
  const widthLabel=ellipse?'Ось X, нм':['square','pyramid'].includes(l.shape)?'Сторона, нм':'Диаметр, нм'
  const dims=film?[]:[['x',widthLabel]]
  if(ellipse)dims.push(['y','Ось Y, нм'])
  if(!sphere)dims.push(['thickness',film?'Толщина, нм':'Высота, нм'])
  if(rotatable(l))dims.push(['angle','Угол, °'])
  $('#edProps').innerHTML=`<h3>Слой ${index+1}</h3>
   <div class="row"><input type="color" data-prop="color" value="${esc(l.color)}" aria-label="Цвет слоя"><input data-prop="name" maxlength="70" value="${esc(l.name)}" aria-label="Название слоя"></div>
   <div class="ed-block"><h3>Форма</h3>
   <div class="ed-shapes">${Object.entries(shapes).map(([k,v])=>`<button data-form="${k}" class="${k===l.shape?'on':''}">${icon(k,19)}${v}</button>`).join('')}</div>
   <div class="ed-pair">${fields(dims,l)}</div></div>
   ${film?`<label class="ed-check"><input type="checkbox" data-prop="incoherent" ${l.incoherent?'checked':''}>Усреднение фазы · TMM</label>`:
    `<div class="ed-block"><div class="row"><h3>Центр</h3><span class="push"></span>${button('center','В центр')}</div>
      <div class="ed-pair">${fields([['cx','X, нм'],['cy','Y, нм']],l)}</div>
      <div class="ed-range" id="edEdges"></div></div>`}
   <div class="ed-block">${materialMenu(l)}
   ${typeof l.mat==='string'?'':`<div class="ed-pair">${fields([['n','Показатель n'],['k','Поглощение k']],l.mat)}</div>`}
   <small>Доступны материалы проекта и свои n, k. Полный каталог открывается в «Модели».</small></div>`
  updateStatus();readout();redraw()
 }
 function readout(){
  const l=L(),film=l.shape==='film'
  const [hx,hy]=halfExtents(l)
  if(!film&&$('#edEdges'))$('#edEdges').textContent='Габарит в XY · '+points(2*hx,2*hy)+' нм'
  $('#edRead').textContent=(film?'Плёнка':shapes[l.shape]+'   ·   X '+num(l.cx||0)+'   Y '+num(l.cy||0)+'   ·   '+(l.shape==='ellipse'?points(l.x,l.y):num(l.x))+' нм')+
   '   ·   Z '+num(l.thickness)+' нм'+(rotatable(l)?'   ·   '+num(l.angle||0)+'°':'')
 }
 function changeShape(shape){
  const l=L(),was=l.shape
  if(shape===was)return
  l.shape=shape;l.angle=0
  if(shape==='film'){l.cx=l.cy=0;return}
  l.incoherent=false
  if(was==='film'){
   l.cx=l.cy=0
   if(l.x>Math.min(p.px,p.py))l.x=Math.min(p.px,p.py)*.5
  }
  if(shape==='ellipse'&&l.y>p.py)l.y=p.py*.4
  if(shape==='sphere')l.thickness=l.x
 }
 function add(copy){
  const old=L(),size=Math.min(p.px,p.py)
  const x=Math.min(size,Math.max(p.dx,Math.round(size*.4/p.dx)*p.dx))
  const item=copy?{...clone(old),name:old.name+' · копия'}:
   {shape:'circle',name:'Диск',color:'#b8a7ff',x,y:x,thickness:Math.max(p.dx,Math.round(x/3/p.dx)*p.dx),mat:{id:'constant',n:1.5,k:0},cx:0,cy:0,angle:0}
  p.layers.splice(++index,0,item)
 }
 const actions={
  undo:()=>undo(false),redo:()=>undo(true),
  reset:()=>edit(()=>{p=clone(initial);index=Math.min(index,p.layers.length-1)}),
  apply:()=>{
   if(constraints(p)||drag)return
   try{
    if(ctx.applyProject(clone(p))===true){initial=clone(p);dirty=false;ctx.showPage('model')}
   }catch(e){toast(e.message)}
  },
  center:()=>edit(()=>{L().cx=L().cy=0}),
  up:()=>edit(()=>{const l=p.layers.splice(index,1)[0];p.layers.splice(--index,0,l)}),
  down:()=>edit(()=>{const l=p.layers.splice(index,1)[0];p.layers.splice(++index,0,l)}),
  copy:()=>edit(()=>add(true)),add:()=>edit(()=>add(false)),
  del:()=>edit(()=>{p.layers.splice(index,1);index=Math.min(index,p.layers.length-1)}),
  grid:()=>{grid=!grid;render()},solo:()=>{solo=!solo;render();view.view('fit')},
  planes:()=>{planes=view.togglePlanes();render()},
  array:()=>{array=view.toggleArray();render()},
  fit:()=>camera('fit'),xy:()=>camera('xy'),xz:()=>camera('xz'),iso:()=>camera('iso')
 }
 root.addEventListener('click',e=>{
  const btn=e.target.closest('button')
  if(!btn||btn.disabled||drag||!p)return
  if(btn.dataset.item!=null)select(+btn.dataset.item)
  if(btn.dataset.form)edit(()=>changeShape(btn.dataset.form))
  if(btn.dataset.ed)actions[btn.dataset.ed]?.()
 })
 root.addEventListener('change',e=>{
  const input=e.target,k=input.dataset.prop
  if(!k)return
  if(k==='snap'){snap=input.checked;ctx.saveSettings?.({snap});return}
  edit(()=>{
   const l=L()
   if(k==='name'||k==='color'){l[k]=input.value.trim()||'Слой';return}
   if(k==='material'){
    const id=mats[+input.value]
    l.mat=id||{id:'constant',n:1.5,k:0}
    l.physics=(id&&ctx.getMaterial?.(id)?.physics)||initial.layers.find(q=>q.mat===id)?.physics||''
    return
   }
   if(k==='incoherent'){l.incoherent=input.checked;if(l.incoherent)p.mode='tmm';return}
   let value=input.valueAsNumber
   if(!Number.isFinite(value))throw Error('Введите число.')
   const target=['n','k'].includes(k)?l.mat:['px','py','dx','r','t'].includes(k)?p:l
   if(k==='angle')value%=360
   if(k==='n'&&(value<=0||value>1e10)||k==='k'&&value<0)throw Error('Нужны 0 < n ≤ 10¹⁰ и k ≥ 0.')
   target[k]=value
   if(l.shape==='sphere')l.thickness=l.x
  },k!=='material')
 })

 // All grips lie in the same projected world as the visible sample. Reuse
 // the exact projection captured at pointerdown throughout each operation.
 function overlay(g,f){
  frame=f;grips=[]
  if(!p)return
  const n=f.nodes[solo?0:index],l=L()
  if(!n||!l)return
  const {a,b:cosElev,c,s,P,scale,w}=f
  const film=l.shape==='film',canXY=Math.abs(a)>.12,canZ=Math.abs(cosElev)>.12
  const z=['cone','pyramid'].includes(l.shape)?n.z1:l.shape==='sphere'?(n.z1+n.z0)/2:f.faceDown?n.z0:n.z1
  const cx=film?0:n.cx,cy=film?0:n.cy,center=P(cx,cy,z)
  f.center=center;f.zScale=cosElev*scale*(n.z1-n.z0)/l.thickness
  const local=(u,v)=>P(cx+u*Math.cos(n.theta)-v*Math.sin(n.theta),cy+u*Math.sin(n.theta)+v*Math.cos(n.theta),z)
  function line(a,b,color,width=1,dash=[]){
   g.beginPath();g.setLineDash(dash);g.moveTo(...a);g.lineTo(...b);g.strokeStyle=color;g.lineWidth=width;g.stroke()
  }
  function grip(key,pt,col,label,style='box'){
   const [x,y]=pt
   g.beginPath();g.setLineDash([])
   if(style==='box')g.roundRect(x-5.5,y-5.5,11,11,2)
   else g.arc(x,y,style==='move'?10:7,0,Math.PI*2)
   g.fillStyle=style==='move'?'#102843':col;g.fill()
   g.lineWidth=1.6;g.strokeStyle='#f8fdff';g.stroke()
   if(style==='move'){
    line([x-5,y],[x+5,y],'white',1.8);line([x,y-5],[x,y+5],'white',1.8)
   }else{
    g.font='bold 12px "Segoe UI", Arial';g.textAlign='center';g.textBaseline='middle'
    g.strokeStyle='#102039';g.lineWidth=3
    g.strokeText(label,x,y-15);g.fillStyle=col;g.fillText(label,x,y-15)
   }
   grips.push({key,pt})
  }
  const X=p.px/2,Y=p.py/2,corners=[P(-X,-Y,z),P(X,-Y,z),P(X,Y,z),P(-X,Y,z)]
  if(canXY){
   if(grid){
    // Use a multiple of Δ for the display grid if individual pixels overlap.
    const pitch=p.dx*Math.max(1,Math.ceil(10/(p.dx*scale*Math.abs(a))),Math.ceil(Math.max(X,Y)/(100*p.dx)))
    const limit=Math.floor(Math.max(X,Y)/pitch)
    for(let i=-limit;i<=limit;i++){
     const v=i*pitch,col=i===0?'#dcecff98':'#d0e7ff32'
     if(Math.abs(v)<X)line(P(v,-Y,z),P(v,Y,z),col,.75)
     if(Math.abs(v)<Y)line(P(-X,v,z),P(X,v,z),col,.75)
    }
   }
   for(let j=0;j<4;j++)line(corners[j],corners[(j+1)%4],'#dfedffd9',1.15,[5,4])
  }
  if(canZ&&n.shape!=='sphere'){
   const [hx,hy]=film?[X,Y]:halfExtents(l)
   const left=bound(center[0]-scale*(hx*Math.abs(c)+hy*Math.abs(s))-20,18,w-18)
   const y0=P(cx,cy,n.z0)[1],y1=P(cx,cy,n.z1)[1]
   line([left,y0],[left,y1],'#7eb5ff',1.6)
   line([left-5,y0],[left+5,y0],'#9ec9ff',1.5)
   grip('thickness',[left,y1],'#8fc5ff','Z')
  }
  if(!film&&canXY){
   const axis=(key,r,col)=>{
    const tip=key==='x'?local(r,0):local(0,r)
    const length=Math.hypot(tip[0]-center[0],tip[1]-center[1])||1
    const point=d=>[center[0]+(tip[0]-center[0])*d/length,center[1]+(tip[1]-center[1])*d/length]
    const end=point(Math.max(28,length))
    line(center,end,'#152741a6',3)
    line(center,end,col,1.35)
    grip(key,end,col,key.toUpperCase())
    if(key==='x'&&rotatable(l)){
     const turn=point(Math.max(length,28)+35)
     line(end,turn,'#ffd56d',1.2,[3,3]);grip('angle',turn,'#ffd56d','↻','round')
    }
   }
   axis('x',l.x/2,'#ff9b94')
   if(l.shape==='ellipse')axis('y',l.y/2,'#6bf5c4')
   grip('move',center,'#fff','','move')
  }
  for(const [k,v] of Object.entries({iso:Math.abs(f.az-.56)<1e-5&&Math.abs(f.el-.405)<1e-5,xy:f.top,xz:!canXY&&Math.abs(f.s)<.001}))b(k).classList.toggle('on',v)
  $('#edTip').textContent=!canXY?'Вид сбоку · тяните Z для высоты. Выберите XY для перемещения.':
   film?'Плёнка занимает всю ячейку. Выберите форму справа, чтобы создать островок.':
   'Тяните объект за центр или за поверхность. Метки меняют размер'+(rotatable(l)?' и угол':'')+'.'
 }
 const xy=(x,y,f)=>{
  const u=x/f.scale,v=y/(f.scale*f.a)
  return [u*f.c+v*f.s,-u*f.s+v*f.c]
 }
 function local(e){
  const r=scene.getBoundingClientRect()
  return [e.clientX-r.left,e.clientY-r.top]
 }
 function pick(x,y){
  const grip=grips.findLast(g=>Math.hypot(g.pt[0]-x,g.pt[1]-y)<12)
  if(grip)return grip.key
  if(Math.abs(frame.a)>.12&&L().shape!=='film'&&frame.hit(x,y)===(solo?0:index))return 'move'
  return null
 }
 const pointers={move:'move',angle:'crosshair',x:'ew-resize',y:'ns-resize',thickness:'ns-resize'}
 const hints={move:'Перемещение в XY',angle:'Вращение от X к Y',x:'Размер по локальной X',y:'Размер по локальной Y',thickness:'Размер по Z'}
 scene.addEventListener('pointerdown',e=>{
  if(!frame||drag||e.shiftKey||e.altKey||e.button!==0)return
  const [x,y]=local(e),key=pick(x,y)
  if(!key)return
  e.preventDefault();e.stopPropagation()
  scene.focus({preventScroll:true});scene.setPointerCapture(e.pointerId)
  drag={id:e.pointerId,x,y,key,f:frame,before:snapshot(),moved:false}
  scene.style.cursor=pointers[key]
 },true)
 function gesture(e){
  const [x,y]=local(e),{x:x0,y:y0,key,f,before}=drag
  if(!drag.moved&&Math.hypot(x-x0,y-y0)<3)return
  drag.moved=true
  const l=clone(before.p.layers[index])
  const use=snap&&!e.ctrlKey,step=use?p.dx:0
  const quant=(x,q=step)=>q?round(Math.round(x/q)*q):round(x)
  const [dx,dy]=xy(x-x0,y-y0,f)
  const min=step||Math.min(.01,p.dx)
  let info=''
  if(key==='move'){
   const [hx,hy]=halfExtents(l)
   const constrain=(value,max)=>{
    const edge=step?Math.floor((max+1e-9)/step)*step:max
    return bound(quant(value),-edge,edge)
   }
   l.cx=constrain((l.cx||0)+dx,Math.max(0,p.px/2-hx))
   l.cy=constrain((l.cy||0)+dy,Math.max(0,p.py/2-hy))
  }else if(key==='angle'){
   const phase=(u,v)=>{const [i,j]=xy(u-f.center[0],v-f.center[1],f);return Math.atan2(j,i)}
   l.angle=quant((l.angle||0)+(phase(x,y)-phase(x0,y0))/deg,use?5:0)%360
  }else if(key==='thickness'){
   l.thickness=Math.max(min,quant(l.thickness+(y-y0)/f.zScale))
  }else{
   const theta=(l.angle||0)*deg
   const dr=key==='x'?dx*Math.cos(theta)+dy*Math.sin(theta):dy*Math.cos(theta)-dx*Math.sin(theta)
   const prior=l[key]
   l[key]=Math.max(min,quant(l[key]+2*dr))
   const fits=()=>{
    const [hx,hy]=halfExtents(l)
    return hx+Math.abs(l.cx||0)<=p.px/2+1e-9&&hy+Math.abs(l.cy||0)<=p.py/2+1e-9
   }
   if(!fits()){
    let a=prior,b=l[key]
    for(let i=0;i<42;i++){l[key]=(a+b)/2;if(fits())a=l[key];else b=l[key]}
    l[key]=step?Math.max(prior,Math.floor((a+1e-9)/step)*step):a
    info='Достигнута граница ячейки'
   }
   if(l.shape==='sphere')l.thickness=l.x
  }
  const old=L();p.layers[index]=l
  const issue=geometryIssue(p)
  if(issue)p.layers[index]=old
  for(const k of ['cx','cy','angle','thickness','x','y']){
   const input=$('[data-prop="'+k+'"]')
   if(input)input.value=L()[k]??0
  }
  updateStatus(issue||info);readout();redraw()
 }
 scene.addEventListener('pointermove',e=>{
  if(drag){
   e.stopPropagation()
   if(e.pointerId===drag.id)gesture(e)
   return
  }
  if(!frame||e.buttons)return
  const key=e.altKey||e.shiftKey?null:pick(...local(e))
  if(scene.firstElementChild){
   scene.firstElementChild.style.cursor=pointers[key]||(e.shiftKey?'move':'grab')
   if(key){scene.firstElementChild.title=hints[key]+' · Ctrl без привязки';e.stopPropagation()}
  }
 },true)
 function finish(cancel){
  if(!drag)return
  const current=drag;drag=null
  if(scene.hasPointerCapture(current.id))scene.releasePointerCapture(current.id)
  if(cancel)restore(current.before)
  else record(current.before)
  scene.style.cursor='';render()
 }
 for(const evt of ['pointerup','pointercancel','lostpointercapture'])scene.addEventListener(evt,e=>{
  if(!drag||drag.id!==e.pointerId)return
  e.stopPropagation();finish(e.type!=='pointerup')
 },true)
 window.addEventListener('keydown',e=>{
  if(root.hidden||!p||document.querySelector('dialog[open]')||e.target.matches('input,select,textarea'))return
  if(e.key==='Escape'){finish(true);return}
  if(drag)return
  if((e.ctrlKey||e.metaKey)&&['z','y'].includes(e.key.toLowerCase())){
   e.preventDefault();undo(e.shiftKey||e.key.toLowerCase()==='y')
  }
  if(e.key==='Delete'&&!b('del').disabled)actions.del()
  if(e.key.startsWith('Arrow')&&L().shape!=='film'){
   e.preventDefault()
   const d=(snap?p.dx:1)*(e.shiftKey?10:1)
   edit(()=>{const l=L(),horizontal=['ArrowLeft','ArrowRight'].includes(e.key),k=horizontal?'cx':'cy'
    l[k]=round((l[k]||0)+(['ArrowLeft','ArrowUp'].includes(e.key)?-d:d))
   })
  }
 })
 window.addEventListener('beforeunload',e=>{
  if(!root.hidden&&dirty){e.preventDefault();e.returnValue=''}
 })
 return {
  open(){
   if(p&&dirty&&equal(ctx.getProject(),initial)){render();return}
   initial=clone(ctx.getProject());p=clone(initial);history=[];future=[];dirty=false
   index=bound(ctx.getLayer?.()||0,0,p.layers.length-1)
   render();camera('iso')
  },
  draft(){
   if(!dirty)return null
   const problem=constraints(p)
   if(problem)throw Error(problem)
   return clone(p)
  },
  leave(){
   if(drag)finish(true)
   if(dirty&&!window.confirm('В 3D-редакторе есть неприменённые изменения. Закрыть редактор и отбросить их?'))return false
   dirty=false;return true
  }
 }
}
