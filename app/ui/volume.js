import {api,esc,num,pct,icon,chart,csv,toast,dialog,table,download} from './common.js'
import {viewport} from './volumeView.js'
import {deviceChoice,computeGPU,configure} from './hardware.js'
import {controls,display,importCAD} from './lab.js'
const primitives={box:'Блок',cylinder:'Цилиндр',ellipsoid:'Эллипсоид',cone:'Конус',pyramid:'Пирамида',ring:'Кольцо'}
const shapes={...primitives,mesh:'STL / STEP',polygon:'GDSII'}
const ops={add:'Объединить',cut:'Вычесть',keep:'Пересечь'}
const colors=['#73b3df','#20c7bf','#efac65','#9686e1','#ef818d','#7fd29e']
const names={x:'X',y:'Y',z:'Z',a:'Размер X',b:'Размер Y',h:'Высота',rx:'Вокруг X',ry:'Вокруг Y',rz:'Вокруг Z',wall:'Стенка',n:'n',k:'k',theta:'Угол θ, °',phi:'Азимут φ, °',kx:'kₓ / 2π',ky:'kᵧ / 2π',px:'Период X',py:'Период Y',depth:'Глубина Z',dx:'Шаг',pad:'Отступ',pml:'Толщина PML',decay:'Затухание, T',r:'Экран R',t:'Экран T',lo:'λ от, нм',hi:'λ до, нм',count:'Точек',start:'От',end:'До'}
const obj=(i,t={})=>({shape:'box',name:'Объект '+(i+1),color:colors[i%6],op:'add',enabled:true,x:0,y:0,z:100,a:120,b:120,h:120,rx:0,ry:0,rz:0,wall:30,n:1.9,k:0,mat:'',...t})
function example(){
 return {px:480,py:360,depth:240,dx:20,r:260,t:260,pad:200,pml:400,decay:24,theta:0,phi:0,fixed:false,kx:0,ky:0,pol:'s',lo:600,hi:700,count:1,axes:[],objects:[
 obj(0,{name:'Подложка SiO₂',a:480,b:360,h:80,z:200,n:1.46,mat:'main/SiO2/Malitson'}),
 obj(1,{name:'Резонатор',shape:'cylinder',x:-100,a:220,b:220,n:2.2}),
 obj(2,{name:'Канал',op:'cut',shape:'cylinder',x:-100,a:100,b:100}),
 obj(3,{name:'Планка A',x:110,y:-70,a:160,b:60,rz:20,n:2.2}),
 obj(4,{name:'Планка B',x:110,y:70,a:160,b:60,rz:-20,n:2.2})]}
}
const clone=structuredClone
const option=(items,s)=>Object.entries(items).map(([k,v])=>`<option value="${esc(k)}" ${k===String(s)?'selected':''}>${esc(v)}</option>`).join('')
const btn=(a,t,h='')=>`<button data-action="${a}" title="${esc(h)}">${t}</button>`
const field=(target,q,k)=>`<label>${names[k]}<input type="number" step="any" data-key="${target}:${k}" value="${esc(q[k])}"></label>`
const fields=(t,q,keys,n=3)=>`<div class="vfields" style="--cols:${n}">${keys.map(k=>field(t,q,k)).join('')}</div>`
const select=(t,k,items,s)=>`<select aria-label="${esc(k)}" data-key="${t}:${k}">${option(items,s)}</select>`
export function mount(root,ctx){
 const $=id=>root.querySelector('#v'+id)
 let studyData=null,controller=null,comparison={}
 let c,index=1,busy=false,bricks=[],past=[],future=[],panel='object',last=null,stamp=0,timer,snap=true,notice=''
 root.innerHTML=`<div class="vtop">${btn('load','Из модели','Создать сцену из текущей стопки слоёв')}${btn('demo','Пример')}${btn('clear','Очистить')}<i></i>${btn('undo',icon('undo'),'Отменить') }${btn('redo',icon('redo'),'Повторить')}<span class="push"></span>${btn('import','Импорт') }${btn('analysis','Анализ 3D') }${btn('maps','Анализ · итог') }${btn('check','CPU / GPU')}<button id="vRun" class="primary" data-action="run"></button></div>
 <div class="vbody"><div class="vleft"><div class="vpad"><h3>Геометрия <small>нм</small></h3><div id="vShapes">${Object.entries(primitives).map(([k,t])=>btn('add-'+k,'+ '+t)).join('')}</div>
 <input id="vSearch" type="search" placeholder="Поиск по объектам"></div>
 <div id="vList"></div><div class="vfoot">${btn('up','↑','Раньше') }${btn('down','↓','Позже')}${btn('duplicate',icon('copy'),'Дублировать')}${btn('array','Массив') }${btn('delete','×','Удалить')}</div></div>
 <div class="vcenter"><div class="vstage"><div class="vbar">${['iso','xy','xz','yz'].map(m=>btn('cam-'+m,m==='iso'?'3D':m.toUpperCase())).join('')}<span class="push"></span><select id="vTool" aria-label="Инструмент"><option value="move">Сдвиг</option><option value="size">Размер</option><option value="turn">Поворот</option></select><label><input id="vSnap" type="checkbox" checked> По сетке</label>${btn('image','PNG')}</div>
 <canvas id="vCanvas"></canvas><div id="vInfo"></div></div>
 <div class="vresults"><div class="vbar"><b>Результаты</b><span class="push"></span><select id="vCase" aria-label="График"></select>${btn('table','Таблица')}${btn('csv','CSV')}</div>
 <div id="vValues"></div><div id="vPlot"></div></div></div>
 <div class="vright"><div class="vnav">${[['object','Объект'],['source','Область'],['series','Серия']].map(([k,t])=>btn('tab-'+k,t)).join('')}</div><div id="vProps"></div></div></div>
 <div class="vbottom"><progress id="vProg" value="0" max="100"></progress><span id="vStatus"></span><span class="push"></span>${btn('notes','Замечания')}</div>`
 const view=viewport($('Canvas'),{busy:()=>busy,snap:()=>snap,tool:()=>$('Tool').value,select:i=>{index=i;panel='object';list();props();buttons()},position:(id,diff,start)=>{
  if(start)remember()
  Object.assign(c.objects[id],diff)
  for(const [k,v] of Object.entries(diff)){let f=root.querySelector('[data-key="o:'+k+'"]');if(f)f.value=v}
  change(38)
 }})
 function status(text){$('Status').textContent=text;$('Status').title=text}
 function persist(){ctx.saveSettings({config:c,index,last})}
 function remember(){past.push([clone(c),index]);if(past.length>40)past.shift();future=[]}
 function change(ms=0){
  studyData=null
  if(last){last=null;plot()}
  $('Prog').value=0
  persist();buttons();preview(ms)
 }
 function preview(ms){
  const token=++stamp;clearTimeout(timer)
  timer=setTimeout(async()=>{
   try{
    const v=await api('volume-preview',{objects:c.objects,...Object.fromEntries(['theta','phi','kx','ky','fixed','pol','px','py','dx','r','t','pad','pml','depth','decay'].map(k=>[k,c[k]]))})
    if(token!==stamp)return
    bricks=v.blocks;notice=v.warnings.join('\n')
    view.update(c,bricks,index)
    $('Info').textContent=`${c.px} × ${c.py} × ${c.depth} нм   ·   Δ ${c.dx} нм   ·   ${v.filled.toLocaleString('ru')} вокс.   ·   ${bricks.length} бл.`
    if(!busy&&!last)status(v.warnings[0]||'Тяните объект · Shift — по Z · Фон — вращение · ПКМ — сдвиг')
   }catch(e){if(token===stamp){bricks=[];view.update(c,[],index);$('Info').textContent='Проверьте геометрию';status(e.message)}}
  },ms)
 }
 function list(){
  let top=$('List').scrollTop,q=$('Search').value.toLowerCase()
  $('List').innerHTML=c.objects.map((o,i)=>!o.name.toLowerCase().includes(q)?'':`<div class="vitem ${i===index?'picked':''}"><input type="checkbox" data-enable="${i}" aria-label="Участвует" ${o.enabled?'checked':''}><button data-action="pick-${i}"><i style="background:${/^#[\da-f]{6}$/i.test(o.color)?o.color:'#768abd'}"></i><span>${esc(o.name)}<small>${i+1} · ${shapes[o.shape]} · ${ops[o.op]}</small></span></button></div>`).join('')||'<p class="hint">Добавьте фигуру или измените поиск.</p>'
  $('List').scrollTop=top
 }
 function buttons(){
  $('Run').textContent=busy?'Остановить':c.axes.length?'Запустить серию':'Рассчитать'
  $('Run').classList.toggle('danger',busy)
  root.querySelectorAll('[data-action]').forEach(b=>{
   const a=b.dataset.action
   b.disabled=a==='maps'&&!studyData||(busy&&!/^(run|cam-|image|notes)/.test(a))||a==='undo'&&!past.length||a==='redo'&&!future.length||a==='up'&&index<=0||a==='down'&&index>=c.objects.length-1||['duplicate','array','delete'].includes(a)&&!c.objects.length||['csv','table'].includes(a)&&!last
   if(a.startsWith('tab-'))b.classList.toggle('active',a==='tab-'+panel)
  })
  root.querySelectorAll('#vProps input,#vProps select,#vList input').forEach(e=>e.disabled=busy)
 }
 function props(){
  let o=c.objects[index],html=''
  if(panel==='object')html=!o?'<p>Добавьте фигуру слева.</p>':`<h3>Объект ${index+1}</h3>
  <div class="vname"><input type="color" data-key="o:color" value="${esc(o.color)}"><input data-key="o:name" value="${esc(o.name)}" maxlength="80"></div>
  <div class="vfields" style="--cols:2">${select('o','shape',o.tri||o.paths?{[o.shape]:shapes[o.shape]}:primitives,o.shape)}${select('o','op',ops,o.op)}</div>
  <h4>Центр · нм</h4>${fields('o',o,['x','y','z'])}
  <h4>Габариты · нм</h4>${fields('o',o,['a','b','h'])}${o.shape==='ring'?field('o',o,'wall'):''}
  <h4>Поворот · °</h4>${fields('o',o,['rx','ry','rz'])}
  ${o.op==='add'?`<h4>Материал</h4><div class="vmat">${esc(o.mat||'Постоянные n и k')}</div><div class="vbar">${btn('material','Каталог…')}${btn('constant','Задать n, k')}</div>${o.mat?'':fields('o',o,['n','k'],2)}`:'<p>Операция действует на результат всех предыдущих строк. Материалы сохраняются у оставшейся части.</p>'}
  <p>Начало XY в центре ячейки. Свет идёт от Z = 0 в сторону +Z. Для шара или круглого цилиндра задайте равные диаметры. Вне ячейки объекты обрезаются.</p>`
  if(panel==='source')html=`<h3>Ячейка · нм</h3>${fields('c',c,['px','py','depth'])}${fields('c',c,['dx','r','t'])}${fields('c',c,['pad','pml','decay'])}
  <h4>Источник в воздухе</h4>${fields('c',c,['lo','hi','count'])}
  ${select('c','pol',{s:'s · TE',p:'p · TM'},c.pol)}
  <h4>Границы Блоха · X, Y</h4>${select('c','fixed',{false:'Фиксированный угол',true:'Фиксированный k∥'},c.fixed)}
  ${c.fixed?fields('c',c,['kx','ky'],2):fields('c',c,['theta','phi'],2)}
  <p>${c.fixed?'Компоненты k / 2π в мкм⁻¹. Угол зависит от λ. При k = 0 используется сохранённый азимут.':'θ от +Z, до 75°. φ от X к Y. На каждой длине волны пересчитывается фаза Блоха.'} Границы по Z — PML. Экраны R и T отстоят от граней области на указанные расстояния.</p>`
  if(panel==='series'){
   html='<h3>Серия расчётов</h3><p>Все комбинации одной или двух осей. Спектр задаётся в разделе «Область».</p>'
   c.axes.forEach((a,i)=>{
    const dest=Object.fromEntries(c.objects.map((o,j)=>[j,(j+1)+' · '+o.name]))
    const keys=a.index<0?[...(c.fixed?['kx','ky']:['theta','phi']),'px','py','depth','dx','pml','pad','r','t','decay']:['x','y','z','a','b','h','rx','ry','rz',...(c.objects[a.index]?.shape==='ring'?['wall']:[]),...(!c.objects[a.index]?.mat&&c.objects[a.index]?.op==='add'?['n','k']:[])]
    html+=`<h4>Ось ${i+1} ${btn('delaxis-'+i,'Убрать')}</h4>${select(i,'index',{'-1':'Источник и область',...dest},a.index)}${select(i,'key',Object.fromEntries(keys.map(k=>[k,names[k]])),a.key)}${fields(i,a,['start','end','count'])}`
   })
   html+=`${c.axes.length<2?btn('axis','+ Параметр'):''}<h4>Объём серии</h4><p>${c.axes.reduce((v,a)=>v*a.count,1)} вар. × ${c.count} дл. волн × 2 запуска. До 10 000 пар. Для обычного расчёта удалите оси.</p>${btn('example','Пример серии')}<p>Пример заменит сцену тонкой плёнкой. Предыдущую сцену можно вернуть стрелкой отмены.</p>`
  }
  $('Props').innerHTML=html;buttons()
 }
 function redraw(){list();props();change()}
 function plot(){
  const data=last?.rows||[]
  const cases=[...new Map(data.map(r=>[r.case,r])).values()]
  $('Case').innerHTML=(c.axes.length===2&&cases.length>1?option({R:'Карта R',T:'Карта T',A:'Карта A'},'R'):'')+(cases.length>1?'<option value="0">Серия · средние</option>':'')+cases.map(r=>`<option value="${r.case}">№ ${r.case} · ${r.values.map((v,i)=>names[c.axes[i].key]+' '+num(v)).join(' · ')||'Спектр'}</option>`).join('')
  $('Case').hidden=!data.length
  $('Values').innerHTML=''
  if(!data.length){$('Plot')._observer?.disconnect();$('Plot').innerHTML='<div class="empty">Задайте параметры и запустите расчёт</div>';return}
  renderGraph()
 }
 function matrix(metric,data){
  const box=$('Plot'),canvas=document.createElement('canvas'),[a,b]=c.axes
  const cells=new Map()
  for(let r of data){
   let t=cells.get(r.case)||{sum:0,n:0,params:r.values}
   t.sum+=r[metric];t.n++;cells.set(r.case,t)
  }
  box._observer?.disconnect();box.replaceChildren(canvas)
  let min=Infinity,max=-Infinity
  for(let t of cells.values()){t.mean=t.sum/t.n;min=Math.min(min,t.mean);max=Math.max(max,t.mean)}
  const caption=$('Values')
  caption.textContent=metric+' · среднее по λ   '+pct(min)+' … '+pct(max)+'   ·   Щелчок открывает спектр'
  let dx,dy
  function draw(){
   const w=box.clientWidth,h=box.clientHeight,d=devicePixelRatio
   if(w<150||h<35)return
   canvas.width=w*d;canvas.height=h*d;canvas.style.cssText='width:100%;height:100%;cursor:crosshair'
   const g=canvas.getContext('2d');g.scale(d,d)
   dx=(w-147)/a.count;dy=(h-31)/b.count
   g.font='11px Segoe UI,sans-serif';g.textAlign='center'
   for(let [id,t] of cells){
    const j=(id-1)%b.count,i=Math.floor((id-1)/b.count)
    const f=(t.mean-min)/(max-min||1)
    g.fillStyle='hsl('+(219-174*f)+' 75% '+(29+32*f)+'%)'
    g.fillRect(73+i*dx,(b.count-1-j)*dy,Math.ceil(dx),Math.ceil(dy))
    if(dx>58&&dy>22){g.fillStyle=f<.6?'white':'#08263a';g.fillText(pct(t.mean),73+(i+.5)*dx,(b.count-.5-j)*dy+4)}
   }
   g.fillStyle='#455a71'
   for(let i=0;i<a.count;i+=Math.max(1,Math.ceil(52/dx)))g.fillText(num(a.start+i*(a.end-a.start)/Math.max(1,a.count-1)),73+(i+.5)*dx,h-16)
   for(let j=0;j<b.count;j+=Math.max(1,Math.ceil(16/dy)))g.fillText(num(b.start+j*(b.end-b.start)/Math.max(1,b.count-1)),41,(b.count-.5-j)*dy+4)
   g.fillText(names[a.key]||a.key,w/2,h-3)
   g.save();g.translate(11,(h-31)/2);g.rotate(-Math.PI/2);g.fillText(names[b.key]||b.key,0,0);g.restore()
   const grad=g.createLinearGradient(0,h-31,0,0)
   for(let i=0;i<=10;i++)grad.addColorStop(i/10,'hsl('+(219-17.4*i)+' 75% '+(29+3.2*i)+'%)')
   g.fillStyle=grad;g.fillRect(w-66,0,9,h-31)
   g.fillStyle='#354a6b';g.fillText(pct(max),w-27,12);g.fillText(pct(min),w-27,h-32)
  }
  function position(e){
   const i=Math.floor((e.offsetX-73)/dx),j=b.count-1-Math.floor(e.offsetY/dy)
   return i>=0&&i<a.count&&j>=0&&j<b.count?i*b.count+j+1:0
  }
  canvas.onmousemove=e=>{
   let n=position(e),t=cells.get(n)
   if(t)caption.textContent='№ '+n+'   ·   '+t.params.map((v,i)=>names[c.axes[i].key]+' '+num(v)).join('   ·   ')+'   ·   '+metric+' '+pct(t.mean)
  }
  canvas.onclick=e=>{let n=position(e);if(cells.has(n)){$('Case').value=n;renderGraph()}}
  box._observer=new ResizeObserver(draw);box._observer.observe(box);draw()
 }

 function renderGraph(){
  if(['R','T','A'].includes($('Case').value))return matrix($('Case').value,last.rows)
  let n=+$('Case').value,d=last.rows
  const lines=[],byAxis=!n&&c.axes.length===1&&c.axes[0].start<c.axes[0].end
  if(n)for(const r of d){if(r.case===n)lines.push([r.wavelength,r.R,r.T,r.A])}
  else{
   const group=new Map()
   for(const r of d){
    if(!group.has(r.case))group.set(r.case,[0,0,0,0])
    let v=group.get(r.case);v[0]++;v[1]+=r.R;v[2]+=r.T;v[3]+=r.A
   }
   for(let [j,v] of group)lines.push([byAxis?c.axes[0].start+(j-1)*(c.axes[0].end-c.axes[0].start)/Math.max(1,c.axes[0].count-1):j,...v.slice(1).map(x=>x/v[0])])
  }
  chart($('Plot'),lines,['R','T','A'],true,r=>$('Values').innerHTML=`${n?num(r[0])+' нм':byAxis?names[c.axes[0].key]+' '+num(r[0]):'№ '+r[0]} <b>R ${pct(r[1])}</b> <b>T ${pct(r[2])}</b> <b>A ${pct(r[3])}</b>`,n?'нм':byAxis?c.axes[0].key:'№')
 }
 const dataRows=()=>last.rows.map(r=>[r.case,...r.values,r.wavelength,r.theta,r.phi,r.kx,r.ky,r.R,r.T,r.A])
 const headers=()=>['№',...c.axes.map(a=>(a.index<0?'cell':'obj'+(a.index+1))+'_'+a.key),'λ_nm','θ_deg','φ_deg','kx_2π_um','ky_2π_um','R','T','A']
 function input(){
  const p={...clone(ctx.getProject()),...Object.fromEntries(['px','py','dx','r','t','pad','pml','decay','lo','hi','count'].map(k=>[k,c[k]])),mode:'meep',pol:'Ex',layers:[{name:'Ячейка',shape:'film',thickness:c.depth,x:c.px,y:c.py,mat:{id:'constant',n:1,k:0},color:'#bbbbbb'}]}
  if(!Number.isInteger(c.count)||c.count<1||c.count>5001)throw Error('Выберите 1–5001 точку спектра.')
  const custom={}
  for(const o of c.objects)if(o.mat&&ctx.getCustom()[o.mat])custom[o.mat]=ctx.getCustom()[o.mat]
  return [p,{...c,custom}]
 }
 function task(opt){
  const [p,cad]=input()
  if(opt){
   cad.lab=opt
   if(!['floquet','rcwa'].includes(opt.kind)){cad.axes=[];p.count=cad.count=1}
  }
  p.layers[0].shape='circle';p.layers[0].x=p.layers[0].y=c.dx
  p.wavelengths=Array.from({length:p.count},(_,i)=>+(p.lo+(p.hi-p.lo)*i/Math.max(1,p.count-1)).toPrecision(12))
  return {project:p,cad,materials:{}}
 }
 function hardware(){try{configure(task(),'volume',busy,buttons)}catch(e){toast(e.message)}}
 function maps(){
  if(studyData)display(c,studyData,a=>{
   remember();c.objects[a.index][a.key]=a.best;index=a.index;redraw()
  },comparison,ref=>{
   ctx.setSpecular(ref)
   document.getElementById('dialog').close()
   ctx.showPage('rf')
  },file=>{
   document.getElementById('dialog').close()
   ctx.openRfFile(file)
  })
 }
 async function run(opt){
  if(busy){if(controller)controller.abort();else await ctx.stopStudy();return}
  try{
   const [p,options]=input()
   if(opt){
    options.lab=opt
    if(!['floquet','rcwa'].includes(opt.kind)){options.axes=[];p.count=options.count=1}
   }
   busy=true;last=null;studyData=null;plot();buttons()
   const progress=(v,msg)=>{$('Prog').value=v;status(msg)}
   if(deviceChoice()==='GPU'&&(!opt||opt.kind==='field')&&!options.axes.length){
    controller=new AbortController()
    last=await computeGPU(task(opt),controller.signal,(v,m)=>progress(v*100,m))
    last.rows=last.rows.map(r=>({...r,values:[],case:1,theta:0,phi:0,kx:0,ky:0}))
   }else last=await ctx.study('volume',p,options,progress)
   studyData=last.analysis;delete last.analysis
   if(opt){
    if(!['floquet','rcwa'].includes(opt.kind))last.rows.forEach(r=>r.values=c.axes.map(a=>(a.index<0?c:c.objects[a.index])[a.key]))
    if(!root.hidden&&!document.getElementById('dialog').open)maps()
   }

   plot();persist();status((last.backend||'Meep · CPU')+' · '+last.rows.length+' точек · Замечания: '+last.warnings.length)
  }catch(e){status(e.message);toast(e.message)}finally{controller=null;busy=false;buttons();persist()}
 }
 function fromModel(){
  let p=ctx.getProject()
  if(p.layers.some(l=>l.incoherent))throw Error('Сначала отключите усреднение фазы в слоях.')
  let depth=0
  let objects=p.layers.map((l,i)=>{
   let shape=({film:'box',square:'box',circle:'cylinder',ellipse:'cylinder',sphere:'ellipsoid',cone:'cone',pyramid:'pyramid'})[l.shape]
   let t=obj(i,{name:l.name,shape,color:l.color,x:l.cx||0,y:l.cy||0,z:depth+l.thickness/2,a:l.shape==='film'?p.px:l.x,b:l.shape==='film'?p.py:l.shape==='ellipse'?l.y:l.x,h:l.thickness,rz:l.angle||0,...(typeof l.mat==='string'?{mat:l.mat}:{n:l.mat.n,k:l.mat.k})})
   depth+=l.thickness;return t
  })
  return {...example(),...Object.fromEntries(['px','py','dx','r','t','pml','pad','decay','lo','hi','count'].map(k=>[k,p[k]])),depth:Math.ceil(depth/p.dx)*p.dx,pol:p.pol==='Ex'?'p':'s',objects}
 }


 function array(){
  dialog('Прямоугольный массив',`<p>Исходный объект входит в массив. Шаг задаётся между центрами в нм.</p><div class="vfields" style="--cols:2">${['X','Y','Z'].map((a,i)=>`<label>Число по ${a}<input id="vn${i}" type="number" value="${i?1:2}"></label><label>Шаг по ${a}<input id="vs${i}" type="number" value="${i===2?80:120}"></label>`).join('')}</div><button id="vBuild" class="primary">Создать массив</button>`,420)
  const get=(k,i)=>document.getElementById('v'+k+i).valueAsNumber
  document.getElementById('vBuild').onclick=()=>{
   let n=[0,1,2].map(i=>get('n',i)),s=[0,1,2].map(i=>get('s',i))
   if(n.some(x=>!Number.isInteger(x)||x<1)||s.some(x=>!Number.isFinite(x))||n[0]*n[1]*n[2]>5000)return toast('Проверьте параметры. До 5000 копий за одну операцию.')
   remember();const o=c.objects[index]
   for(let i=0;i<n[0];i++)for(let j=0;j<n[1];j++)for(let k=0;k<n[2];k++)if(i+j+k)c.objects.push({...o,name:o.name+' · '+[i,j,k].join(','),x:o.x+i*s[0],y:o.y+j*s[1],z:o.z+k*s[2]})
   document.getElementById('dialog').close();redraw()
  }
 }
 function editAction(a){
  const [k,v]=a.split('-'),o=c.objects[index]
  if(k==='run')return run()
  if(k==='cam')return view.orient(v)
  if(k==='image'){$('Canvas').toBlob(b=>{let link=document.createElement('a');link.href=URL.createObjectURL(b);link.download='RFE-scene.png';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),3000)});return}
  if(k==='notes')return dialog('Проверки расчёта','<p style="white-space:pre-wrap">'+esc(last?.warnings.join('\n')||notice||'Замечаний нет')+'</p>')
  if(busy)return
  if(k==='pick'){index=+v;panel='object';list();props();view.update(c,bricks,index);persist();return}
  if(k==='tab'){panel=v;props();return}
  if(k==='material'){ctx.pickVolume(index,o.name);return}
  if(k==='table')return dialog('Результаты · доли мощности',table(headers(),dataRows().map(r=>r.map(x=>num(x,7)))),1050)
  if(k==='csv')return csv('RFE-series',headers(),dataRows())
  if(k==='array')return array()
  if(k==='check')return hardware()
  if(k==='analysis')return analysisControls()
  if(k==='maps')return maps()
  if(k==='import')return importCAD(c,t=>{remember();index=c.objects.length;c.objects.push(obj(index,t));panel='object';redraw()})
  if(k==='undo'||k==='redo'){
   const [src,dest]=k==='undo'?[past,future]:[future,past]
   if(!src.length)return
   dest.push([clone(c),index]);[c,index]=src.pop()
  }else{
   remember()
   if(k==='add'||k==='duplicate'){
    c.objects.push(k==='add'?obj(c.objects.length,{shape:v,name:shapes[v]+' '+(c.objects.length+1),z:c.depth/2}):{...o,x:o.x+c.dx,name:o.name+' · копия'})
    index=c.objects.length-1;panel='object';$('Search').value=''
   }
   if(k==='constant')o.mat=''
   if(k==='delete'){
    c.objects.splice(index,1);c.axes=c.axes.filter(a=>a.index!==index)
    c.axes.forEach(a=>{if(a.index>index)a.index--});index=Math.max(0,Math.min(index,c.objects.length-1))
   }
   if(k==='up'||k==='down'){
    let j=index+(k==='up'?-1:1)
    c.objects[index]=c.objects[j];c.objects[j]=o
    for(const a of c.axes)a.index=a.index===index?j:a.index===j?index:a.index
    index=j
   }
   if(['demo','clear','load','example'].includes(k)){
    comparison={}
    c=k==='load'?fromModel():example();index=0
    if(k==='clear')c.objects=[]
    if(k==='example')Object.assign(c,{px:120,py:120,depth:120,objects:[obj(0,{name:'Плёнка',n:1.5,z:60})],axes:[{index:-1,key:'theta',start:0,end:45,count:4}]})
    else panel='object'
    $('Search').value='';view.orient('iso')
   }
   if(k==='axis'){
    const a=c.axes.length
    c.axes.push(a&&o?{index,key:'rz',start:0,end:90,count:3}:{index:-1,key:c.fixed?(a?'ky':'kx'):(a?'phi':'theta'),start:0,end:c.fixed?.5:30,count:3})
   }
   if(k==='delaxis')c.axes.splice(+v,1)
  }
  redraw();root.querySelector('.vitem.picked')?.scrollIntoView({block:'nearest'})
 }
 function analysisControls(){
  return controls(c,index,run,loadAbsorber,opt=>{
   const {project,cad}=task(opt)
   return ctx.studyCheck('volume',project,cad)
  })
 }
 function loadAbsorber(film=false){
  const modal=document.getElementById('dialog')
  const title=film?'Плёнка · сверка S':'ИК-поглотитель · пример RCWA'
  const about=film?'Плёнка толщиной 48 мкм в воздухе, поляризация s, нормальное падение. После расчёта выберите «Сравнить с Touchstone» и откройте пример «Плёнка · сверка S» в радиофизике.':
   'Два островка на подложке, поляризация p, диапазон 68–76 мкм. Расчёт охватывает три угла падения и девять длин волн.'
  dialog(title,`<p>${about}</p>
   <p>Пример заменит текущую сцену 3D и очистит результаты. Геометрию можно вернуть кнопкой «Отменить».</p>
   <div class="row"><button id="vLoadAbsorber" class="primary">Открыть пример</button><button id="vBackToAnalysis">Назад</button></div>`,480)
  document.getElementById('vBackToAnalysis').onclick=analysisControls
  const button=document.getElementById('vLoadAbsorber')
  button.onclick=async()=>{
   button.disabled=true
   try{
    const config=await api('rcwa-example',{name:film?'film':'absorber'})
    if(!modal.open||!button.isConnected||busy)return
    remember()
    c=config;index=0;panel='source';comparison={}
    $('Search').value='';view.orient('iso');redraw()
    analysisControls()
   }catch(error){button.disabled=false;toast(error.message)}
  }
 }
 root.onclick=e=>{
  const b=e.target.closest('[data-action]')
  if(b)try{editAction(b.dataset.action)}catch(err){toast(err.message)}
 }
 $('Search').oninput=list
 $('Case').onchange=renderGraph
 root.onchange=e=>{
  const input=e.target
  if(input===$('Snap')){snap=input.checked;return}
  if(busy)return
  if(input.dataset.enable!=null){remember();c.objects[+input.dataset.enable].enabled=input.checked;redraw();return}
  if(!input.dataset.key)return
  let [target,k]=input.dataset.key.split(':')
  let t=target==='o'?c.objects[index]:target==='c'?c:c.axes[+target]
  let value=input.value
  if(k==='fixed')value=value==='true'
  if(input.type==='number'||k==='index'){
   if(!value||!Number.isFinite(+value)){input.value=t[k];return}
   value=+value
  }
  if(value===t[k])return
  remember();t[k]=value
  if(k==='index')t.key=value<0?(c.fixed?'kx':'theta'):'x'
  if(k==='key'||k==='index'){
   const base=(t.index<0?c:c.objects[t.index])[t.key]
   t.start=base
   t.end=base+(['n','k','kx','ky'].includes(t.key)?.1:['rx','ry','rz','phi','theta'].includes(t.key)?15:t.key==='decay'?10:c.dx*(t.count-1))
  }
  if(k==='shape'&&value!=='ring')c.axes=c.axes.filter(a=>a.index!==index||a.key!=='wall')
  if(k==='op'&&value!=='add')c.axes=c.axes.filter(a=>a.index!==index||!['n','k'].includes(a.key))
  if(k==='fixed')c.axes=c.axes.filter(a=>!['kx','ky','theta','phi'].includes(a.key))
  if(input.type==='number'||k==='name'||k==='color'){list();change(80);if(k==='count')props()}
  else redraw()
 }
 return {hardware,open(){
   const data=ctx.getSettings()
   if(!c||data.config!==c){
    comparison={}
    studyData=null;c=data.config||example();index=data.index??(c.objects.length>1?1:0);last=data.last||null;past=[];future=[]
    if(!Array.isArray(c.axes)||c.axes.length>2||c.axes.some(a=>!Number.isInteger(a.count)||a.count<1||a.count>10000||!Object.hasOwn(names,a.key))||!Array.isArray(c.objects)||!Array.isArray(c.axes)||c.objects.some(o=>!/^#[0-9a-f]{6}$/i.test(o.color)||!Object.hasOwn(shapes,o.shape)||!Object.hasOwn(ops,o.op)))throw Error('Неверные данные объёмной сцены.')
   }
   list();props();plot();preview(0);persist()
   if(last)status('Сохранено точек · '+last.rows.length)
  },assign(i,m){
   if(!c.objects[i])return
   studyData=null;remember();c.objects[i].mat=m.id;c.axes=c.axes.filter(a=>a.index!==i||!['n','k'].includes(a.key));last=null;persist()
  }}
}
