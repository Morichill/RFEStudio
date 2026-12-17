import {esc,icon,num,csv,table,dialog,chart} from './common.js'

const fmt=v=>!Number.isFinite(v)?'—':Math.abs(v)<.0001&&v!==0?v.toExponential(3).replace('.',','):num(+v.toPrecision(6),7)
const power=v=>fmt(v*100)+' %'
const film=(name,thickness,n,k,color)=>({name,shape:'film',thickness,x:100,y:100,mat:{id:'constant',n,k},color})
const example={name:'Четырёхслойное покрытие',mode:'tmm',lo:600,hi:600,count:1,pol:'Ex',
 dx:5,px:300,py:300,r:200,t:200,pad:250,pml:400,decay:24,layers:[
 film('Диэлектрик',114,1.42,0,'#52b9bc'),
 film('Поглощающая плёнка',78,3.8,.18,'#728ceb'),
 film('Световодный слой',470,1.61,0,'#58abc9'),
 film('Диэлектрик',64,2.4,0,'#b999ec')]}
const compatible=p=>p.layers.every(layer=>layer.shape==='film'&&!layer.incoherent)
const fields={intensity:'|E / E₀|²',re:'Re(E / E₀)',im:'Im(E / E₀)'}
const grid={h:'Шаг h, нм',indicator:'Индикатор η',absorption:'Доля A на элемент'}
const options=obj=>Object.entries(obj).map(([v,n])=>`<option value="${v}">${n}</option>`).join('')
const filled=(v,d)=>Number.isFinite(v)?v:d
const color=l=>/^#[\da-f]{6}$/i.test(l.color)?l.color:'#6396cf'

// One physical depth axis for field and mesh. Field nodes include midpoints.
function profilePlot(root,project,result){
 const canvas=root.querySelector('#af-profile'),view=canvas.parentElement
 const {profile,mesh}=result,depth=mesh.z.at(-1),start=mesh.z[0]
 const pointAt=(z,a)=>{
   let lo=0,hi=a.length-1
   while(lo+1<hi){const j=(lo+hi)>>1;if(a[j]<=z)lo=j;else hi=j}
   return lo
 }
 const mode=root.querySelector('#af-field'),meshMode=root.querySelector('#af-grid')
 let i=profile.intensity.indexOf(Math.max(...profile.intensity)),left=72,width=1
 const paint=()=>{
   const w=view.clientWidth,h=view.clientHeight,d=window.devicePixelRatio||1
   if(!w||!h)return
   canvas.width=Math.round(w*d);canvas.height=Math.round(h*d)
   const c=canvas.getContext('2d')
   c.scale(d,d);c.font='11px Segoe UI, Arial'
   width=w-left-21
   const x=z=>left+width*(z-start)/(depth-start)
   const z=profile.z[i],j=pointAt(z,mesh.z),layer=project.layers[mesh.layer[j]]
   const line=(x,y,u,v,col)=>{c.strokeStyle=col;c.beginPath();c.moveTo(x,y);c.lineTo(u,v);c.stroke()}
   const text=(s,x,y,align='right',max=65)=>{c.fillStyle='#52667c';c.textAlign=align;c.fillText(s,x,y,max)}
   const top=25,mid=h*.59,end=h-28
   const boundaries=mesh.interfaces
   project.layers.forEach((l,k)=>{
     const x0=x(boundaries[k]),x1=x(boundaries[k+1])
     c.fillStyle=color(l)+'17';c.fillRect(x0,top,x1-x0,end-top)
     c.fillStyle=color(l);c.fillRect(x0,top-5,x1-x0,4)
     if(x1-x0>20)text(c.measureText(l.name).width>x1-x0-7?'№ '+(k+1):l.name,(x0+x1)/2,14,'center',x1-x0-7)
     line(x0,top,x0,end,'#d7e3ef')
   })
   const n=Math.max(2,Math.min(9,Math.floor(width/85)))
   for(let a=0;a<=n;a++){
     const v=start+a*(depth-start)/n
     text(fmt(v),x(v),end+18,'center',42)
   }
   text('z, нм',left-8,end+18)
   const plot=(xs,ys,k,a,b,ticks,tone,step)=>{
     const min=Math.min(0,...ys),max=Math.max(0,...ys),range=(max-min)||1
     const y=v=>b-(b-a)*(v-min)/range
     for(let q=0;q<=ticks;q++){
       const v=min+q*range/ticks
       line(left,y(v),left+width,y(v),'#dce4ef')
       text(fmt(v),left-8,y(v)+3)
     }
     c.beginPath()
     for(let t=0;t<ys.length;t++){
       c[t?'lineTo':'moveTo'](x(xs[t]),y(ys[t]))
       if(step)c.lineTo(x(xs[t+1]),y(ys[t]))
     }
     c.strokeStyle=tone;c.lineWidth=1.8;c.stroke();c.lineWidth=1
     c.beginPath();c.fillStyle=tone;c.arc(x(z),y(ys[k]),3.4,0,Math.PI*2);c.fill()
   }
   plot(profile.z,profile[mode.value],i,top,mid,4,'#125bd6',false)
   plot(mesh.z,mesh[meshMode.value],j,mid+23,end,2,'#008779',true)
   c.fillStyle='#00877988'
   for(const edge of mesh.z)c.fillRect(x(edge)-.5,end,1,4)
   c.setLineDash([3,3]);line(x(z),top,x(z),end,'#59718c')
   root.querySelector('#af-cursor').textContent=`z = ${fmt(z)} нм  ·  ${layer?.name||'Слой '+(mesh.layer[j]+1)}  ·  ${fields[mode.value]} = ${fmt(profile[mode.value][i])}  ·  ${grid[meshMode.value]} = ${fmt(mesh[meshMode.value][j])}`
 }
 mode.onchange=meshMode.onchange=paint
 canvas.onpointermove=e=>{
   const z=start+(depth-start)*Math.max(0,Math.min(1,(e.offsetX-left)/width))
   const a=pointAt(z,profile.z),next=z-profile.z[a]>profile.z[a+1]-z?a+1:a
   if(i!==next){i=next;paint()}
 }
 canvas.onkeydown=e=>{
   if(['ArrowRight','ArrowLeft'].includes(e.key)){
     e.preventDefault();i=Math.max(0,Math.min(profile.z.length-1,i+(e.key==='ArrowRight'?1:-1)));paint()
   }
 }
 canvas._observer=new ResizeObserver(paint);canvas._observer.observe(view);paint()
}

export function mount(root,ctx){
 let project,model,demo,busy=false
 const el=k=>root.querySelector('#af-'+k)
 const dispose=()=>{el('profile')?._observer?.disconnect();el('trend')?._observer?.disconnect()}
 function open(){
   if(busy)return
   model=structuredClone(ctx.getProject())
   const saved=ctx.getSettings()
   const automatic=!compatible(model)
   demo=automatic
   project=structuredClone(demo?example:model)
   const lambda=demo?example.lo:saved.key===model.name?filled(saved.lambda,model.lo):model.lo
   const pp=filled(saved.pp,.1),levels=filled(saved.levels,8)
   dispose()
   root.innerHTML=`<div class="row af-top">
     <button id="af-back">${icon('prev')} Сетка Meep</button>
     <h2>Локальное сгущение сетки</h2><span class="af-chip">МКЭ 1D · CPU</span>
     <div class="push"></div><button id="af-help">${icon('info')} Метод</button>
     <button class="primary" id="af-run">${icon('play')} Рассчитать</button>
     <button class="danger" id="af-stop" hidden>${icon('stop')} Остановить</button>
   </div>
   <div class="af-main">
    <div class="af-side">
     <div class="block">
      <h3>Структура</h3><div class="seg"><button id="af-model">Мой проект</button><button id="af-example">Пример</button></div>
      <div id="af-choice"></div><div id="af-layers"></div>
      <button id="af-apply">Открыть пример в модели</button>
     </div>
     <div class="block">
      <h3>Параметры расчёта</h3>
      <label>Длина волны, нм<input id="af-lambda" type="number" step="any" min="0" value="${lambda}"></label>
      <div class="pair">
       <label>Допуск, п. п.<input id="af-pp" type="number" step="any" min="0.000001" max="20" value="${pp}"></label>
       <label>Максимум сеток<input id="af-levels" type="number" min="1" max="12" value="${levels}"></label>
      </div>
      <div class="hint">Для проверки точности берётся наибольшее из расхождений с TMM по R, T и A. Допуск 0,1 п. п. соответствует 0,001 в долях единицы.</div>
     </div>
     <div class="block"><h3>Состояние</h3><div id="af-status" role="status"></div><progress id="af-progress" hidden max="100"></progress></div>
    </div>
    <div id="af-output"></div>
   </div>`
   el('back').onclick=()=>ctx.showPage('refine')
   el('help').onclick=()=>dialog('Локальное сгущение сетки',`<p>Для когерентной стопки плёнок при нормальном падении решается одномерная волновая задача методом конечных элементов (МКЭ). На каждом элементе поле аппроксимируется квадратным полиномом по трём узлам. Интерфейсы слоёв совпадают с границами элементов.</p>
    <p>Локальный индикатор η помогает выбрать элементы для деления. На каждом этапе коэффициенты R, T и A сравниваются с расчётом методом матриц переноса (TMM). Выполнение допуска по коэффициентам не гарантирует такую же точность поля в каждой точке.</p>
    <p>Предельный размер сетки составляет 8192 элемента и 16 385 узлов. Эта сетка используется только в решателе МКЭ. Для периодических структур перейдите в раздел «Сетка Meep».</p>
    <p>В нижней части графика можно выбрать шаг сетки, индикатор η или долю мощности падающей волны, поглощённую в каждом элементе. Сумма этих долей даёт A. Штрихи вдоль оси Z обозначают границы элементов.</p>
    <p>Настройки сохраняются в проекте. Выгрузите значения поля, сетку и ход расчёта отдельными файлами CSV.</p>`,580)
   el('run').onclick=run
   el('stop').onclick=()=>{el('stop').disabled=true;ctx.stopStudy()}
   el('model').onclick=()=>choose(false)
   el('example').onclick=()=>choose(true)
   el('apply').onclick=()=>{
      if(!demo||busy)return
      if(!valid()){status('Проверьте параметры расчёта.',true);return}
      if(ctx.applyProject(task()))ctx.showPage('model')
   }
   for(const k of ['lambda','levels','pp'])el(k).oninput=()=>{preview();if(valid())save()}
   choose(demo,lambda)
 }
 function save(){
   const data={...ctx.getSettings(),pp:+el('pp').value,levels:+el('levels').value}
   if(!demo)Object.assign(data,{key:model.name,lambda:+el('lambda').value})
   ctx.saveSettings(data)
 }
 function valid(){
   const lvl=+el('levels').value,pp=+el('pp').value,w=+el('lambda').value
   return Number.isInteger(lvl)&&lvl>=1&&lvl<=12&&pp>=.000001&&pp<=20&&w>0&&w<=1e10
 }
 function task(){
   const w=+el('lambda').value
   return {...project,mode:'tmm',lo:w,hi:w,count:1}
 }
 function choose(isExample,w){
   demo=isExample
   project=structuredClone(demo?example:model)
   const ready=compatible(project)
   el('model').classList.toggle('active',!demo);el('example').classList.toggle('active',demo)
   el('lambda').value=w??project.lo
   el('apply').hidden=!demo
   const issue=!compatible(model)?'<p class="warning">В текущей модели есть рельеф или усреднение фазы. Для МКЭ подходят только когерентные плёнки.</p>':''
   el('choice').innerHTML=`<strong>${esc(project.name)}</strong>${issue}${demo?'<small>Пример открыт отдельно от проекта.</small>':''}`
   el('layers').innerHTML=project.layers.map(l=>`<div class="row"><i style="background:${color(l)}"></i><span>${esc(l.name)}</span><b>${fmt(l.thickness)} нм</b></div>`).join('')
   el('run').disabled=!ready
   preview()
 }
 function status(msg,bad=false){
   el('status').textContent=msg
   el('status').className=bad?'warning':'hint'
 }
 function preview(){
   dispose()
   status(!compatible(project)?'Выберите пример или измените структуру.':'Готово к расчёту')
   const depth=project.layers.reduce((n,l)=>n+l.thickness,0)
   el('output').innerHTML=`<div class="af-stack">
    <div class="row"><h3>Сечение по Z</h3><span class="push"></span><span>Σ d = ${fmt(depth)} нм</span></div>
    <div class="af-strata">${project.layers.map(l=>`<div title="${esc(l.name)} · ${fmt(l.thickness)} нм" style="flex:${l.thickness/depth};background:${color(l)}"></div>`).join('')}</div>
    <div class="row">0 нм<span class="push"></span>Направление распространения →<span class="push"></span>${fmt(depth)} нм</div>
   </div>
   <div class="af-card"><h3>Слои в порядке прохождения света</h3>${table(['№','Слой','d, нм','Материал'],project.layers.map((l,i)=>[i+1,l.name,fmt(l.thickness),typeof l.mat==='string'?l.mat:'n = '+fmt(l.mat.n)+'   k = '+fmt(l.mat.k)]))}</div>
   <div class="note">Нажмите «Рассчитать», чтобы сравнить МКЭ и TMM, посмотреть профиль поля и расположение узлов. Изменение шага вдоль Z покажет, где потребовалось локальное сгущение.</div>`
 }
 async function run(){
   if(busy||!compatible(project))return
   if(!valid()){status('Проверьте длину волны, допуск от 0,000001 до 20 п. п. и число сеток от 1 до 12.',true);return}
   save();preview();busy=true
   el('run').hidden=true;el('stop').hidden=false;el('stop').disabled=false
   el('progress').hidden=false;el('progress').value=0
   const controls=root.querySelectorAll('.af-side input,.af-side button,#af-example,#af-back')
   controls.forEach(node=>node.disabled=true)
   try{
     const answer=await ctx.study('adaptive',task(),{tol:(+el('pp').value)/100,levels:+el('levels').value},(n,s)=>{
       status(s);el('progress').value=n
     })
     results(answer)
   }catch(e){status(e.message,true)}
   finally{
     busy=false;el('progress').hidden=true
     el('run').hidden=false;el('stop').hidden=true
     controls.forEach(node=>node.disabled=false)
   }
 }
 function results(r){
   const h=r.history,mesh=r.mesh,p=r.profile,last=h.at(-1)
   const text=r.converged?'Допуск выполнен':'Допуск не достигнут'
   status(text+' · '+last.cells+' эл. · '+last.nodes+' узл.',!r.converged)
   const cols=['level','cells','nodes','hmin','hmax','R','T','A','errorMax','marked','balance']
   const exports={
     field:[['lambda_nm','z_nm','abs_E_E0_squared','Re_E_E0','Im_E_E0'],p.z.map((z,i)=>[r.wavelength,z,p.intensity[i],p.re[i],p.im[i]])],
     mesh:[['lambda_nm','element','layer','z_start_nm','z_end_nm','h_nm','indicator','A_element'],mesh.h.map((d,i)=>[r.wavelength,i+1,mesh.layer[i]+1,mesh.z[i],mesh.z[i+1],d,mesh.indicator[i],mesh.absorption[i]])],
     history:[['lambda_nm','tolerance',...cols,'R_tmm','T_tmm','A_tmm'],h.map(a=>[r.wavelength,r.tol,...cols.map(k=>a[k]),r.reference.R,r.reference.T,r.reference.A])]
   }
   el('output').innerHTML=`<div class="row af-summary">
     <strong class="${r.converged?'af-ok':'af-no'}">${text}</strong><b>λ = ${fmt(r.wavelength)} нм</b><div class="push"></div>
     ${['Поле','Сетка','Ход расчёта'].map((s,i)=>`<button data-af-csv="${Object.keys(exports)[i]}">${icon('export',15)} ${s} CSV</button>`).join('')}
    </div>
    ${(r.warnings||[]).map(t=>`<p class="warning">${esc(t)}</p>`).join('')}
    <div class="af-metrics">
     ${['R','T','A'].map(k=>`<div class="af-card"><small>МКЭ · ${k}</small><b>${power(r[k])}</b><small>TMM · ${power(r.reference[k])}</small></div>`).join('')}
     <div class="af-card"><small>Макс. ошибка, п. п.</small><b>${fmt(r.errorMax*100)}</b><small>Допуск · ${fmt(r.tol*100)}</small></div>
    </div>
    <div class="af-card">
      <div class="row af-pick"><h3>Поле и сетка</h3><div class="push"></div>
      <span></span><select id="af-field" aria-label="Компонента поля">${options(fields)}</select>
      <span></span><select id="af-grid" aria-label="Характеристика сетки">${options(grid)}</select></div>
      <div class="af-canvas"><canvas id="af-profile" tabindex="0" aria-label="Профиль поля и размер элементов. Стрелки вправо и влево перемещают курсор."></canvas></div>
      <div id="af-cursor"></div>
    </div>
    <div class="af-card">
     <div class="row"><h3>Сходимость · п. п.</h3><div class="push"></div><small id="af-err"></small></div>
     <div class="row af-lines"><span>Ошибка</span><span>Допуск</span></div>
     <div id="af-trend" class="plot"></div>
     ${table(['Сетка','Элементы','Узлы','Мин. h, нм','Макс. h, нм','Δ макс., п. п.','К делению'],h.map(a=>[a.level,a.cells,a.nodes,fmt(a.hmin),fmt(a.hmax),fmt(a.errorMax*100),a.marked]))}
    </div>`
   for(const b of root.querySelectorAll('[data-af-csv]')){
     const key=b.dataset.afCsv
     b.onclick=()=>csv('FEM_'+r.wavelength+'nm_'+key,...exports[key])
   }
   profilePlot(root,project,r)
   chart(el('trend'),h.map(a=>[a.level,a.errorMax*100,r.tol*100]),['Ошибка','Допуск'],false,
     a=>el('err').textContent='Сетка '+a[0]+' · ошибка '+fmt(a[1])+' · допуск '+fmt(a[2]),'сетка')
 }
 return {open}
}
