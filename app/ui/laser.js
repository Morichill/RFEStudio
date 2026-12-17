// Laser heating. Beam and thermal sampling are delegated to laser.py.
import {experiment} from './laserStudies.js'
import {$,esc,num,pct as percent,icon,api,dialog,csv,download,legend,colors} from './common.js'

const base={wavelength:532,mode:'energy',power:0.1,duration:10,rate:1000,temporal:'gaussian',profile:'gaussian',radius:1000,f:100,m2:1,defocus:0,ambient:300,rear:'fixed',cool:100,mesh:1}
const profiles={gaussian:'Гауссов',flat:'Равномерный',anti:'Антигауссов',ring:'Кольцевой',super:'Супергауссов'}
const modes={energy:'Энергия импульса',average:'Средняя мощность',peak:'Пиковая мощность',cw:'Непрерывное излучение'}
const sourceLabels={energy:'Энергия',average:'Мощность',peak:'Мощность',cw:'Мощность'}
const units={
 time:{'фс':1e-6,'пс':1e-3,'нс':1,'мкс':1e3,'мс':1e6,'с':1e9},
 energy:{'нДж':1e-3,'мкДж':1,'мДж':1e3,'Дж':1e6},
 power:{'мВт':1e-3,'Вт':1,'кВт':1e3,'МВт':1e6,'ГВт':1e9},
 rate:{'Гц':1,'кГц':1e3,'МГц':1e6},
 radius:{'мкм':1,'мм':1e3}
}
const si=(x,d=4)=>{
 if(!Number.isFinite(x))return '—'
 if(!x)return '0'
 let a=Math.abs(x)
 if(a>=1e5||a<1e-3){
  const [m,e]=x.toExponential(d-1).split('e')
  return num(+m,d-1)+'·10'+String(+e).split('').map(v=>'⁻⁰¹²³⁴⁵⁶⁷⁸⁹'['-0123456789'.indexOf(v)]).join('')
 }
 return num(+x.toPrecision(d),8)
}
const pct=x=>x>0&&x<.001?si(x*100,3)+' %':percent(x)
const selectUnit=(map,v)=>Object.keys(map).filter(a=>Math.abs(v)>=map[a]).at(-1)||Object.keys(map)[0]
const dim=(x,set)=>{let u=selectUnit(units[set],x);return si(x/units[set][u])+' '+u}
const pair=(a,b)=>'<div class="pair">'+a+b+'</div>'
const opts=(map,val)=>Object.entries(map).map(([v,n])=>`<option value="${esc(v)}" ${v===String(val)?'selected':''}>${esc(n)}</option>`).join('')
const selector=(k,label,map,value)=>`<label>${label}<select id="lz-${k}" data-lz="${k}">${opts(map,value)}</select></label>`
const control=(k,label,value,min=0,max=null)=>`<label>${label}<input type="number" step="any" id="lz-${k}" data-lz="${k}" value="${esc(value)}" ${min==null?'':'min="'+min+'"'} ${max==null?'':'max="'+max+'"'} required></label>`
const measurement=(k,label,value,set,unit)=>{
 const map=units[set],u=unit&&Object.hasOwn(map,unit)?unit:selectUnit(map,value)
 return `<label>${label}<div class="lz-unit"><input id="lz-${k}" data-lz="${k}" type="number" min="${k==='cool'?0:'1e-30'}" step="any" value="${esc(+(value/map[u]).toPrecision(12))}" required><select id="lz-${k}-unit" aria-label="Единицы · ${label}" data-lz-unit="${k}" data-set="${set}">${opts(Object.fromEntries(Object.keys(map).map(a=>[a,a])),u)}</select></div></label>`
}
const round=(v,n)=>Number(v.toPrecision(n))
const setText=(id,text)=>{$('lz-'+id).textContent=text}
function canvasSize(canvas){
 const {clientWidth:w,clientHeight:h}=canvas.parentElement,dpr=Math.min(window.devicePixelRatio||1,2.5)
 if(w<40||h<30)return null
 let ctx=canvas.getContext('2d')
 canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr)
 canvas.style.width=w+'px';canvas.style.height=h+'px'
 ctx.scale(dpr,dpr);ctx.font='11px Segoe UI, Arial';ctx.lineWidth=1;ctx.textBaseline='middle'
 return {ctx,w,h}
}
function line(ctx,x1,y1,x2,y2,stroke){
 ctx.strokeStyle=stroke;ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke()
}
function paths(ctx,arr,x,y,stroke,fill=null){
 if(!arr.length)return
 ctx.beginPath();ctx.moveTo(x(arr[0][0]),y(arr[0][1]))
 for(let j=1;j<arr.length;j++)ctx.lineTo(x(arr[j][0]),y(arr[j][1]))
 ctx.strokeStyle=stroke;ctx.lineWidth=2;ctx.stroke();ctx.lineWidth=1
 if(fill){ctx.lineTo(x(arr.at(-1)[0]),y(0));ctx.lineTo(x(arr[0][0]),y(0));ctx.closePath();ctx.fillStyle=fill;ctx.fill()}
}
function point(ctx,x,y,color,size=4){
 ctx.beginPath();ctx.arc(x,y,size,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();ctx.strokeStyle='#fff';ctx.stroke()
}
function profileAt(rows,r){
 if(!rows.length||r>rows.at(-1)[0])return 0
 let a=0,b=rows.length-1
 while(b-a>1){let i=(a+b)>>1;if(rows[i][0]>r)b=i;else a=i}
 let d=rows[b][0]-rows[a][0]
 return d>0?rows[a][1]+(r-rows[a][0])/d*(rows[b][1]-rows[a][1]):rows[a][1]
}
function spot(canvas,res,settings){
 const size=canvasSize(canvas)
 if(!size||!res)return
 let {ctx,w,h}=size
 const b=res.beam,rows=res.profile,top=22,bot=h-29
 const maxR=b.radius_um*(['flat','anti'].includes(settings.profile)?1.24:2.05)
 const area=Math.min(h*.98,w*.35),l=area+59,right=w-24
 const cy=(top+bot)/2,cx=area/2+6,rad=Math.min(area*.43,(bot-top)*.57)
 const maxF=b.fluence_J_cm2
 if(!Number.isFinite(maxF)||maxF<=0)return
 let gradient=ctx.createRadialGradient(cx,cy,0,cx,cy,rad)
 // The same normalization applies to the map and the radial section.
 const stops=[[17,31,53],[27,51,112],[18,116,169],[25,195,205],[191,231,173],[253,213,94],[255,242,219]]
 function tint(v){
  let j=Math.max(0,Math.min(1,v))*(stops.length-1),k=Math.min(stops.length-2,Math.floor(j)),t=j-k
  return 'rgb('+stops[k].map((c,i)=>Math.round(c+(stops[k+1][i]-c)*t)).join(',')+')'
 }
 for(let i=0;i<=200;i++)gradient.addColorStop(i/200,tint(profileAt(rows,i*maxR/200)/maxF))
 ctx.save();ctx.fillStyle=gradient;ctx.fillRect(0,0,area+10,h)
 ctx.beginPath();ctx.arc(cx,cy,rad*b.radius_um/maxR,0,2*Math.PI);ctx.setLineDash([3,3]);ctx.strokeStyle='#d5efff88';ctx.stroke();ctx.setLineDash([])
 line(ctx,cx-rad,cy,cx+rad,cy,'#e1f4ff4d');line(ctx,cx,cy-rad,cx,cy+rad,'#e1f4ff4d')
 ctx.textAlign='center';ctx.fillStyle='#b8cce4'
 let a=rad*b.radius_um/maxR
 line(ctx,cx-a,h-20,cx+a,h-20,'#b8cce4');line(ctx,cx-a,h-23,cx-a,h-17,'#b8cce4');line(ctx,cx+a,h-23,cx+a,h-17,'#b8cce4')
 ctx.fillText('2w = '+dim(2*b.radius_um,'radius'),cx,h-8)
 ctx.restore()
 let X=r=>l+r/maxR*(right-l),Y=f=>bot-f/maxF*(bot-top)
 let count=right-l>360?4:2
 ctx.fillStyle='#aac3df';ctx.textAlign='right'
 for(let i=0;i<=2;i++){let f=maxF*i/2,y=Y(f);line(ctx,l,y,right,y,'#2a3c55');ctx.fillText(si(f,3),l-6,y)}
 ctx.textAlign='center'
 let ur=selectUnit(units.radius,b.radius_um)
 for(let i=0;i<=count;i++){let val=maxR*i/count,x=X(val);line(ctx,x,top,x,bot,'#293c56');ctx.fillText(si(val/units.radius[ur],3),x,bot+12)}
 ctx.textAlign='left';ctx.fillText('F, Дж/см²',l,9);ctx.textAlign='right';ctx.fillText('r, '+ur,right,9)
 let bg=ctx.createLinearGradient(0,top,0,bot);bg.addColorStop(0,'#1cc2ce44');bg.addColorStop(1,'#1cc2ce03')
 let path=rows.filter(v=>v[0]<maxR)
 path.push([maxR,profileAt(rows,maxR)])
 paths(ctx,path,X,Y,'#5de3e1',bg)
 // Place the cursor at the peak and use linked cursor positions for profile and spot.
 let pixels=ctx.getImageData(0,0,canvas.width,canvas.height)
 function hover(r){
  ctx.putImageData(pixels,0,0)
  r=Math.max(0,Math.min(maxR,r));let f=profileAt(rows,r)
  let x=X(r),y=Y(f);ctx.setLineDash([3,3]);line(ctx,x,top,x,bot,'#7798be');ctx.setLineDash([])
  ctx.beginPath();ctx.arc(cx,cy,rad*r/maxR,0,Math.PI*2);ctx.strokeStyle='#e3f5ff99';ctx.stroke()
  point(ctx,x,y,'#1cbcb7',3.5);point(ctx,cx+rad*r/maxR,cy,'#177b99',3)
  setText('hint','r = '+si(r)+' мкм  ·  F = '+si(f)+' Дж/см²')
 }
 canvas.onpointermove=e=>hover(e.offsetX<=area+12?Math.hypot(e.offsetX-cx,e.offsetY-cy)/rad*maxR:(e.offsetX-l)/(right-l)*maxR)
 canvas.onpointerleave=()=>hover(b.peak_r_um)
 hover(b.peak_r_um)
}
function heatChart(canvas,data,kind){
 const size=canvasSize(canvas)
 if(!size||!data?.history?.length)return
 let {ctx,w,h}=size
 let depth=kind==='depth',rows=depth?data.depth:data.history
 if(!rows.length)return
 const labels=depth?['При пике']:['Поверхность','Максимум']
 const left=64,right=w-27,top=14,bot=h-33
 let lo=Infinity,hi=-Infinity
 for(let r of rows)for(let k=1;k<=labels.length;k++){if(Number.isFinite(r[k])){lo=Math.min(lo,r[k]);hi=Math.max(hi,r[k])}}
 if(!Number.isFinite(hi))return
 const pad=Math.max((hi-lo)*.085,0.00001)
 lo-=pad;hi+=pad
 const x0=depth?0:rows[0][0],x1=rows.at(-1)[0]
 const xu=depth?(x1>=1e3?'мкм':'нм'):selectUnit(units.time,x1)
 const scale=depth?(x1>=1e3?1e3:1):units.time[xu]
 const X=x=>left+(x-x0)/Math.max(x1-x0,1e-18)*(right-left),Y=y=>bot-(y-lo)/(hi-lo)*(bot-top)
 let nn=Math.max(3,Math.min(8,Math.floor((right-left)/86)))
 ctx.fillStyle='#657792';ctx.textAlign='right'
 for(let i=0;i<=4;i++){let y=lo+i*(hi-lo)/4;line(ctx,left,Y(y),right,Y(y),'#e2e8ef');ctx.fillText(si(y,hi-lo<.1?7:5),left-7,Y(y))}
 ctx.textAlign='center'
 for(let i=0;i<=nn;i++){let x=x0+(x1-x0)*i/nn;line(ctx,X(x),top,X(x),bot,'#edf1f8');ctx.fillText(si(x/scale,4),X(x),bot+11)}
 ctx.fillText(depth?'Глубина, '+xu:'Время, '+xu,(left+right)/2,h-5)
 labels.forEach((v,j)=>paths(ctx,rows.map(r=>[r[0],r[j+1]]),X,Y,colors[j]))
 let snap=ctx.getImageData(0,0,canvas.width,canvas.height)
 function hover(x){
  let j=0;for(let i=1;i<rows.length;i++)if(Math.abs(rows[i][0]-x)<Math.abs(rows[j][0]-x))j=i
  let row=rows[j]
  ctx.putImageData(snap,0,0);ctx.setLineDash([3,3]);line(ctx,X(row[0]),top,X(row[0]),bot,'#7392b3');ctx.setLineDash([])
  labels.forEach((_,i)=>point(ctx,X(row[0]),Y(row[i+1]),colors[i],3.5))
  $('lz-leg').innerHTML=`<b>${si(row[0]/scale)} ${xu}</b>`+legend(labels,row.slice(1).map(t=>si(t,7)+' К'))
 }
 canvas.onpointermove=e=>hover(x0+(e.offsetX-left)/(right-left)*(x1-x0))
 canvas.onpointerleave=()=>hover(depth?0:data.time_ns)
 hover(depth?0:data.time_ns)
}


function settingsHTML(l){
 const lens=l.f>0, cw=l.mode==='cw',avg=l.mode==='average'
 return `<div class="block">
   <h3>Излучение<span class="push"></span><button type="button" class="icon" id="lz-reset" title="Исходные параметры лазера">${icon('undo',15)}</button></h3>
   ${selector('mode','Способ задания',modes,l.mode)}
   ${pair(control('wavelength','Длина волны, нм',l.wavelength,1,1e7),measurement('power',sourceLabels[l.mode],l.power,l.mode==='energy'?'energy':'power'))}
   ${pair(measurement('duration',cw?'Экспозиция':'Длительность',l.duration,'time'),cw?'':selector('temporal','Форма импульса',{gaussian:'Гауссова',flat:'Прямоугольная'},l.temporal))}
   ${avg?measurement('rate','Частота повторения',l.rate,'rate'):''}
   <div class="hint">${cw?'Непрерывная подача мощности за выбранное время.':(avg?'Рассчитывается один импульс с энергией P / ν. ':'')+(l.temporal==='gaussian'?'Длительность указана на полувысоте. Пик приходится на 3τ.':'Длительность равна ширине прямоугольного импульса.')}</div>
  </div>
  <div class="block">
   <h3>Пучок и фокусировка</h3>
   ${selector('profile','Радиальный профиль на образце',profiles,l.profile)}
   ${pair(measurement('radius',lens?'Радиус на линзе':'Радиус на образце',l.radius,'radius'),lens?control('m2','Качество M²',l.m2,1,1e4):'')}
   <label class="check"><input type="checkbox" id="lz-lens" ${lens?'checked':''}> Фокусирующая линза</label>
   ${lens?`<label class="lz-fvalue">Фокусное расстояние, мм<span class="push"></span><input id="lz-f" data-lz="f" type="number" step="any" min="10" max="300" value="${esc(l.f)}" required></label>
    <input id="lz-slider" aria-label="Фокусное расстояние от 10 до 300 мм" type="range" min="10" max="300" value="${esc(l.f)}"><div class="lz-limit"><span>10 мм</span><span>300 мм</span></div>
    ${control('defocus','Смещение от перетяжки, мм',l.defocus,null)}`:''}
   <div class="hint" id="lz-focus">${lens?'Положительное смещение направлено вдоль пучка.':'Радиус задаётся в плоскости образца.'}</div>
  </div>
  <div class="block">
   <h3>Теплоперенос</h3>
   ${pair(control('ambient','Начальная T, К',l.ambient,.01,1e5),measurement('cool','Остывание',l.cool,'time',l.cool===0?'нс':null))}
   ${selector('rear','Тыльная поверхность',{fixed:'Термостат при начальной T',insulated:'Теплоизоляция'},l.rear)}
   ${selector('mesh','Сетка по радиусу и глубине',{1:'Базовая',2:'Сгущённая'},l.mesh)}
   <div class="hint">Для проверки сходимости повторите расчёт на сгущённой сетке и сравните максимальные температуры.</div>
  </div>`
}
function frameHTML(project,l){
 return `<div class="lz-bar">
   <h2>Лазерный нагрев</h2><span class="lz-title" title="${esc(project.name)}">${esc(project.name)}</span><div class="push"></div>
   <button id="lz-demo">${icon('layers')} Пример Si</button>
   <button class="icon" id="lz-help" title="О расчёте">${icon('info')}</button>
   <button id="lz-export" disabled>${icon('export')} Данные</button>
   <button id="lz-sweep" title="Зависимость от одного параметра">${icon("source",16)} Серия</button><button id="lz-run" class="primary">${icon('play')} Рассчитать нагрев</button>
  </div>
  <div class="lz-main">
   <form id="lz-source" class="lz-controls">${settingsHTML(l)}</form>
   <div id="lz-work" class="lz-work">
    <div id="lz-err" class="lz-errors" role="status"></div>
    <div class="lz-beam">
     <div class="lz-surface">
      <div class="row"><h3>Пятно на образце</h3><span class="push"></span><span id="lz-hint"></span><button id="lz-profile-csv" class="lz-dark" disabled title="Радиальный профиль в CSV">CSV</button></div>
      <div class="lz-cwrap"><canvas id="lz-spot" role="img" aria-label="Распределение плотности энергии и радиальное сечение"></canvas></div>
     </div>
     <div class="lz-beamdata" id="lz-beamdata">Расчёт профиля…</div>
    </div>
    <div id="lz-pwarn" class="lz-errors"></div>
    <div class="lz-card row"><b>Расчёты на CPU</b><span class="push"></span><button id="lz-studies">Карта, две температуры и серия</button></div>
    <div id="lz-stackcard" class="lz-card"></div>
    <div id="lz-out" class="lz-out"></div>
    <div class="lz-tail">Расчёт плоской структуры по оптическим константам при начальной температуре. Теплопроводность рассчитывается по радиусу и глубине. Изменения свойств зависят от применимости данных слоёв.</div>
   </div>
  </div>`
}
function sampleHTML(project,pdata,issue){
 const stack=project.layers.map((l,i)=>{
  const d=pdata.find(m=>m.id===l.physics)
  const opt=pdata.map(item=>`<option value="${esc(item.id)}" ${item.id===l.physics?'selected':''}>${esc(item.name)}${item.rho>0&&item.cp>0&&item.kappa>0?'':' · неполные данные'}</option>`).join('')
  let label=l.thickness>=1e6?si(l.thickness/1e6)+' мм':l.thickness>=1e3?si(l.thickness/1e3)+' мкм':si(l.thickness)+' нм'
  return `<div class="lz-sample">
   <span class="row"><i class="lz-swatch" style="background:${esc(/^#[a-fA-F0-9]{6}$/.test(l.color)?l.color:'#abc')}"></i><b title="${esc(l.name)}">${esc(l.name)}</b><small>${label}</small></span>
   <select data-phys="${i}" aria-label="Физические свойства слоя ${i+1}" class="${d?.rho>0&&d.cp>0&&d.kappa>0?'':'lz-problem'}"><option value="">Выбрать материал</option>${opt}</select>
   <div class="lz-params">${['rho','cp','kappa'].map(k=>`<small class="${d?.[k]>0?'':'lz-problem'}">${si(d?.[k],5)}</small>`).join('')}</div>
   <button data-phys-info="${i}" title="Свойства и источники для слоя ${i+1}" class="icon">${icon('info',16)}</button>
   </div>`
 }).join('')
 return `<div class="row"><h3>Слои образца</h3><small>От источника к подложке</small><span class="push"></span><button id="lz-to-model">${icon('layers',15)} Изменить модель</button></div>
 <div class="lz-stack">
  <div class="lz-sample lz-layer-head"><span class="kicker">Слой</span><span class="kicker">Свойства</span>
   <div class="lz-params"><small title="Плотность">ρ, кг/м³</small><small title="Удельная теплоёмкость">c, Дж/(кг·К)</small><small title="Теплопроводность">κ, Вт/(м·К)</small></div>
  </div>
  ${stack}
 </div>
 ${issue?'<div class="warning lz-note">'+esc(issue)+'</div>':''}`
}
function problems(p,physics){
 if(p.layers.some(a=>a.shape!=='film'))return 'Для расчёта нагрева нужны сплошные плёнки. Откройте «Пример Si» или замените островки в модели.'
 if(p.layers.some(a=>a.incoherent))return 'В этом расчёте используются когерентные слои. Отключите усреднение фазы в редакторе для подходящего тонкоплёночного образца или откройте «Пример Si».'
 let missing=physics.flatMap((m,i)=>m?.rho>0&&m?.cp>0&&m?.kappa>0?[]:[i+1])
 if(missing.length)return 'Выберите материал с известными ρ, c и κ для слоёв '+missing.join(', ')+'. Свои значения можно задать в библиотеках.'
 return ''
}
function warnings(items){return [...new Set(items||[])].map(w=>'<div class="warning">'+esc(w)+'</div>').join('')}
function beamInfo(beam,settings){
 let data=[
  ['Макс. плотность энергии',si(beam.fluence_J_cm2)+' Дж/см²'],
  ['Макс. интенсивность',si(beam.intensity_W_cm2)+' Вт/см²'],
  [settings.mode==='cw'?'Энергия за экспозицию':'Энергия импульса',dim(beam.energy_uJ,'energy')],
  [settings.mode==='cw'?'Мощность':'Мощность в пике',dim(beam.peak_W,'power')]
 ]
 return data.map(([label,val])=>`<section><small>${label}</small><b>${val}</b></section>`).join('')
}
function layerTable(data){
 const headers=['Слой','A','T<sub>слоя, макс</sub><br>К','⟨T⟩<br>К','n₀ → n(T)','k₀ → k(T)','σ₀ → σ(T)<br>См/м','G<br>м⁻³·с⁻¹','Δσ<sub>фото, предел</sub><br>См/м']
 const transition=(a,b)=>si(a,6)+' → <span class="lz-delta">'+si(b,6)+'</span>'
 let rows=data.layers.map(l=>[
  esc(l.name),pct(l.A),si(l.peak_K,6),si(l.mean_K,6),transition(l.n,l.n_hot),transition(l.k,l.k_hot),
  transition(l.sigma,l.sigma_hot)+(l.sigma_basis==='intrinsic'?' *':''),si(l.G),si(l.d_sigma_photo_max)
 ])
 return `<div class="lz-table"><table><thead><tr>${headers.map(x=>'<th>'+x+'</th>').join('')}</tr></thead><tbody>${rows.map(r=>'<tr>'+r.map(s=>'<td>'+s+'</td>').join('')+'</tr>').join('')}</tbody></table></div>`
}
function resultsHTML(data){
 const summary=[
  ['Максимальная T',si(data.peak_K,6)+' К','ΔT = '+si(data.peak_K-data.laser.ambient)+' К'],
  ['Время пика',dim(data.time_ns,'time'),'От начала расчёта'],
  ['Поглощение A',pct(data.A),'R '+pct(data.R)+' · T '+pct(data.T)],
  ['A при нагреве',pct(data.Ahot),data.Ahot==null?'Нет данных':'R '+pct(data.Rhot)+' · T '+pct(data.Thot)]
 ]
 const intrinsic=data.layers.some(l=>l.sigma_basis==='intrinsic'),generation=data.layers.some(l=>l.G!=null)
 return `<div class="lz-card">
   <div class="lz-summary">${summary.map(([tag,v,h])=>`<div><small>${tag}</small><b>${v}</b><small>${h}</small></div>`).join('')}</div>
   <div class="row"><h3>Температура, К</h3>
   <div class="seg"><button data-lz-curve="time" class="active">Во времени</button><button data-lz-curve="depth">По глубине</button></div>
   <span class="push"></span><button id="lz-curve-csv">${icon('export',15)} CSV</button></div>
   <div id="lz-leg" class="lz-leg"></div>
   <div class="lz-history"><canvas id="lz-plot" role="img" aria-label="Температура слоёв"></canvas></div>
   <div class="row"><small id="lz-cut"></small><span class="push"></span><small>Сетка r × z · ${num(data.cells_r)} × ${num(data.cells_z)}</small></div>
   <details class="lz-balance"><summary>Баланс тепла к концу расчёта · невязка ${si(Math.abs(data.energy_error)*100,3)} %</summary>
   <div>Поглощено ${dim(data.absorbed_uJ,'energy')} · В образце ${dim(data.retained_uJ,'energy')} · Передано термостату ${dim(data.removed_uJ,'energy')}</div></details>
  </div>
  <div class="lz-card">
   <div class="row"><h3>Свойства слоёв</h3><small>При пиковом нагреве</small><span class="push"></span><button id="lz-layers-csv">${icon('export',15)} CSV</button></div>
   ${layerTable(data)}
   <div class="hint lz-note">⟨T⟩ — средняя температура по толщине. Прочерк означает, что для оценки не хватает данных или превышены границы их применимости. ${intrinsic?'* Оценка для собственного полупроводника. ':''}σ(T) описывает тепловое изменение проводимости.${generation?' Оценка Δσ<sub>фото</sub> предполагает единичный выход без рекомбинации и насыщения. Скорость генерации G можно перенести во вкладку «p–n».':''}</div>
  </div>
  ${data.warnings?.length?'<div class="lz-warnings">'+warnings(data.warnings)+'</div>':''}`
}
function about(){
 dialog('Лазерный нагрев',`<h3>Параметры пучка</h3>
 <p>Укажите энергию импульса, пиковую или среднюю мощность либо непрерывную экспозицию. Для средней мощности энергия одного импульса равна P / ν. В расчёте одного импульса тепло от предыдущих импульсов не учитывается.</p>
 <p>Для идеальной тонкой линзы принят плоский волновой фронт во входной плоскости. Смещение измеряется от расчётной перетяжки. Для пучка без линзы укажите радиус на поверхности образца.</p>
 <p>В формулах u = r / w. При гауссовом профиле w соответствует уровню 1/e². У остальных профилей это масштаб радиальной координаты. Профиль задан на образце, фокусировка для негауссовых пучков приближённая.</p>
 <ul><li>Гауссов — exp(−2u²).</li><li>Супергауссов — exp(−2u⁸).</li><li>Равномерный — диск до u = 1.</li><li>Антигауссов — 1 − exp(−2u²) до u = 1.</li><li>Кольцевой — u² exp(−2u²).</li></ul>
 <h3>Применимость расчёта</h3><p>Для плоских слоёв при нормальном падении используются оптические константы при исходной температуре. Тепловой расчёт оценивает нагрев и обратимые изменения свойств. По одному нагреву нельзя установить остаточные изменения после остывания. Для них используйте измеренные данные в библиотеках.</p>
 <p>При отсутствии температурных коэффициентов часть параметров останется неизменной в оптической модели. Единичный выход фотогенерации и отсутствие рекомбинации дают предельную оценку. Подробности и допущения приведены в документации к модулю.</p>`,650)
}


export function createLaser(container,env){
 let cfg,preview,res,curve='time',epoch=0,waiting=false,delay,lastF=100,problem='',heatObs,spotObs
 const button=k=>$('lz-'+k)
 const fields=()=>env.getPhysics()
 const assigned=()=>env.getProject().layers.map(l=>fields().find(m=>m.id===l.physics))
 const trigger=(k,cb)=>button(k).onclick=cb
 const stateKey=()=>JSON.stringify([env.getProject(),assigned()])
 const setError=s=>{
  const box=button('err')
  box.innerHTML=s?'<div class="lz-error">'+esc(s)+'</div>':''
  if(s)button('work').scrollTop=0
 }
 const enable=()=>{
  const b=button('run')
  b.disabled=waiting||!!problem||!button('source').checkValidity()
  b.title=problem||''
  button('sweep').disabled=b.disabled;button('sweep').title=problem||'Зависимость от одного параметра'
  b.innerHTML=waiting?'Расчёт…':icon('play')+' Рассчитать нагрев'
  button('export').disabled=!res
 }
 const redraw=()=>spot(button('spot'),preview,cfg)
 function previewHTML(data){
  preview=data
  if(!data){
   button('profile-csv').disabled=true
   const c=button('spot');c.onpointermove=c.onpointerleave=null;c.getContext('2d').clearRect(0,0,c.width,c.height)
   setText('hint','');setText('beamdata','Проверьте параметры пучка')
   button('pwarn').innerHTML='';setText('focus','');return
  }
  const b=data.beam
  button('profile-csv').disabled=false
  button('beamdata').innerHTML=beamInfo(b,cfg)
  setText('focus',cfg.f?`Перетяжка на расстоянии ${si(b.focus_mm,5)} мм от линзы. Радиус ${dim(b.waist_um,'radius')}. Длина Рэлея ${dim(b.rayleigh_um,'radius')}.`:'Пучок без линзы. Радиус задан на образце.')
  button('pwarn').innerHTML=res?'':warnings(data.warnings)
  redraw()
 }
 function stackHTML(){
  const p=env.getProject()
  problem=problems(p,assigned())
  button('stackcard').innerHTML=sampleHTML(p,fields(),problem)
  trigger('to-model',()=>env.showPage('model'))
  container.querySelectorAll('[data-phys]').forEach(s=>s.onchange=()=>{
   env.setLayerPhysics(+s.dataset.phys,s.value)
   stackHTML();invalidate()
  })
  container.querySelectorAll('[data-phys-info]').forEach(s=>s.onclick=()=>env.openPhysics(+s.dataset.physInfo))
 }
 function plot(){
  if(!res||!button('plot'))return
  heatChart(button('plot'),res,curve)
  const r=res.peak_radius_um??res.beam.peak_r_um
  setText('cut',curve==='time'?'Поверхность при r = '+si(r)+' мкм':'Срез при r = '+si(r)+' мкм, t = '+dim(res.time_ns,'time'))
 }
 function output(){
  heatObs?.disconnect()
  button('out').innerHTML=res?resultsHTML(res):''
  if(!res)return
  curve='time'
  heatObs=new ResizeObserver(plot);heatObs.observe(button('plot').parentElement)
  container.querySelectorAll('[data-lz-curve]').forEach(b=>b.onclick=()=>{
   curve=b.dataset.lzCurve
   container.querySelectorAll('[data-lz-curve]').forEach(q=>q.classList.toggle('active',q===b))
   plot()
  })
  trigger('curve-csv',()=>curve==='depth'?
   csv('laser_depth',['z_nm','temperature_K'],res.depth):
   csv('laser_history',['time_ns','T_surface_K','T_max_K'],res.history))
  trigger('layers-csv',()=>{
   let names=['name','A','n','k','n_hot','k_hot','peak_K','mean_K','sigma','sigma_hot','G','d_sigma_photo_max','integrated_J_cm2','absorbed_W_m2','photon_dose']
   let header=['name','A','n','k','n_hot','k_hot','T_max_K','T_avg_K','sigma_S_m','sigma_hot_S_m','G_m-3_s-1','delta_sigma_photo_limit_S_m','F_abs_J_cm2','P_abs_W_m2','photon_dose_m-3']
   csv('laser_layers',header,res.layers.map(l=>names.map(k=>k==='name'?'"'+String(l[k]).replace(/^[=+@-]/,"'$&").replaceAll('"','""')+'"':l[k]??'')))
  })
  plot()
 }
 async function refresh(seq){
  try{
   const data=await api('laser',{preview:true,laser:cfg})
   if(seq!==epoch)return
   previewHTML(data);enable()
  }catch(e){if(seq===epoch){previewHTML(null);setError(e.message);enable()}}
 }
 function invalidate(){
  const seq=++epoch
  clearTimeout(delay)
  waiting=false;setError('')
  if(res){res=null;env.onResult(null);output()}
  enable()
  let ok=button('source').checkValidity()
  if(!ok){
   const bad=button('source').querySelector(':invalid')
   previewHTML(null)
   setError(bad?.id==='lz-f'?'Допустимое фокусное расстояние от 10 до 300 мм.':'Проверьте поле «'+(bad?.closest('label')?.firstChild?.textContent?.trim()||'параметр')+'».')
   return
  }
  env.saveSettings({...cfg,experiment:env.getSettings().experiment})
  button('profile-csv').disabled=true
  delay=setTimeout(()=>refresh(seq),85)
 }
 function modePower(next){
  const b=preview?.beam
  if(!b)return
  let v=next==='energy'?b.energy_uJ:next==='average'?b.energy_uJ*1e-6*cfg.rate:next==='peak'?b.peak_W:b.energy_uJ*1e3/cfg.duration
  if(Number.isFinite(v)&&v>0)cfg.power=round(v,10)
 }
 function controls(){
  const form=button('source')
  const sy=form.scrollTop
  form.innerHTML=settingsHTML(cfg);form.scrollTop=sy
  form.onsubmit=e=>{e.preventDefault();if(!button('run').disabled)run()}
  form.querySelectorAll('[data-lz]').forEach(el=>{
   const k=el.dataset.lz
   let update=()=>{
    if(el.tagName==='SELECT'){
     if(k==='mode')modePower(el.value)
     cfg[k]=k==='mesh'?+el.value:el.value
     if(['mode','temporal'].includes(k))controls()
    }else{
     let unit=button(k+'-unit')
     if(el.value.trim()&&Number.isFinite(+el.value)){
      if(el.validity.valid)cfg[k]=round(+el.value*(unit?units[unit.dataset.set][unit.value]:1),13)
      if(k==='f'&&button('slider'))button('slider').value=cfg.f
     }
    }
    invalidate()
   }
   if(el.tagName==='SELECT')el.onchange=update
   else el.oninput=update
  })
  form.querySelectorAll('[data-lz-unit]').forEach(el=>el.onchange=()=>{
   const k=el.dataset.lzUnit
   button(k).value=round(cfg[k]/units[el.dataset.set][el.value],11)
   if(!preview)invalidate();else enable()
  })
  if(button('slider'))button('slider').oninput=e=>{
   cfg.f=+e.target.value;button('f').value=cfg.f;invalidate()
  }
  button('lens').onchange=e=>{
   if(!e.target.checked&&cfg.f>=10&&cfg.f<=300)lastF=cfg.f
   cfg.f=e.target.checked?lastF:0
   if(!cfg.f)cfg.defocus=0
   controls();invalidate()
  }
  trigger('reset',()=>{cfg={...base};lastF=base.f;controls();invalidate();button('source').scrollTop=0})
 }
 async function run(){
  if(waiting||problem||!button('source').reportValidity())return
  const seq=++epoch
  clearTimeout(delay);waiting=true;setError('');enable()
  let project=env.getProject(),physics=assigned(),key=stateKey(),laser={...cfg}
  let materials=Object.fromEntries(project.layers.filter(l=>typeof l.mat==='string'&&l.mat.startsWith('user:')).map(l=>[l.mat,env.getCustom()[l.mat]]))
  try{
   let result=await api('laser',{laser,project,materials,physics})
   if(epoch!==seq||key!==stateKey())return
   if(!result.layers?.length||!result.history?.length)throw Error('Для этой структуры нет температурного профиля.')
   res={...result,laser,projectName:project.name,physicsIds:physics.map(m=>m.id)}
   env.onResult(res);previewHTML(result);output()
   const work=button('work'),box=button('out')
   if(!container.hidden)work.scrollTop+=box.getBoundingClientRect().top-work.getBoundingClientRect().top-10
  }catch(e){if(epoch===seq){setError(e.message)}}
  finally{if(seq===epoch){waiting=false;enable()}}
 }
 function open(){
  const seq=++epoch
  clearTimeout(delay);waiting=false;spotObs?.disconnect();heatObs?.disconnect()
  const saved=env.getSettings()||{}
  cfg={...base}
  for(let [key,v] of Object.entries(base)){
   if(typeof v==='number'&&Number.isFinite(saved[key]))cfg[key]=saved[key]
   if(typeof v==='string'&&typeof saved[key]==='string')cfg[key]=saved[key]
  }
  if(!Object.hasOwn(modes,cfg.mode))cfg.mode=base.mode
  if(!Object.hasOwn(profiles,cfg.profile))cfg.profile=base.profile
  if(!['flat','gaussian'].includes(cfg.temporal))cfg.temporal=base.temporal
  if(!['fixed','insulated'].includes(cfg.rear))cfg.rear=base.rear
  if(![1,2].includes(cfg.mesh))cfg.mesh=1
  if(cfg.f>=10&&cfg.f<=300)lastF=cfg.f
  res=env.getLaser?.()||null
  container.innerHTML=frameHTML(env.getProject(),cfg)
  controls();stackHTML();enable()
  spotObs=new ResizeObserver(redraw);spotObs.observe(button('spot').parentElement)
  trigger('help',about)
  trigger('run',run)
  trigger('studies',()=>{
   if(!waiting&&button('source').reportValidity())experiment(env,cfg,assigned())
  })
  trigger('sweep',()=>{
   const p=env.getProject()
   const mats=Object.fromEntries(p.layers.filter(l=>typeof l.mat==='string'&&l.mat.startsWith('user:')).map(l=>[l.mat,env.getCustom()[l.mat]]))
   sweepDialog({...cfg},p,assigned(),mats)
  })
  trigger('demo',()=>env.loadLaserDemo())
  trigger('profile-csv',()=>csv('laser_profile',['r_um','fluence_J_cm2'],preview.profile))
  trigger('export',()=>{
   if(!res)return
   let project=env.getProject()
   let materials=Object.fromEntries(project.layers.filter(l=>typeof l.mat==='string'&&l.mat.startsWith('user:')).map(l=>[l.mat,env.getCustom()[l.mat]]))
   download('laser_'+project.name+'.json',JSON.stringify({project,physics:assigned(),materials,result:res},null,2))
  })
  preview=null
  if(res){previewHTML(res);output()}else refresh(seq)
 }
 return {open}
}


// Sequential sweep, deliberately independent of the primary run sent to p–n.
function sweepDialog(cfg,project,physics,materials){
 const powerLabel=cfg.mode==='energy'?'Энергия, мкДж':'Мощность, Вт'
 const axes={power:powerLabel,wavelength:'Длина волны, нм',duration:cfg.mode==='cw'?'Экспозиция, нс':'Длительность, нс',radius:'Радиус пучка, мкм'}
 if(cfg.f){axes.f='Фокусное расстояние, мм';axes.defocus='Смещение, мм'}
 if(cfg.mode==='average')axes.rate='Частота, Гц'
 const global={peak_K:'Максимум T, К',A:'Поглощение, доли',Ahot:'Поглощение при нагреве, доли',fluence_J_cm2:'Плотность энергии, Дж/см²',radius_um:'Радиус на образце, мкм',intensity_W_cm2:'Интенсивность, Вт/см²'}
 const local={mean_K:'Средняя T слоя, К',n_hot:'Показатель n(T)',k_hot:'Коэффициент k(T)',sigma_hot:'Проводимость σ(T), См/м',d_sigma_photo_max:'Δσ фото, предел, См/м',G:'Генерация G, м⁻³·с⁻¹'}
 let layers=project.layers.map((l,i)=>[i,(i+1)+'. '+l.name])
 const value=k=>$('ls-'+k).value
 const el=k=>$('ls-'+k)
 const field=(k,label,v)=>`<label>${label}<input type="number" step="any" id="ls-${k}" value="${v}"></label>`
 const menu=(k,label,options)=>`<label>${label}<select id="ls-${k}">${opts(options,'')}</select></label>`
 dialog('Серия лазерных расчётов',`<div id="lz-series">
  <p class="hint">Меняется только выбранный параметр. Каждая точка соответствует отдельному облучению исходной структуры. Значения для одиночного расчёта сохраняются.</p>
  <div class="ls-params">
   ${menu('x','Параметр',axes)}${field('a','От',1)}${field('b','До',2)}${field('n','Точек',9)}
   <button id="ls-run" class="primary">Начать</button>
  </div>
  <div class="row"><small id="ls-status"></small><span class="push"></span><button id="ls-csv" disabled>${icon('export',15)} CSV</button></div>
  <div class="ls-choices">${menu('y','Результат',{...global,...local})}${menu('layer','Слой',Object.fromEntries(layers))}</div>
  <div id="ls-title" class="hint"></div><div class="ls-chart"><canvas id="ls-plot"></canvas></div>
  <details id="ls-log" hidden><summary id="ls-ltitle"></summary><div id="ls-warn"></div></details>
 </div>`,830)
 let rows=[],running=false,cancel=false,btn=el('run'),canvas=el('plot')
 const open=()=>$('dialog').open&&btn===el('run')
 function range(){
  let x=value('x'),a=cfg[x]*.5,b=cfg[x]*1.5
  if(x==='f'){a=Math.max(10,a);b=Math.min(300,b)}
  if(x==='wavelength'){a=cfg.wavelength*.9;b=cfg.wavelength*1.1}
  if(x==='defocus'){a=cfg.defocus-3;b=cfg.defocus+3}
  el('a').value=round(a,10);el('b').value=round(b,10);clear()
 }
 function clear(){
  rows=[];el('csv').disabled=true;el('status').textContent='От 3 до 41 точки на равномерной сетке'
  el('log').hidden=true;draw()
 }
 function measurementAt(d,y,i){
  return Object.hasOwn(local,y)?d?.layers[i]?.[y]:(d?.[y]??d?.beam[y])
 }
 function draw(){
  if(!open())return
  const size=canvasSize(canvas)
  if(!size)return
  const {w,h,ctx}=size
  let y=value('y'),i=+value('layer')
  el('layer').disabled=!Object.hasOwn(local,y)
  let series=rows.map(({v,response})=>[v,measurementAt(response,y,i)])
  const valid=series.filter(a=>Number.isFinite(a[1]))
  ctx.fillStyle='#697e98';ctx.textAlign='center'
  if(!valid.length){
   canvas.onpointermove=null
   el('title').textContent=''
   ctx.fillText(rows.length?'Нет значений. Проверьте коэффициенты и журнал серии.':'Нажмите «Начать», чтобы построить зависимость.',w/2,h/2)
   return
  }
  let x0=+value('a'),x1=+value('b'),minimum=Math.min(...valid.map(a=>a[1])),maximum=Math.max(...valid.map(a=>a[1]))
  let pad=(maximum-minimum)*.08||Math.abs(maximum)*.01||.5
  minimum-=pad;maximum+=pad
  let left=87,right=w-35,top=14,bot=h-38
  let X=x=>left+(x-x0)/(x1-x0)*(right-left),Y=y=>bot-(y-minimum)/(maximum-minimum)*(bot-top)
  for(let j=0;j<=5;j++){
   let x=x0+(x1-x0)*j/5,y=minimum+(maximum-minimum)*j/5
   line(ctx,X(x),top,X(x),bot,'#e1eaf3');line(ctx,left,Y(y),right,Y(y),'#e1eaf3')
   ctx.textAlign='center';ctx.fillText(si(x,5),X(x),bot+11);ctx.textAlign='right';ctx.fillText(si(y,7),left-7,Y(y))
  }
  ctx.textAlign='center';ctx.fillText(axes[value('x')],(left+right)/2,h-7)
  let path=[]
  for(let r of series.concat([[null,null]])){
   if(Number.isFinite(r[1]))path.push(r)
   else if(path.length){paths(ctx,path,X,Y,colors[0]);path=[]}
  }
  valid.forEach(([x,y])=>point(ctx,X(x),Y(y),colors[0],3.7))
  const snap=ctx.getImageData(0,0,canvas.width,canvas.height)
  function show(x){
   const r=valid.reduce((a,b)=>Math.abs(a[0]-x)<Math.abs(b[0]-x)?a:b)
   ctx.putImageData(snap,0,0);point(ctx,X(r[0]),Y(r[1]),'#c05f0a',5)
   el('title').textContent=si(r[0],7)+'   →   '+si(r[1],8)+'     ·     Доступно '+valid.length+' из '+rows.length+' значений'
  }
  canvas.onpointermove=e=>show(x0+(e.offsetX-left)/(right-left)*(x1-x0))
  show((x0+x1)/2)
 }
 function log(){
  let messages=new Map()
  for(let {v,response,error} of rows){
   for(let note of (error?[error]:response.warnings||[])){
    let a=messages.get(note)||[]
    a.push(si(v,5));messages.set(note,a)
   }
  }
  el('log').hidden=!messages.size
  el('ltitle').textContent='Предупреждения и пропуски · '+messages.size
  el('warn').innerHTML=Array.from(messages,([s,vals])=>`<p>${esc(s)}<br><small>${vals.length===rows.length?'Все рассчитанные точки':esc(vals.join(' · '))}</small></p>`).join('')
 }
 async function start(){
  if(running){cancel=true;btn.textContent='Остановка…';return}
  let x=value('x'),a=+value('a'),b=+value('b'),count=+value('n')
  if(!value('a')||!value('b')||!(a<b)||!Number.isInteger(count)||count<3||count>41||x!=='defocus'&&a<=0||x==='f'&&(a<10||b>300)){
   el('status').textContent='Проверьте границы и число точек. Фокусное расстояние от 10 до 300 мм.';return
  }
  const lock=flag=>['x','a','b','n'].forEach(k=>el(k).disabled=flag)
  clear();running=true;cancel=false;lock(true);btn.textContent='Остановить'
  for(let i=0;i<count&&!cancel;i++){
   let v=round(a+(b-a)*i/(count-1),13)
   el('status').textContent='Расчёт '+(i+1)+' из '+count+'  ·  '+si(v,6)
   let r={v}
   try{r.response=await api('laser',{project,materials,physics,laser:{...cfg,[x]:v}})}
   catch(e){r.error=e.message}
   if(!open())return
   rows.push(r);draw();log()
  }
  if(!open())return
  el('status').textContent=(cancel?'Остановлено':'Готово')+'  ·  Расчётов '+rows.filter(r=>r.response).length+' из '+count
  el('csv').disabled=!rows.length;running=false;lock(false);btn.textContent='Повторить'
 }
 el('csv').onclick=()=>{
  const keys=[...Object.keys(global),...Object.keys(local)]
  const head=[value('x'),...keys.slice(0,6),'layer',...keys.slice(6),'notes']
  const all=rows.flatMap(r=>layers.map(([i])=>[r.v,...keys.slice(0,6).map(k=>measurementAt(r.response,k,i)??''),i+1,...keys.slice(6).map(k=>measurementAt(r.response,k,i)??''),'"'+String(r.error||r.response?.warnings?.join(' | ')||'').replaceAll('"','""').replace(/^[=+@-]/,"'$&")+'"']))
  head[0]=({power:cfg.mode==='energy'?'energy_uJ':'input_power_W',wavelength:'wavelength_nm',duration:'duration_ns',rate:'frequency_Hz',f:'f_mm',defocus:'defocus_mm',radius:'input_radius_um'})[value('x')]
  csv('laser_sweep',head,all)
 }
 btn.onclick=start
 el('x').onchange=range
 ;['a','b','n'].forEach(k=>el(k).oninput=clear)
 el('y').onchange=el('layer').onchange=draw
 range()
 const observer=new ResizeObserver(draw);observer.observe(canvas.parentElement)
 $('dialog').addEventListener('close',()=>{cancel=true;observer.disconnect()},{once:true})
}

