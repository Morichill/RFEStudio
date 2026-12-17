import {$,esc,num,icon,csv,toast} from './common.js'

const comps=['Ex','Ey','Ez','Hx','Hy','Hz']
const totalThickness=p=>p.layers.reduce((n,v)=>n+v.thickness,0)
const clamp=(t,a,b)=>Math.max(a,Math.min(b,t))
const f3=n=>Number.isFinite(n)?Number(n.toPrecision(5)).toLocaleString('ru-RU',{maximumSignificantDigits:5}):'—'
const label={E:'|E|² / |E₀|²',H:'|Z₀H|² / |E₀|²',S:'⟨Sz⟩ / S₀'}
const ramps={
 power:['#151845','#2541a0','#167fcb','#16bfb9','#6ede82','#e3ed69','#ffc346','#f46a30','#c02543','#fff1df'],
 sign:['#1064d7','#54b1ff','#afe9ff','#f4f3f2','#ffcf98','#f57348','#ab2132'],
 phase:['#9f3c9f','#5756d8','#00a4f6','#28d99c','#ede55d','#ff8d38','#e94060','#9f3c9f']
}
const rgb=key=>ramps[key].map(c=>[1,3,5].map(i=>parseInt(c.slice(i,i+2),16)))
function palette(r,f){
 const v=clamp(f,0,1)*(r.length-1),k=Math.min(Math.floor(v),r.length-2)
 return r[k].map((x,i)=>Math.round(x+(v-k)*(r[k+1][i]-x)))
}
function scalar(map,quantity,style,phase){
 if(quantity==='E')return map.intensity
 const F=map.fields, dot=(a,b,i)=>F[a].re[i]*F[b].re[i]+F[a].im[i]*F[b].im[i]
 if(quantity==='H')return map.intensity.map((_,i)=>dot('Hx','Hx',i)+dot('Hy','Hy',i)+dot('Hz','Hz',i))
 if(quantity==='S')return map.intensity.map((_,i)=>dot('Ex','Hy',i)-dot('Ey','Hx',i))
 const {re,im}=F[quantity]
 const t=phase*Math.PI/180
 return re.map((x,i)=>style==='arg'?(Math.hypot(x,im[i])<1e-10?NaN:180/Math.PI*Math.atan2(im[i],x)):style==='real'?Math.cos(t)*x+Math.sin(t)*im[i]:style==='imag'?im[i]:Math.hypot(x,im[i]))
}
function keyFor(p,ctx){
 return JSON.stringify([p,p.layers.map(l=>typeof l.mat==='string'?ctx.getCustom()[l.mat]?.rows:null)])
}
function axisNames(m){return m.plane==='Z'?['Z','']:m.plane.split('')}
const normal={XY:'Z',XZ:'Y',YZ:'X'}
const labels={abs:'Модуль',real:'Мгновенное значение',imag:'Мнимая часть',arg:'Фаза, °'}
const ws=(p)=>p.count===1?p.lo:(p.lo+p.hi)/2
const opt=(k,v)=>`<option value="${k}">${v}</option>`
const largest=(values)=>values.reduce((best,n,i)=>Number.isFinite(n)&&(best<0||values[best]<n)?i:best,-1)

// Outline of the physical intersection, independent of the DFT sampling grid.
// The tapered sections grow towards the substrate at positive z.
function traceLayers(c,source,map,X,Y,left,top,W,H){
 const {plane:k,position:d}=map
 c.save();c.beginPath();c.rect(left,top,W,H);c.clip()
 c.lineWidth=1.25;c.setLineDash([5,3]);c.strokeStyle='#fffef4d9'
 c.shadowColor='#202c46';c.shadowBlur=2
 let z=0
 for(const l of source.layers){
  const z0=z;z+=l.thickness
  const xy=k==='XY', h=l.thickness,x=l.cx||0,y=l.cy||0,t=(l.angle||0)*Math.PI/180
  const a=Math.cos(t),b=Math.sin(t),r=l.x/2,s=l.shape==='ellipse'?l.y/2:r
  const box=['square','pyramid'].includes(l.shape)
  const scale=p=>l.shape==='sphere'?Math.sqrt(Math.max(0,4*p*(1-p))):['cone','pyramid'].includes(l.shape)?p:1
  if(xy){
   if(d<z0||d>=z||l.shape==='film')continue
   const m=scale((d-z0)/h)
   c.beginPath()
   for(let j=0;j<=(box?4:128);j++){
    const u=m*r*(box?[1,1,-1,-1,1][j]:Math.cos(j*Math.PI/64))
    const v=m*s*(box?[1,-1,-1,1,1][j]:Math.sin(j*Math.PI/64))
    c[j?'lineTo':'moveTo'](X(x+a*u-b*v),Y(y+b*u+a*v))
   }
   c.closePath();c.stroke();continue
  }
  if(l.shape==='film'){
   c.strokeRect(left,Y(z0),W,Y(z)-Y(z0));continue
  }
  const alongX=k==='XZ'
  const other=alongX?d-y:x-d,centre=alongX?x:y
  const p=alongX?a:b,q=alongX?-b:a
  const A=(p/r)**2+(q/s)**2,B=p*(-q)*other/(r*r)+q*p*other/(s*s)
  const C=other**2*((q/r)**2+(p/s)**2)
  const L=[],R=[]
  for(let j=0;j<=140;j++){
   const m=scale(j/140)
   let low=-Infinity,high=Infinity
   if(box){
    for(const [f,g] of [[p,-q*other],[q,p*other]]){
     if(Math.abs(f)<1e-12){if(Math.abs(g)>m*r)low=Infinity;continue}
     const ux=(m*r-g)/f,vx=(-m*r-g)/f
     low=Math.max(low,Math.min(ux,vx));high=Math.min(high,Math.max(ux,vx))
    }
   }else{
    const discr=B*B-A*(C-m*m)
    if(discr<0)continue
    low=(-B-Math.sqrt(discr))/A;high=(-B+Math.sqrt(discr))/A
   }
   if(low<=high){
    const target=Y(z0+h*j/140)
    L.push([X(centre+low),target]);R.push([X(centre+high),target])
   }
  }
  if(L.length){
   c.beginPath();for(const point of L.concat(R.reverse()))c.lineTo(...point)
   c.closePath();c.stroke()
  }
 }
 c.restore()
}


export function mount(root,ctx){
 root.innerHTML=`<div class="ws-bar">
 <h2>Поля</h2><span class="nf-pill">Meep · CPU</span><span class="nf-name" id="nf-name"></span>
 <div class="push"></div><button id="nf-example">${icon('ellipse')} Пример с эллипсом</button>
 <button id="nf-stop" hidden>Остановить</button><button id="nf-run" class="primary">${icon('play')} Рассчитать поле</button></div>
 <div class="nf-body"><div class="nf-aside nf-card">
 <div class="row"><h3>Сечение</h3><span class="push"></span><small id="nf-dx"></small></div>
 <div class="nf-grid"><label>Длина волны, нм<input type="number" step="any" id="nf-lambda" min="0"></label>
 <label>Плоскость<select id="nf-plane"></select></label></div>
 <div id="nf-where"><label><span id="nf-position-name"></span><input id="nf-pos" type="number" step="any"></label>
 <input id="nf-slider" type="range" aria-label="Сместить сечение"><div class="row"><small id="nf-from"></small><span class="push"></span><small id="nf-to"></small></div></div>
 <div id="nf-layers"></div>
 <div id="nf-msg" role="status"></div><progress id="nf-progress" value="0" max="100" hidden></progress>
 <hr><h3>Отображение</h3>
 <label>Величина<select id="nf-kind">${Object.entries(label).map(([k,v])=>opt(k,v)).join('')}${comps.map(k=>opt(k,k[0]==='E'?k+' / E₀':'Z₀'+k+' / E₀')).join('')}</select></label>
 <label id="nf-modes">Представление<select id="nf-mode">${Object.entries(labels).map(([k,v])=>opt(k,v)).join('')}</select></label>
 <label id="nf-time"><span id="nf-angle">ωt = 0°</span><input type="range" id="nf-phase" min="0" max="360" value="0"></label>
 <label class="nf-check" id="nf-ar"><input type="checkbox" id="nf-aspect" checked>Единый масштаб осей</label>
 <label class="nf-check"><input type="checkbox" id="nf-show" checked>Контуры структуры</label>
 <label class="nf-check" id="nf-log-box"><input type="checkbox" id="nf-log">Логарифмическая шкала, дБ</label>
 <div class="nf-key">E₀ — опорное поле в воздухе. Плоскость R задаёт начало отсчёта фазы. Величина |E|² характеризует поле, для потока мощности выберите ⟨Sz⟩.</div>
 <details id="nf-info"><summary>Проверки и допущения</summary><div id="nf-notes"></div></details>
 </div><div class="nf-main nf-card">
 <div class="nf-head"><span id="nf-title"></span><span id="nf-meta"></span><span id="nf-mark" hidden>Пример</span><div class="push"></div>
 <button id="nf-export" title="Все комплексные компоненты и координаты">${icon('export',15)} CSV</button><button id="nf-image" title="Сохранить карту с осями и шкалой">PNG</button></div>
 <div id="nf-plot"><canvas id="nf-can" aria-label="Карта поля"></canvas><div id="nf-empty" hidden><b>Сечение поля</b><span>Задайте параметры и нажмите «Рассчитать поле»</span></div></div>
 <div id="nf-caption"></div>
 <div class="nf-foot"><div><small>Положение зонда</small><b id="nf-coord">—</b></div><div><small id="nf-zlabel">Значение</small><b id="nf-value">—</b></div><div><small>Максимум |E|² / |E₀|²</small><b id="nf-max">—</b></div></div>
 </div></div>`
 let project,key='',data,source,demo=false,busy=false,cursor=null,layout,values,raster,scale,caption,checkId=0
 const canvas=$('nf-can'),box=$('nf-plot'),c=canvas.getContext('2d')
 const plane=()=>$('nf-plane').value,wl=()=>+$('nf-lambda').value
 const pos=()=>plane()==='Z'?0:+$('nf-pos').value
 const settings=()=>({wavelength:wl(),position:pos(),plane:plane()})
 const task=()=>({...project,mode:'meep',lo:wl(),hi:wl(),count:1})
 const options=()=>({plane:plane(),position:pos()})
 function message(s,error=false){$('nf-msg').textContent=s;$('nf-msg').classList.toggle('error',error)}
 function windowLimits(reset){
  const k=plane(),z=k==='XY',end=z?totalThickness(project)+project.t:(k==='XZ'?project.py:project.px)/2,start=z?-project.r:-end
  $('nf-where').hidden=k==='Z'
  $('nf-position-name').textContent='Координата '+(normal[k]||'Z')+', нм'
  if(reset)$('nf-pos').value=z?project.layers[0].thickness/2:0
  for(const name of ['nf-slider','nf-pos']){const el=$(name);el.min=start;el.max=end}
  $('nf-slider').step='any';$('nf-slider').value=pos()
  $('nf-from').textContent=num(start)+' нм';$('nf-to').textContent=num(end)+' нм'
 }
 function matches(){return !!data&&data.plane===plane()&&data.wavelength===wl()&&data.position===pos()}
 async function check(save=true){
  const id=++checkId
  if(!project||busy)return
  $('nf-mark').hidden=!data||(!demo&&matches())
  $('nf-mark').textContent=matches()?'Готовый пример':'Предыдущий расчёт'
  if(!wl()||wl()<=0||plane()!=='Z'&&!$('nf-pos').value){message('Проверьте длину волны и координату.',true);return}
  if(save)ctx.saveSettings(settings())
  try{
   const r=await ctx.studyCheck('nearfield',task(),options())
   if(id!==checkId||busy)return
   if(!r.ok)throw Error(r.errors.join(' '))
   const need=r.need
   message((matches()?'Расчёт завершён. ':'')+need.shape.join(' × ')+' ячеек · ОЗУ '+num(need.ram/2**30,2)+' ГиБ · диск '+num(need.disk/2**20,0)+' МиБ')
  }catch(e){if(id===checkId&&!busy)message(e.message,true)}
 }
 function controls(){
  const q=$('nf-kind').value,part=comps.includes(q),m=$('nf-mode').value
  $('nf-modes').hidden=!part;$('nf-time').hidden=!part||m!=='real'
  $('nf-angle').textContent='ωt = '+$('nf-phase').value+'°'
  $('nf-ar').hidden=(data?.plane||plane())==='Z'
  $('nf-log-box').hidden=q==='S'||part&&m!=='abs'
  $('nf-export').disabled=$('nf-image').disabled=!data
  $('nf-empty').hidden=!!data
  $('nf-info').hidden=!data
  if(!data){
   $('nf-title').textContent='Результаты Meep';$('nf-meta').textContent=''
   $('nf-caption').textContent='Свет распространяется вдоль +Z. Первая поверхность образца находится при Z = 0.'
   for(const name of ['nf-coord','nf-value','nf-max'])$(name).textContent='—'
   c.clearRect(0,0,canvas.width,canvas.height);layout=null;return
  }
  $('nf-title').textContent=data.plane+' · '+num(data.wavelength)+' нм · '+data.pol
  $('nf-meta').textContent=(normal[data.plane]?normal[data.plane]+' = '+num(data.position)+' нм   ·   ':'')+data.nu+(data.nv>1?' × '+data.nv:'')+' узл.'
  $('nf-max').textContent=f3(data.maximum.value)
  $('nf-notes').innerHTML=`<p>Meep ${esc(data.meep)}. Неоднородность в пустой ячейке ${f3(100*data.reference.ripple)} %. Изменение поля к концу расчёта ${data.tailChange==null?'—':f3(100*data.tailChange)+' %'}.</p>`+data.warnings.map(s=>'<p>'+esc(s)+'</p>').join('')
  $('nf-caption').textContent=(source.name+' · Δ = '+num(source.dx)+' нм · Перемещайте зонд мышью. Щелчок закрепляет или освобождает его.')
  const log=$('nf-log').checked&&!$('nf-log-box').hidden
  caption=(label[q]||((q[0]==='H'?'Z₀':'')+q+' / E₀ · '+labels[m]))+(log?' · дБ':'')
  $('nf-zlabel').textContent=caption
  values=scalar(data,q,m,+$('nf-phase').value)
  if(log)values=values.map(v=>(part?20:10)*Math.log10(Math.max(v,part?1e-6:1e-12)))
  const cyclic=part&&m==='arg',signed=q==='S'||part&&!['abs','arg'].includes(m)
  let min=Infinity,max=-Infinity
  for(const v of values)if(Number.isFinite(v)){min=Math.min(v,min);max=Math.max(v,max)}
  if(cyclic){min=-180;max=180}
  else if(signed){max=Math.max(Math.abs(min),Math.abs(max),1e-9);min=-max}
  else if(log){max=Math.ceil(max);min=Math.min(max-1,Math.floor(min))}
  else{min=0;max=Math.max(1e-10,max)}
  const ramp=rgb(cyclic?'phase':signed?'sign':'power')
  scale={min,max,ramp}
  if(data.plane!=='Z'){
   raster=document.createElement('canvas')
   raster.width=data.nu;raster.height=data.nv
   const rc=raster.getContext('2d'),img=rc.createImageData(data.nu,data.nv)
   for(let j=0;j<data.nv;j++)for(let i=0;i<data.nu;i++){
    const v=values[(data.plane==='XY'?data.nv-j-1:j)*data.nu+i]
    const rgb=Number.isFinite(v)?palette(ramp,(v-min)/(max-min)):[26,36,55]
    img.data.set([...rgb,255],4*(j*data.nu+i))
   }
   rc.putImageData(img,0,0)
  }
  draw()
 }
 function draw(){
  if(!data||!scale||!box.clientWidth||!box.clientHeight)return
  const w=box.clientWidth,h=box.clientHeight,dpr=Math.min(devicePixelRatio||1,2)
  canvas.width=w*dpr;canvas.height=h*dpr;c.scale(dpr,dpr)
  c.fillStyle='#101e31';c.fillRect(0,0,w,h)
  const {min,max,ramp}=scale,{u,v,nu,nv,plane:k}=data,profile=k==='Z',xy=k==='XY'
  const [a,b]=axisNames(data)
  let W=w-(profile?110:180),H=h-99
  const dx=source.dx,u0=u[0]-(profile?0:dx*.5),u1=u.at(-1)+(profile?0:dx*.5),v0=profile?min:v[0]-dx*.5,v1=profile?max:v.at(-1)+dx*.5
  if($('nf-aspect').checked&&!profile){
   const f=Math.min(W/(u1-u0),H/(v1-v0))
   W=f*(u1-u0);H=f*(v1-v0)
  }
  const side=!profile&&w-W>408
  const gap=side?Math.min(348,Math.max(164,(w-W-190)*.8)):0
  const left=(w-(profile?0:72)-W-gap)/2+12,top=(h-H)/2+1
  const X=x=>left+W*(x-u0)/(u1-u0)
  const Y=y=>top+H*(profile||xy?(v1-y):(y-v0))/(v1-v0)
  layout={left,top,W,H,u0,u1,v0,v1}
  function line(x1,y1,x2,y2,stroke){c.strokeStyle=stroke;c.beginPath();c.moveTo(x1,y1);c.lineTo(x2,y2);c.stroke()}
  function txt(s,x,y,align='left',color='#b4cbe0',size=11,maxw=500){
   c.fillStyle=color;c.textAlign=align;c.font=size+'px "Segoe UI", Arial';c.fillText(s,x,y,maxw)
  }
  txt(caption,20,24,'left','#f3f8ff',14,w*.49)
  txt(num(data.wavelength)+' нм · '+data.pol+' · '+k+(normal[k]?'   '+normal[k]+' = '+num(data.position)+' нм':''),w-20,24,'right','#a4bbd3',12,w*.43)
  if(!profile){
   c.imageSmoothingEnabled=false
   c.drawImage(raster,left,top,W,H)
   const cb=w-89
   const grad=c.createLinearGradient(0,top+H,0,top)
   ramp.forEach((v,i)=>grad.addColorStop(i/(ramp.length-1),'rgb('+v.join(',')+')'))
   c.fillStyle=grad;c.fillRect(cb,top,12,H)
   for(let i=0;i<=4;i++)txt(f3(min+i*(max-min)/4),cb+19,top+H-H*i/4+4,'left','#c8d8e9',11,63)
  }
  const ticksX=Math.max(1,Math.min(8,Math.floor(W/76))),ticksY=Math.max(1,Math.min(8,Math.floor(H/49)))
  for(let i=0;i<=ticksX;i++){
   const x=u0+i*(u1-u0)/ticksX
   if(profile)line(X(x),top,X(x),top+H,'#273a51')
   txt(num(x,2),X(x),top+H+18,'center','#bfd0e6',11,Math.max(28,W/ticksX-4))
  }
  for(let j=0;j<=ticksY;j++){
   const y=v0+j*(v1-v0)/ticksY
   if(profile)line(left,Y(y),left+W,Y(y),'#273a51')
   txt(num(y,3),left-10,Y(y)+4,'right','#bfd0e6',11,left-15)
  }
  txt(a+', нм',left+W/2,h-10,'center','#eef5ff',12)
  if(!profile)txt(b+', нм',left-8,top-12,'right','#eef5ff',12)
  if($('nf-show').checked&&!profile)traceLayers(c,source,data,X,Y,left,top,W,H)
  if($('nf-show').checked&&profile){
   let z=0
   c.save();c.beginPath();c.rect(left,top,W,H);c.clip();c.setLineDash([4,3])
   for(const l of [...source.layers,null]){
    if(l){c.fillStyle=l.color+'28';c.fillRect(X(z),top,X(z+l.thickness)-X(z),H)}
    line(X(z),top,X(z),top+H,'#d7efff98')
    if(l)z+=l.thickness
   }
   c.restore()
  }
  c.strokeStyle='#accbec71';c.strokeRect(left,top,W,H)
  if(profile){
   c.strokeStyle='#61dfce';c.lineWidth=2;c.beginPath()
   let begin=true
   values.forEach((val,i)=>{if(!Number.isFinite(val)){begin=true;return}
    c[begin?'moveTo':'lineTo'](X(u[i]),Y(val));begin=false})
   c.stroke();c.lineWidth=1
  }
  const n=cursor?.idx??Math.max(0,largest(data.intensity))
  const i=n%nu,j=Math.floor(n/nu),x=X(u[i]),y=Y(profile?values[n]:v[j])
  if(side){
   const start=left+W+32,end=start+gap-55
   const D=value=>start+(value-min)/(max-min)*(end-start)
   for(let a=0;a<=4;a++){
    const xx=start+(end-start)*a/4
    line(xx,top,xx,top+H,'#32445b')
    if(a%2===0)txt(f3(min+(max-min)*a/4),xx,top+H+18,'center','#c7deef',11,(end-start)*.46)
   }
   for(let a=0;a<=ticksY;a++){
    const yy=top+H*a/ticksY
    line(start,yy,end,yy,'#263b53')
   }
   txt('Профиль · '+axisNames(data)[0]+' = '+num(u[i])+' нм',start+(end-start)/2,top-12,'center','#d6e8fa',12,end-start+26)
   txt(caption,start+(end-start)/2,h-10,'center','#d6e8fa',11,end-start+25)
   c.strokeStyle='#6ce7ce';c.lineWidth=1.8;c.beginPath();let move=true
   for(let a=0;a<nv;a++){
    const vr=values[a*nu+i]
    if(!Number.isFinite(vr)){move=true;continue}
    c[move?'moveTo':'lineTo'](D(vr),Y(v[a]));move=false
   }
   c.stroke();c.lineWidth=1
   if(Number.isFinite(values[n])){
    line(start,y,end,y,'#ffffffaa');c.fillStyle='#fff';c.beginPath();c.arc(D(values[n]),y,4,0,Math.PI*2);c.fill()
   }
  }
  if(Number.isFinite(y)){
   c.save();c.setLineDash([3,3]);line(x,top,x,top+H,'#ffffff90');line(left,y,left+W,y,'#ffffff90');c.restore()
   c.fillStyle='#0d2546';c.strokeStyle='#fcfcf8';c.lineWidth=2;c.beginPath();c.arc(x,y,4.5,0,Math.PI*2);c.fill();c.stroke()
  }
  $('nf-coord').textContent=a+' '+num(u[i])+(b?'   ·   '+b+' '+num(v[j]):'')+' нм'+(cursor?.pinned?'  ✓':'')
  $('nf-value').textContent=f3(values[n])
 }

 function probe(e,click=false){
  if(!layout||(!click&&cursor?.pinned))return
  const {left,top,W,H}=layout
  const hor=(e.offsetX-left)/W,ver=(e.offsetY-top)/H
  if(hor<0||ver<0||hor>1||ver>1)return
  const u=data.plane==='Z'?Math.round(hor*(data.nu-1)):Math.min(data.nu-1,Math.floor(hor*data.nu))
  const v=Math.min(data.nv-1,Math.floor((data.plane==='XY'?1-ver:ver)*data.nv))
  const next=v*data.nu+u
  if(!click&&next===cursor?.idx)return
  cursor={idx:next,pinned:click&&!cursor?.pinned};draw()
 }
 canvas.onpointermove=e=>probe(e)
 canvas.onclick=e=>probe(e,true)
 $('nf-image').onclick=()=>{
  const a=document.createElement('a');a.download='Meep-'+data.plane+'-'+data.wavelength+'nm.png'
  a.href=canvas.toDataURL();a.click()
 }
 $('nf-export').onclick=()=>{
  const [a,b]=axisNames(data),cols=[a+'_nm',...(b?[b+'_nm',normal[data.plane]+'_nm']:[]),'lambda_nm','E2_over_E02','Sz_over_S0',...comps.flatMap(k=>['Re_'+k,'Im_'+k])]
  const flux=scalar(data,'S')
  const rows=data.intensity.map((E2,i)=>[data.u[i%data.nu],...(b?[data.v[Math.floor(i/data.nu)],data.position]:[]),data.wavelength,E2,flux[i],...comps.flatMap(k=>[data.fields[k].re[i],data.fields[k].im[i]])])
  csv('Meep-'+data.plane+'-'+data.wavelength+'nm',cols,rows)
 }
 $('nf-run').onclick=async()=>{
  if(!wl()||wl()<=0||(plane()!=='Z'&&!$('nf-pos').value))return message('Проверьте длину волны и координату.',true)
  if(busy)return
  busy=true;checkId++;ctx.saveSettings(settings())
  const lock=on=>{
   $('nf-run').disabled=on;$('nf-example').disabled=on;$('nf-stop').hidden=$('nf-progress').hidden=!on
   for(const el of root.querySelectorAll('#nf-layers button,#nf-lambda,#nf-plane,#nf-pos,#nf-slider'))el.disabled=on
  }
  lock(true);$('nf-progress').value=0
  try{
   const result=await ctx.study('nearfield',task(),options(),(v,s)=>{
    $('nf-progress').value=v;message(s+' · '+num(v,0)+' %')
   })
   data=result;source=project;demo=false;cursor=null;controls()
   busy=false;check(false)
  }catch(e){message(e.message,true)}
  finally{busy=false;lock(false)}
 }
 $('nf-stop').onclick=()=>ctx.stopStudy()
 for(const k of ['kind','mode','log','aspect','show'])$('nf-'+k).onchange=controls
 $('nf-phase').oninput=controls
 $('nf-plane').onchange=()=>{windowLimits(true);check()}
 $('nf-pos').onchange=()=>{windowLimits(false);check()}
 $('nf-slider').oninput=e=>{$('nf-pos').value=+(+e.target.value).toFixed(2)}
 $('nf-slider').onchange=()=>check()
 $('nf-lambda').onchange=()=>check()
 let preset
 async function example(){
  if(!preset)preset=await fetch('ellipse.json').then(r=>r.json())
  return preset
 }
 $('nf-example').onclick=async()=>{
  try{
   const ex=await example()
   if(!ctx.applyProject(ex.source))return
   ctx.saveSettings({position:ex.value.position,plane:ex.value.plane,wavelength:ex.value.wavelength})
   await open(true)
   toast('Эллипс перенесён в модель. Предыдущий проект доступен по кнопке отмены.')
  }catch(e){toast(e.message)}
 }
 const observer=new ResizeObserver(()=>draw());observer.observe(box)
 async function open(force=false){
  const next=ctx.getProject()
  const k=keyFor(next,ctx)
  if(force||k!==key){
   key=k;data=source=null;cursor=null;demo=false;project=structuredClone(next)
   const periodic=project.layers.some(l=>l.shape!=='film')
   const cfg=ctx.getSettings()
   $('nf-name').textContent=project.name
   $('nf-name').title=project.name
   $('nf-dx').textContent='Δ = '+num(project.dx)+' нм'
   const planes=periodic?['XZ','YZ','XY']:['Z']
   $('nf-plane').innerHTML=planes.map(k=>opt(k,k==='Z'?'Профиль Z':k)).join('')
   $('nf-plane').value=planes.includes(cfg.plane)?cfg.plane:planes[0]
   $('nf-lambda').value=Number.isFinite(cfg.wavelength)&&cfg.wavelength>=project.lo&&cfg.wavelength<=(project.count===1?project.lo:project.hi)?cfg.wavelength:ws(project)
   $('nf-pos').value=Number.isFinite(cfg.position)?cfg.position:0
   windowLimits(false)
   if(pos()<+$('nf-pos').min||pos()>+$('nf-pos').max)windowLimits(true)
   let z=0
   $('nf-layers').innerHTML=periodic?'Сечение XY через середину слоя<br>'+project.layers.map(l=>{
    const d=z+l.thickness/2;z+=l.thickness
    return `<button data-nfz="${d}" title="Z = ${num(d)} нм"><i style="background:${l.color}"></i><span>${esc(l.name)}</span></button>`
   }).join(''):'Для сплошных слоёв вектор поля зависит только от Z.'
   root.querySelectorAll('[data-nfz]').forEach(b=>b.onclick=()=>{
    $('nf-plane').value='XY';$('nf-pos').value=b.dataset.nfz;windowLimits(false);check()
   })
   $('nf-kind').value='E';$('nf-log').checked=false;controls()
   if(periodic){
    try{
     const ex=await example()
     const bundle=(force||keyFor(ex.source,ctx)===key)?ex:await fetch('disks.json').then(r=>r.json())
     if(k!==key||busy||data)return
     if(keyFor(bundle.source,ctx)===key){
      source=project;data=bundle.value;demo=true
      if(!cfg.plane||force){$('nf-plane').value=data.plane;$('nf-pos').value=data.position;windowLimits(false)}
     }
    }catch{}
   }
  }
  controls();check(false)
 }
 return {open}
}

