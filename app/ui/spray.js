import {$,num,table,csv} from './common.js'

export function sprayPanel(s){
 if(!s)return ''
 const drops=s.drops.map(d=>[d.id,d.particles,num(d.mass_pg,3),num(d.diameter_um,3),num(Math.hypot(...d.velocity),2)])
 return `<section id="spray-view">
 <h3>3D · расплав и отрыв капель</h3>
 ${s.layer_ids?`<label>Цвет частиц · ${s.particles} узлов · шаг ${num(s.spacing_um,3)} мкм
 <select id="spray-color"><option>Температура, К</option><option>Доля расплава</option><option>Связь с подложкой</option></select></label>`:`<p>Слой ${s.layer} · начало при ${num(s.start_ns,4)} нс · ${s.particles} частиц · охват ${num(100*s.coverage,1)} % объёма ванны</p>`}
 <canvas id="spray-canvas" width="1440" height="680" aria-label="Расплав в координатах x, y, z. Перетащите для вращения." style="width:100%;border-radius:8px;touch-action:none;cursor:grab"></canvas>
 <div class="row" style="margin:6px 0;gap:10px"><button style="flex:none" type="button" id="spray-play">Повторить</button>
 <input type="range" min="0" max="${s.frames.length-1}" value="${s.frames.length-1}" id="spray-frame" aria-label="Кадр 3D">
 <button style="flex:none" type="button" id="spray-reset">Исходный вид</button></div>
 <div id="spray-label" class="ls-stats"></div>
 <small>Потяните для вращения, используйте колесо для масштаба. Время от начала 3D. ${s.layer_ids?'Испарившиеся частицы скрыты.':'Цвет показывает связь с подложкой.'}</small>
 <p>Максимум νₜ · ${s.max_eddy_m2_s.toExponential(3)} м²/с · сжатие ${num(100*s.max_compression,2)} %${s.layer_ids?'':' · изменение кинетической энергии от внешнего импульса '+s.added_uJ.toExponential(3)+' мкДж'}.</p>
 <h3>Последний кадр</h3>
 ${drops.length?table(['Капля','Частицы','Масса, пг','Диаметр, мкм','Скорость, м/с'],drops):'<p>Отделённых групп из четырёх и более частиц нет.</p>'}
 <p>На подложке ${num(s.attached_pg,3)} пг · в каплях ${num(s.frames.at(-1).detached_pg,3)} пг · мелкие группы ${num(s.unresolved_pg,3)} пг</p>
 <div class="row" style="margin:12px 0"><button type="button" id="spray-csv">Частицы CSV</button>
 <button type="button" id="spray-drops">Капли CSV</button></div></section>`
}

export function showSpray(s){
 if(!s)return
 const canvas=$('spray-canvas'),ctx=canvas.getContext('2d'),range=$('spray-frame'),play=$('spray-play')
 const radius=Math.max(...s.frames[0].xyz_um.map(([x,y])=>Math.hypot(x,y)),1e-9)
 const base=Math.min(...s.frames[0].xyz_um.map(r=>r[2]))
 let yaw=-.58,pitch=.30,zoom=1,drag=null,timer
 const selector=$('spray-color')
 const lowK=s.frames[0].temperature_K?.[0]
 const highK=selector?Math.max(lowK+1,...s.frames.map(f=>Math.max(...f.temperature_K))):0
 if(selector)selector.onchange=paint
 const colors=['#39c4dd','#ffb347','#dc8eff']
 function paint(){
  const f=s.frames[+range.value]
  const c=Math.cos(yaw),ss=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch)
  let low=0,high=0,width=radius
  for(const frame of s.frames)for(const [x,y,z] of frame.xyz_um){
   const dy=sp*(x*ss+y*c)+cp*(z-base)
   low=Math.min(low,dy);high=Math.max(high,dy);width=Math.max(width,Math.abs(x*c-y*ss))
  }
  const scale=zoom*Math.min(255/width,238/(high-low||radius)), center=176+scale*(low+high)/2
  function project([x,y,z]){
   const depth=x*ss+y*c,up=z-base
   return [360+scale*(x*c-y*ss),center-scale*(sp*depth+cp*up),cp*depth-sp*up]
  }
  ctx.setTransform(2,0,0,2,0,0)
  ctx.fillStyle='#0a1b32';ctx.fillRect(0,0,720,340)
  function line(a,b,color){
   ctx.strokeStyle=color
   ctx.beginPath();ctx.moveTo(...a.slice(0,2));ctx.lineTo(...b.slice(0,2));ctx.stroke()
  }
  for(let i=-6;i<=6;i++){
   const u=i*radius/5,k=radius*1.2
   line(project([-k,u,base]),project([k,u,base]),'#24405c')
   line(project([u,-k,base]),project([u,k,base]),'#24405c')
  }
  const size=s.layer_ids?Math.max(1.2,.46*scale*s.spacing_um):Math.max(2,Math.min(19,scale*radius*.82/Math.sqrt(s.particles)))
  const points=f.xyz_um.map((p,i)=>[...project(p),f.tags[i],i]).sort((a,b)=>b[2]-a[2])
  const mode=selector?.selectedIndex??2
  const tint=t=>'hsl('+(213-208*t)+' 90% '+(62-9*t)+'%)'
  for(const [x,y,depth,id,i] of points){
   if(id===-2)continue
   if(x<-size||x>720+size||y<-size||y>340+size)continue
   const color=mode===0?tint((f.temperature_K[i]-lowK)/(highK-lowK)):mode===1?tint(f.liquid[i]):colors[id<0?2:id>0?1:0]
   const g=ctx.createRadialGradient(x-size*.29,y-size*.38,0,x,y,size)
   g.addColorStop(0,'#ebfcff');g.addColorStop(.45,color);g.addColorStop(1,id>0?'#9c3d11':'#135579')
   ctx.fillStyle=g;ctx.beginPath();ctx.arc(x,y,size,0,2*Math.PI);ctx.fill()
  }
  ctx.font='13px Segoe UI, sans-serif'
  ctx.fillStyle='#f0f6ff';ctx.fillText('+'+num(f.time_ns,3)+' нс',16,24)
  if(mode<2){
   for(let i=0;i<180;i++){ctx.fillStyle=tint(i/179);ctx.fillRect(442+i,16,1,9)}
   ctx.fillStyle='#e2ecf7';ctx.fillText(mode?'0 %':num(lowK,0)+' К',380,25)
   ctx.fillText(mode?'100 %':num(highK,0)+' К',632,25)
  }else [s.layer_ids?'Основа':'Расплав','Капли','Менее 4 частиц'].forEach((label,i)=>{
   const x=391+90*i
   ctx.fillStyle=colors[i];ctx.beginPath();ctx.arc(x,20,4.5,0,2*Math.PI);ctx.fill()
   ctx.fillStyle='#e2ecf7';ctx.fillText(label,x+10,24)
  })
  const origin=project([0,0,base])
  for(const [a,label] of [[[1,0,0],'x'],[[0,1,0],'y'],[[0,0,1],'z']]){
   const p=project([a[0],a[1],a[2]+base]),end=[50+34*(p[0]-origin[0])/scale,290+34*(p[1]-origin[1])/scale]
   line([50,290],end,'#9bcbff');ctx.fillText(label,end[0]+3,end[1])
  }
  const unit=10**Math.floor(Math.log10(120/scale)),bar=[5,2,1].find(x=>x*unit*scale<=120)*unit
  line([695-bar*scale,311],[695,311],'#fff');ctx.fillText(num(bar,4)+' мкм',610,329)
  $('spray-label').textContent='Кадр '+(+range.value+1)+' / '+s.frames.length+' · Капли '+f.count+' · Отделено '+num(f.detached_pg,3)+' пг'
 }
 function stop(){clearInterval(timer);timer=null;play.textContent='Повторить'}
 play.onclick=()=>{
  if(timer)return stop()
  if(+range.value===s.frames.length-1)range.value=0
  paint();play.textContent='Пауза'
  timer=setInterval(()=>{
   if(!canvas.isConnected||!$('dialog').open)return stop()
   range.value=+range.value+1;paint()
   if(+range.value===s.frames.length-1)stop()
  },280)
 }
 range.oninput=()=>{stop();paint()}
 $('spray-reset').onclick=()=>{yaw=-.58;pitch=.30;zoom=1;paint()}
 canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)}
 canvas.onlostpointercapture=()=>{drag=null}
 canvas.onpointermove=e=>{
  if(!drag)return
  yaw+=(e.clientX-drag[0])*.01;pitch=Math.max(-1.57,Math.min(1.57,pitch+(e.clientY-drag[1])*.01))
  drag=[e.clientX,e.clientY];paint()
 }
 canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.12,Math.min(8,zoom*Math.exp(-.001*e.deltaY)));paint()}
 $('spray-csv').onclick=()=>csv('particles',['id','mass_pg','x_um','y_um','z_um','vx','vy','vz','group',...(s.layer_ids?['layer','T_K','liquid','crystallized']:[])],
  s.frames.at(-1).xyz_um.map((r,i)=>[i+1,s.particle_mass_pg[i],...r,...s.velocity_m_s[i],s.frames.at(-1).tags[i],...(s.layer_ids?[s.layer_ids[i],s.frames.at(-1).temperature_K[i],s.frames.at(-1).liquid[i],s.crystallized[i]]:[])]))
 $('spray-drops').onclick=()=>csv('drops',['id','particles','mass_pg','diameter_um','x_um','y_um','z_um','vx','vy','vz'],
  s.drops.map(d=>[d.id,d.particles,d.mass_pg,d.diameter_um,...d.xyz_um,...d.velocity]))
 paint()
}
