import {$,num,table,csv} from './common.js'

const names=['Плотность, кг/м³','Электроны, м⁻³','Электронная температура, К','Тяжёлые частицы, К','Средний заряд','Давление, МПа','Скорость x, м/с','Скорость y, м/с','Скорость z, м/с']
const fmt=x=>Math.abs(x)>1e4||Math.abs(x)<.01&&x?x.toExponential(3):num(x,4)

export function plumePanel(data){
 const {volume:v,spectrum:s}=data.plasma
 if(!v)return ''
 const max=Math.max(...s.bands.map(r=>r[6]),1e-99)
 return `<section id="plume-view">
 <h3>Факел · ${[...v.shape].reverse().join(' × ')} ячеек · ${num(data.history.at(-1)[0],4)} нс</h3>
 <div class="row"><select id="pl-field" aria-label="Поле плазмы">${names.map(n=>'<option>'+n+'</option>').join('')}</select>
 <select id="pl-plane" aria-label="Плоскость"><option>x, z</option><option>y, z</option><option>x, y</option></select>
 <button type="button" style="flex:none" id="pl-csv">Объём CSV</button></div>
 <canvas id="pl-map" width="1440" height="680" style="width:100%;margin-top:10px;border-radius:8px;cursor:crosshair" aria-label="Поле плазмы на выбранном сечении"></canvas>
 <div class="row"><span style="flex:none;min-width:100px" id="pl-slice-label"></span><input type="range" id="pl-slice" aria-label="Сечение"></div>
 <div id="pl-inspect" class="ls-stats"></div>
 <small>Сечение последнего кадра. Стрелки показывают проекцию скорости. Координаты в мкм от центра поверхности. Наведите указатель на ячейку для просмотра значений.</small>
 <p>В газе ${fmt(v.remaining_pg)} пг · ушло ${fmt(v.escaped_pg)} пг · ${v.steps} шагов переноса · невязка массы ${fmt(100*v.mass_error)} %</p>
 <h3>Тепловое излучение за опыт · пДж</h3>
 ${table(['Полоса, нм','От тела','К телу','В газе, нетто','Наружу'],s.bands.map((r,i)=>[
  (s.bands[i-1]?.[0]||0)+' – '+(r[0]||'∞'),...r.slice(3,6).map(x=>fmt(x*1e6)),
  fmt(r[6]*1e6)]))}
 <div style="display:grid;gap:6px;margin:12px 0">${s.bands.map((r,i)=>`<div style="display:grid;grid-template-columns:120px 1fr 100px;align-items:center;gap:8px">
 <span>${s.bands[i-1]?.[0]||0} – ${r[0]||'∞'} нм</span>
 <div style="background:#dfeaf2;border-radius:5px"><div style="background:#047b92;height:9px;border-radius:5px;width:${100*r[6]/max}%"></div></div>
 <span>${fmt(1e6*r[6])} пДж</span></div>`).join('')}</div>
 <small>Длина полоски показывает энергию, ушедшую наружу. Отрицательный обмен означает охлаждение газа.</small>
 <div class="row"><button type="button" id="pl-spectrum">Спектр CSV</button>
 <span>Вязкий нагрев · ${fmt(-data.budget_uJ.viscous_input*1e6)} пДж</span></div></section>`
}

export function showPlume({volume:v,spectrum:s}){
 if(!v)return
 const canvas=$('pl-map'),ctx=canvas.getContext('2d'),plane=$('pl-plane'),field=$('pl-field'),slice=$('pl-slice')
 const [nx,ny,nz]=[...v.shape].reverse(),dims=[nx,ny,nz],spacing=v.spacing_um
 const coord=(j,i)=>(i+.5-(j===2?0:dims[j]/2))*spacing[j]
 const at=p=>v.fields[p[0]+nx*(p[1]+ny*p[2])]
 function paint(){
  const [a,b,c]=[[0,2,1],[1,2,0],[0,1,2]][plane.selectedIndex]
  const w=dims[a],h=dims[b],k=field.selectedIndex
  const scale=Math.min(540/(w*spacing[a]),245/(h*spacing[b]))
  const dx=spacing[a]*scale,dy=spacing[b]*scale,left=325-w*dx/2,base=165+h*dy/2
  const point=(i,j)=>{const p=[];p[a]=i;p[b]=j;p[c]=+slice.value;return p}
  const high=Math.max(1e-99,...v.fields.map(row=>Math.abs(row[k])))
  const vmax=Math.max(1e-99,...v.fields.map(row=>Math.hypot(row[6+a],row[6+b])))
  const color=t=>k>=6?'hsl('+(t>0?18:207)+' 85% '+(96-53*Math.abs(t))+'%)':
   'hsl('+(230-205*t)+' 84% '+(14+45*t)+'%)'
  ctx.setTransform(2,0,0,2,0,0)
  ctx.fillStyle='#0a1b32';ctx.fillRect(0,0,720,340)
  ctx.font='13px Segoe UI, sans-serif';ctx.fillStyle='#fff'
  ctx.fillText(names[k],16,23)
  $('pl-slice-label').textContent='xyz'[c]+' = '+num(coord(c,+slice.value),3)+' мкм'
  ctx.fillText('xyz'[a]+' · '+num(-w*spacing[a]/2,2)+' … '+num(w*spacing[a]/2,2)+' мкм',left,base+25)
  ctx.fillText('xyz'[b],left-34,base-h*dy-6)
  ctx.fillText(num(h*spacing[b]*(b===2?1:.5),2),left-38,base-h*dy+12)
  ctx.fillText(num(b===2?0:-h*spacing[b]/2,2),left-38,base)
  for(let i=0;i<w;i++)for(let j=0;j<h;j++){
   const row=at(point(i,j)),x=left+dx*i,y=base-dy*(j+1)
   ctx.fillStyle=color(row[k]/high);ctx.fillRect(x,y,dx+.1,dy+.1)
   const ax=row[6+a]/vmax,ay=-row[6+b]/vmax
   if(Math.hypot(ax,ay)<.02||Math.min(dx,dy)<5)continue
   const length=.43*Math.min(dx,dy)*Math.hypot(ax,ay)
   ctx.save();ctx.translate(x+dx/2,y+dy/2);ctx.rotate(Math.atan2(ay,ax))
   ctx.strokeStyle=k>=6?'#10223d':'#fff';ctx.beginPath();ctx.moveTo(-length*.5,0);ctx.lineTo(length,0)
   ctx.lineTo(length-2.8,-2.1);ctx.moveTo(length,0);ctx.lineTo(length-2.8,2.1);ctx.stroke();ctx.restore()
  }
  for(let i=0;i<200;i++){ctx.fillStyle=color(1-(k>=6?2:1)*i/199);ctx.fillRect(626,70+i,14,1)}
  ctx.fillStyle='#fff'
  const maximum=high===1e-99?0:high
  ctx.fillText(fmt(maximum),616,59);ctx.fillText(k>=6?fmt(-maximum):'0',616,289)
  function inspect(i,j){
   if(i<0||j<0||i>=w||j>=h)return
   const p=point(i,j),row=at(p)
   $('pl-inspect').textContent='(x, y, z) = ('+p.map((x,l)=>num(coord(l,x),3)).join(' · ')+') мкм   |   '+names[k]+' = '+fmt(row[k])+'   |   |v| = '+fmt(Math.hypot(...row.slice(6)))+' м/с'
  }
  inspect(w>>1,h>>1)
  canvas.onpointermove=e=>inspect(Math.floor((e.offsetX*720/canvas.clientWidth-left)/dx),Math.floor((base-e.offsetY*340/canvas.clientHeight)/dy))
 }
 plane.onchange=()=>{
  const n=[ny,nx,nz][plane.selectedIndex]
  slice.max=n-1;slice.value=n>>1;paint()
 }
 field.onchange=slice.oninput=paint
 plane.onchange()
 $('pl-csv').onclick=()=>csv('plasma-volume',['x_um','y_um','z_um','rho_kg_m3','ne_m3','Te_K','Th_K','charge','pressure_MPa','vx_m_s','vy_m_s','vz_m_s'],
  v.fields.map((r,i)=>[coord(0,i%nx),coord(1,Math.floor(i/nx)%ny),coord(2,Math.floor(i/(nx*ny))),...r]))
 $('pl-spectrum').onclick=()=>csv('spectrum',['upper_nm_zero_infinite','opacity_m2_kg','epsilon','emitted_uJ','returned_uJ','gas_net_uJ','escape_uJ'],s.bands)
}
