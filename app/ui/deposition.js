import {$,chart,num} from './common.js'

const extra=m=>m.error_J_m3?
 [['error_J_m3','Граница ошибки, Дж/м³','Дж/м³'],['se_J_m3','Стандартная ошибка, Дж/м³','Дж/м³']]:
 m.nonlinear_pct?[['nonlinear_pct','Доля двухфотонного поглощения, %','%'],['peak_K','Пиковая температура, К','К'],
 ['liquid_pct','Максимальная доля расплава, %','%'],['regrown_pct','Кристаллизовавшаяся доля остатка, %','%'],
 ['remaining_pct','Оставшаяся масса, %','%'],['final_liquid_pct','Остаток расплава, %','%'],
 ...(m.tension_MPa?[['tension_MPa','Пиковое растяжение, МПа','МПа']]:[]),
 ...(m.speed_m_s?[['speed_m_s','Максимальная скорость расплава, м/с','м/с'],['radial_m_s','При пике · скорость по r, м/с','м/с'],
 ['axial_m_s','При пике · скорость по z, м/с','м/с'],['pressure_MPa','Максимум |p| расплава, МПа','МПа']]:[])]:[]
const fmt=x=>x!==0&&(Math.abs(x)<.001||Math.abs(x)>=1e5)?x.toExponential(3):num(x,6)
export function fieldSummary({map,heat:h}){
 if(!map)return ''
 const two=h?.model==='two'
 const stats=!h?'':`<div class="ls-stats">${two?
  `Электроны <strong>${fmt(h.electron_peak_K)} К</strong> при ${fmt(h.electron_time_ns*1000)} пс · Решётка <strong>${fmt(h.lattice_peak_K)} К</strong> при ${fmt(h.lattice_time_ns*1000)} пс<br>Задержка пиков ${fmt(h.lag_ns*1000)} пс`:
  `Температура <strong>${fmt(h.peak_K)} К</strong> при ${fmt(h.time_ns)} нс`}
  <br>В образце ${fmt(h.retained_uJ)} мкДж · отведено ${fmt(h.removed_uJ)} мкДж · невязка ${fmt(h.energy_error*100)} %</div>`
 return `<h3>${h?'Поглощение и нагрев':'Пространственная карта'}</h3>${stats}
 ${map.nonlinear_pct?'<small>Координаты до обработки. Поглощение отнесено к исходному объёму ячейки.</small>':
 `<p>На карте ${fmt(map.inside_uJ)} мкДж · за пределами ${fmt(map.outside_uJ)} мкДж · радиус пучка ${fmt(map.beam_radius_um)} мкм</p>`}
 <div class="pair">
 <label>Поле<select id="ls-field"><option>Поглощённая энергия, Дж/м³</option>
 ${extra(map).map(v=>'<option>'+v[1]+'</option>').join('')}
 ${two?'<option>Te в момент пика электронов, К</option><option>Tl в момент пика решётки, К</option>':''}</select></label>
 <label>Цветовая шкала<select id="ls-scale"><option>Линейная</option><option>Логарифмическая от минимума</option></select></label>
 </div>
 <canvas id="ls-map" width="1400" height="550" aria-label="Распределение по радиусу и глубине"></canvas>
 <div id="ls-point" class="ls-stats"></div>
 ${h?`<h3>Температура во времени, К</h3><div id="ls-history"></div><div id="ls-probe"></div>`:''}`
}

const stops=[[17,25,65],[36,80,147],[10,155,170],[99,203,141],[249,223,86],[253,118,58],[167,22,58]]
function colour(v){
 const x=Math.min(stops.length-1.000001,Math.max(0,v)*(stops.length-1)), i=Math.floor(x)
 return 'rgb('+stops[i].map((c,j)=>Math.round(c+(stops[i+1][j]-c)*(x-i))).join(',')+')'
}

export function renderFields({map:m,heat:h}){
 if(!m)return
 const canvas=$('ls-map'), c=canvas.getContext('2d'), z=m.z_nm
 const left=88, top=37, w=514, height=192
 const Y=v=>top+v/z.at(-1)*height
 function paint(){
  const k=$('ls-field').selectedIndex, log=$('ls-scale').selectedIndex
  const field=extra(m)[k-1]
  const values=field?m[field[0]]:k?h.peak_fields_K[k-1]:m.density_J_m3, r=k&&!field?h.r_um:m.r_um
  const unit=field?field[2]:k?'К':'Дж/м³', X=v=>left+v/r.at(-1)*w
  let low=Infinity,high=-Infinity,best=[0,0]
  values.forEach((a,i)=>a.forEach((v,j)=>{
   low=Math.min(low,v)
   if(v>high){high=v;best=[i,j]}
  }))
  const range=high-low||1
  const scale=v=>log?Math.log1p(9999*v)/Math.log(10000):v
  const inv=v=>log?Math.expm1(Math.log(10000)*v)/9999:v
  c.setTransform(2,0,0,2,0,0)
  c.clearRect(0,0,700,275)
  c.font='11px Segoe UI, sans-serif'
  values.forEach((a,i)=>a.forEach((v,j)=>{
   c.fillStyle=colour(scale((v-low)/range))
   c.fillRect(X(r[i]),Y(z[j]),X(r[i+1])-X(r[i])+.35,Y(z[j+1])-Y(z[j])+.35)
  }))
  c.fillStyle='#ffffff99'
  for(let j=m.cells_per_layer;j<z.length-1;j+=m.cells_per_layer)c.fillRect(left,Y(z[j]),w,1)
  for(let i=0;i<height;i++){
   c.fillStyle=colour(1-i/(height-1))
   c.fillRect(616,top+i,12,1)
  }
  c.fillStyle='#34506b'
  c.fillText('Глубина z, нм',8,21)
  c.fillText(unit,615,21)
  for(let i=0;i<=4;i++){
   const f=i/4
   c.textAlign='right';c.fillText(fmt(f*z.at(-1)),left-8,top+height*f+4,74)
   c.textAlign='left';c.fillText(fmt(low+(high-low)*inv(1-f)),633,top+height*f+4,65)
  }
  c.textAlign='center'
  for(let i=0;i<=6;i++)c.fillText(fmt(r.at(-1)*i/6),left+w*i/6,247,73)
  c.fillText('Радиус r, мкм',left+w/2,267)
  c.textAlign='left'
  function show(i,j){
   $('ls-point').textContent=`Слой ${1+Math.floor(j/m.cells_per_layer)} · r ${fmt(r[i])}–${fmt(r[i+1])} мкм · z ${fmt(z[j])}–${fmt(z[j+1])} нм · ${fmt(values[i][j])} ${unit}`+
    (!k&&m.counts?' · поглощений '+m.counts[i][j]:'')
  }
  show(...best)
  canvas.onpointermove=e=>{
   const x=(e.offsetX*700/canvas.clientWidth-left)/w,y=(e.offsetY*275/canvas.clientHeight-top)/height
   if(x<0||y<0||x>=1||y>=1)return
   const i=r.findIndex(v=>v>x*r.at(-1)),j=z.findIndex(v=>v>y*z.at(-1))
   if(i>0&&j>0)show(i-1,j-1)
  }
 }
 $('ls-field').onchange=$('ls-scale').onchange=paint
 paint()
 if(h){
  const two=h.model==='two', labels=two?['Максимум Te','Максимум Tl']:['Поверхность','Максимум']
  const rows=two?h.history.map(([t,a,b])=>[1000*t,a,b]):h.history
  const unit=two?'пс':'нс'
  chart($('ls-history'),rows,labels,false,([t,a,b])=>{
   $('ls-probe').textContent=`${fmt(t)} ${unit} · ${labels[0]} ${fmt(a)} К · ${labels[1]} ${fmt(b)} К`
  },unit)
 }
}
