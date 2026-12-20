import {seriesInput,readSeries,seriesPlots,seriesMaps} from './pulsefilm.js'
import {$,csv,esc} from './common.js'

const params=[
 ['viscosity','Вязкость среды, Па·с',1.8e-5,1e-8,1],['slip','Поправка скольжения',1,1,1e4],
 ['collision','Вероятность слияния',1,0,1],['Ex','Eₓ, В/м',0,-1e9,1e9],
 ['Ey','Eᵧ, В/м',0,-1e9,1e9],['Ez','E𝓏, В/м',0,-1e9,1e9],['Bz','B𝓏, Тл',0,-100,100]
]
export function advanced(cfg,val,layers){
 const w=cfg.wave3d,n=cfg.nano,g=cfg.grains
 const check=(key,label,on)=>`<label class="ls-effect"><input type="checkbox" id="ap-${key}" ${on?'checked':''}>${label}</label>`
 return `<div id="ap-wave-choice">${check('wave3d','Фотоакустика 3D · отражения между слоями',w)}
 <fieldset id="ap-wave-fields"><p>Продольные волны. Импеданс слоя определяется плотностью и скоростью. По бокам периодические границы. Приёмник над центром.</p>
 <div class="ls-params">${layers.map((_,i)=>val('wave-v'+i,'Слой '+(i+1)+' · скорость, м/с',w?.speeds?.[i]??5000,100,30000)).join('')}
 ${val('rear-Z','Тыльная нагрузка, МРэйл',w?.rear??1.5,0,500)}
 ${check('shear','Упругость · поперечные волны',cfg.shear)}
 <fieldset id="ap-shear-fields">${layers.map((_,i)=>val('wave-s'+i,'Слой '+(i+1)+' · S, м/с',cfg.shear?.[i]??2600,1,26000)).join('')}</fieldset>
 ${val('echo-time','После нагрева, нс',w?.echo_ns??10,0,1000)}</div></fieldset></div>
 <div id="ap-particle-choice">${check('nano','Конденсация в ячейках AMR и перенос частиц',n)}
 <fieldset id="ap-nano-fields"><p>Включите ниже адаптивную сетку и локальное AMR. Осадок на нижней границе и осадок из вышедшего пара показаны отдельно. Время роста в предыдущем разделе относится к вышедшему пару.</p>
 ${seriesInput(cfg,val,check)}
 ${check('charge','Зарядка частиц в плазме и дрейф в полях',n?.charge??true)}
 <div class="ls-params">${params.map(([key,label,x,lo,hi])=>val('nano-'+key,label,n?.[key]??x,lo,hi)).join('')}</div></fieldset>
 ${check('grains','Рассеяние Ми и геометрия покрытия',g)}
 <fieldset id="ap-grain-fields"><p>Расчёт Ми и MEEP. При локальной конденсации берётся ячейка с наибольшей массой осадка. Иначе используется распределение осадка из вышедшего пара. Периодический участок содержит от 1 до 256 сфер.</p>
 ${val('patch-length','Период участка, нм',g?.pitch??24,4,2000)}
 ${check('fdtd','Передать сферы в MEEP · 3D FDTD на CPU',g?.fdtd)}
 <div id="ap-meep-fields" class="ls-params">${val('patch-wave','Длина волны, нм',g?.wave??500,350,1000)}
 ${val('patch-dx','Шаг MEEP, нм',g?.dx??2,.25,30)}</div></fieldset></div>`
}

export function toggleAdvanced(){
 for(const [id,on] of [['wave-choice','acoustic'],['shear-fields','shear'],['series-fields','series'],['particle-choice','aerosol'],['wave-fields','wave3d'],
                       ['nano-fields','nano'],['grain-fields','grains'],['meep-fields','fdtd']]){
  const el=$('ap-'+id)
  el.hidden=!$('ap-'+on).checked
  el.querySelectorAll('input').forEach(input=>input.disabled=!!input.closest('[id^=ap-][hidden]'))
 }
}

export function readAdvanced(c,read){
 if(c.acoustic&&$('ap-wave3d').checked)c.wave3d={
  speeds:Array.from($('ap-wave-fields').querySelectorAll('[id^=ls-wave-v]'),el=>el.valueAsNumber),
  rear:read('rear-Z'),echo_ns:read('echo-time')}
 if(c.wave3d&&$('ap-shear').checked)c.shear=Array.from($('ap-shear-fields').querySelectorAll('input'),el=>el.valueAsNumber)
 if(!c.aerosol)return
 if($('ap-nano').checked){
  if(!$('ls-spatial').checked||!$('ls-angular').checked)throw Error('Включите адаптивную сетку и локальное AMR для транспорта частиц.')
  c.nano={charge:$('ap-charge').checked,...Object.fromEntries(params.map(([k])=>[k,read('nano-'+k)]))}
 }
 readSeries(c,read)
 if($('ap-grains').checked)c.grains={pitch:read('patch-length'),fdtd:$('ap-fdtd').checked,
   dx:read('patch-dx'),wave:read('patch-wave')}
}

export function charts(data){
 const {wave3d:w,cloud:n,grains:g}=data
 const list=[]
 if(w)list.push(['3D · давление в центре','нс',['Па'],'echo',['time_ns','pressure_Pa'],w.wave],
  ['3D · спектр мощности','МГц',['S/Smax'],'echo-spectrum',['MHz','normalized_power'],w.spectrum])
 if(n)list.push(['AMR · конденсат','нс',['Взвесь, пг','Осадок, пг','Выход, пг'],'cloud',
  ['time_ns','condensed_pg','suspended_pg','deposit_pg','escaped_pg','mergers','charge_e'],n.history,[0,2,3,4]],
  ['AMR · заряд взвеси','нс',['Элементарных зарядов'],'charge',['time_ns','charge_e'],n.history.map(r=>[r[0],r[6]])])
 if(g)list.push(['Ми · средние сечения','нм',['Экстинкция, нм²','Рассеяние, нм²','Поглощение, нм²'],
  'mie',['lambda_nm','ext_nm2','sca_nm2','abs_nm2'],g.mie])
 return seriesPlots(data).concat(list)
}

export function summary({wave3d:w,cloud:n,grains:g},cards){
 const f=g?.fdtd
 return (w?cards([['3D · пик |p|',w.peak_Pa,'Па'],['Шагов волны',w.steps,'']]):'')+
  (n?`<h3>Частицы внутри AMR</h3>${cards([['Конденсат',n.condensed_pg,'пг'],['Осадок',n.deposited_pg,'пг'],
    ['Слияния',n.collisions,''],['Возврат тепла',n.latent_J*1e9,'нДж']])}
   <p>Невязка массы ${n.mass_error.toExponential(2)} · шагов быстрого переноса ${n.limited}</p>`:'')+
  (g?`<h3>Участок покрытия · ${g.spheres.length} сфер</h3><p>${g.pixel?'Ячейка (x, y) = '+esc(g.pixel.join(', ')):'Вышедший пар'} · период ${g.pitch_nm} нм</p>`:'')+
  (f?`<p>MEEP · ${f.wavelength} нм · шаг ${f.dx_nm.toPrecision(4)} нм</p>`+cards(['R','T','A'].map(k=>[k,100*f[k],'%'])):'')+
  (w||n||g?.spheres.length?`<div class="row"><select id="ap-map-choice" aria-label="Пространственный результат"></select>
    <button type="button" id="ap-map-csv">Карта CSV</button></div>
    <canvas id="ap-map" width="560" height="560" style="display:block;width:min(100%,340px);margin:10px auto"></canvas>
    <p id="ap-scale"></p>`:'')
}

export function maps(data){
 const {wave3d:w,cloud:n,grains:g}=data
 const menu=$('ap-map-choice')
 if(!menu)return
 const sets=seriesMaps(data)
 if(n)sets.push(['Толщина осадка AMR','нм',n.surface,6,['ix','iy','mass_pg','count','charge_e','diameter_nm','height_nm']])
 if(w){
  const rows=w.peak.flatMap((line,y)=>line.map((p,x)=>[x,y,Math.max(...p)]))
  sets.push(['3D · максимум |p| по глубине','Па',rows,2,['ix','iy','peak_Pa']])
 }
 if(g?.spheres.length)sets.push(['Сферы на подложке · вид сверху','нм',g.spheres,-1,['x_nm','y_nm','z_nm','radius_nm']])
 for(const [label] of sets)menu.add(new Option(label))
 menu.onchange=()=>{
  const [label,unit,rows,col,head,pixel]=sets[menu.selectedIndex]
  const ctx=$('ap-map').getContext('2d'),size=560
  ctx.fillStyle='#0b2038';ctx.fillRect(0,0,size,size)
  if(col>=0){
   const step=size/Math.sqrt(rows.length),max=Math.max(...rows.map(row=>row[col]))
   for(const row of rows){
    const t=max?row[col]/max:0
    ctx.fillStyle='hsl('+(213-183*t)+' 84% '+(14+49*t)+'%)'
    ctx.fillRect(row[0]*step,(Math.sqrt(rows.length)-1-row[1])*step,Math.ceil(step),Math.ceil(step))
   }
   $('ap-scale').textContent='От 0 до '+max.toPrecision(4)+' '+unit+' · шаг '+(pixel??(col===6?n.step_um:w.dx_nm/1000)).toPrecision(4)+' мкм'
  }else{
   const scale=size/g.pitch_nm
   for(const [x,y,z,r] of [...rows].sort((a,b)=>a[2]-b[2])){
    for(const i of [-1,0,1])for(const j of [-1,0,1]){
     const a=size*(.5+i)+scale*x,b=size*(.5+j)-scale*y
     const color=ctx.createRadialGradient(a-.3*r*scale,b-.3*r*scale,0,a,b,r*scale)
     color.addColorStop(0,'#f8fcff');color.addColorStop(1,'#3782ad')
     ctx.fillStyle=color;ctx.beginPath();ctx.arc(a,b,r*scale,0,2*Math.PI);ctx.fill()
    }
   }
   $('ap-scale').textContent='Периодическая ячейка · '+g.pitch_nm+' × '+g.pitch_nm+' нм'
  }
  $('ap-map-csv').onclick=()=>csv('map-'+menu.selectedIndex,head,rows)
 }
 menu.onchange()
}
