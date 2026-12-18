import {$,num,table,csv,chart} from './common.js'

const names=['Плотность, кг/м³','Электроны, м⁻³','Электронная температура, К','Тяжёлые частицы, К','Средний заряд','Давление, МПа','Скорость x, м/с','Скорость y, м/с','Скорость z, м/с']
const fmt=x=>Math.abs(x)>1e4||Math.abs(x)<.01&&x?x.toExponential(3):num(x,4)

export function plumePanel(data){
 const {volume:v,spectrum:s}=data.plasma
 if(!v)return ''
 const cr=data.plasma.kinetic?.excitation
 const ph=cr?.photons, bf=cr?.continuum,last=bf?.history.at(-1)
 const dense=bf?.dense, end=dense?.history.at(-1)
 const quantum=bf?.quantum, qend=quantum?.history.at(-1)
 const levels=s.lines?.filter(l=>l.transition)||[]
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
 ${v.grid?`<p>Перестроений сетки · ${v.grid.history.length}. Уход излучения в пДж по осям x, y, z · ${s.leakage_uJ.map(x=>fmt(x*1e6)).join(' / ')}. Интервалов спектра · ${s.bins}.</p>
 <button type="button" id="pl-grid-csv">Сетка CSV</button>`:''}
 ${v.grid?.amr?`<p>AMR · ${v.grid.amr.parents} базовых ячеек → <b>${v.grid.amr.leaves} активных</b> · делений ${v.grid.amr.divisions??v.grid.amr.split.length} · глубина до ${v.grid.amr.depth||1}. Направлений · ${s.angular.directions} (${s.angular.backend||'CPU'}). Рассеяние · ${fmt(s.angular.scatter)} м²/кг · g = ${s.angular.g??0}. До ${s.angular.max_hops} проходов.</p>`:''}
 ${cr?`<h3>Неравновесные уровни · CR · ${cr.backend}</h3>
 <p>Энергия возбуждения в газе · ${fmt(cr.remaining_pJ)} пДж. Случаев расхода свыше 95 % энергии электронов · ${cr.limited}. Случаев инверсии · ${cr.inverted}.</p>
 ${bf?`<h3>Рекомбинация и понижение порогов</h3>
 ${table(['Канал','Радиационная, шт.','Табличная DR, шт.','Макс. Δχ, эВ'],[0,1,2].map(z=>[(z+1)+' → '+z,fmt(last[1+z]),fmt(last[4+z]),fmt(last[9+z])]))}
 <p>Испущено до перепоглощения · RR ${fmt(last[7])} пДж · DR ${fmt(last[8])} пДж.</p>
 ${bf.excited.length?table(['Заряд','Уровень, см⁻¹','Фотоионизации, шт.'],bf.excited.map(([z,v],i)=>[z,v,fmt(last[i+12])])):''}
 <button type="button" id="pl-continuum-csv">Рекомбинация CSV</button>`:''}
 ${dense?`<h3>Плотная плазма</h3>
 <p>${dense.model==='sp'?'Стюарт — Пайетт · ':dense.model==='ek'?'Эккер — Крёлль · ':dense.model==='mek'?'Модифицированная ЭК · ':''}${dense.fermi?'Ферми — Дирак':'Классические электроны'} · максимальная температура Ферми ${fmt(end[1])} К.</p>
 ${quantum?.auto.length?'<p>Вместо табличной DR используются явные резонансы. Энергии до перепоглощения приведены отдельно по выходам.</p>':dense.adas?`<p>Захваты ADAS из +1, +2 и +3 · ${end.slice(6).map(fmt).join(' / ')} шт. Энергия возвращена газу без разделения на RR и DR.</p>`:`<p>Заселено каскадами · ${fmt(end[5])} шт. Энергия указана до перепоглощения. Сателлиты входят в DR, свободно-связанный континуум входит в RR.</p>`}
 ${table(['Тормозное, пДж','Свободно-связанное, пДж','Сателлиты табличной DR, пДж'],[end.slice(2,5).map(fmt)])}
 <button type="button" id="pl-dense-csv">Плотная плазма CSV</button>`:''}
 ${quantum?`<h3>Вырождение и автоионизация</h3>
 <p>Холодное давление · ${quantum.cold?fmt(quantum.peak_MPa)+' МПа в максимуме':'отключено'}. Энергия вырождения в конце · ${fmt(qend[2])} пДж. Блокировка Паули · ${quantum.pauli?'включена':'отключена'}.</p>
 ${quantum.auto.length?table(['q','Уровень, см⁻¹','Захват','Автоионизация','Стабилизация','Сателлит, пДж'],quantum.auto.map(([z,w],j)=>[z,w,...qend.slice(3+j*6,6+j*6).map(fmt),fmt(qend[8+j*6])])):''}
 <button type="button" id="pl-quantum-csv">Вырождение и автоионизация CSV</button>`:''}
 ${ph?`<p>Фотоионизации основных состояний из Z = 0, 1, 2 · ${ph.ionized.map(fmt).join(' / ')} шт. Энергия фотоэлектронов · ${fmt(ph.electron_pJ)} пДж. Ограничений при насыщении · ${ph.limited}.</p>
 ${table(['λ, нм','Накачка, шт.','Макс. добавка Штарка, нм'],levels.concat(quantum?.auto.length?s.lines.filter(l=>l.satellite):[]).map((l,j)=>[num(l.center_nm,6),fmt(ph.pumped[j]),l.satellite?'—':fmt(ph.stark_nm[j])]))}
 <button type="button" id="pl-photo-csv">Фото CSV</button>`:''}
 <div class="row"><select id="pl-cr-level" aria-label="История возбуждения"><option>Энергия возбуждения, пДж</option>${cr.levels.map(([z,e])=>'<option>Заряд '+z+' · '+e+' см⁻¹, шт.</option>').join('')}</select>
 <button type="button" id="pl-cr-csv" style="flex:none">Кинетика CSV</button></div>
 <div id="pl-cr-chart" style="height:180px"></div><div id="pl-cr-value" class="ls-stats"></div>`:''}
 ${levels.length?`<h3>Атомные переходы · до перепоглощения</h3>
 ${table(['λ, нм','Нижний, шт.','Верхний, шт.','Пик, Вт','Энергия, пДж'],levels.map(l=>[num(l.center_nm,6),...[l.lower_count,l.upper_count,l.peak_W,l.spontaneous_pJ].map(fmt)]))}
 <small>Числа частиц на последнем шаге обмена. Пик спонтанной мощности до перепоглощения. Спектр ниже учитывает поглощение и рассеяние.</small>
 <button type="button" id="pl-atom-csv">Уровни CSV</button>`:''}
 ${s.lines?.length?`<h3>Линии · энергия за опыт, пДж/нм</h3>
 <div class="row"><select id="pl-line" aria-label="Линия">${s.lines.map(l=>'<option>'+num(l.center_nm,6)+' нм · заряд '+l.charge+(l.satellite?' · сателлит':'')+'</option>').join('')}</select>
 <select id="pl-channel" aria-label="Поток"><option>Наружу</option><option>К телу</option><option>От тела</option><option>В газе, нетто</option></select>
 <button type="button" id="pl-lines-csv" style="flex:none">Линии CSV</button></div>
 <div id="pl-line-chart" style="height:230px"></div><div class="ls-stats" id="pl-value"></div>
 <small>Показана спектральная плотность вместе с фоном. Отрицательный обмен означает охлаждение газа. Наведите указатель для чтения значений.</small>`:''}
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

export function showPlume({volume:v,spectrum:s,kinetic}){
 if(!v)return
 const canvas=$('pl-map'),ctx=canvas.getContext('2d'),plane=$('pl-plane'),field=$('pl-field'),slice=$('pl-slice')
 const cr=kinetic?.excitation
 if(cr){
  const bf=cr.continuum
  if(bf?.quantum)$('pl-quantum-csv').onclick=()=>csv('quantum',['time_ns','cold_max_MPa','cold_pJ',...bf.quantum.auto.flatMap(([z,w],i)=>['DC','AI','stabilized','excited','deexcited','satellite_pJ'].map(label=>label+'_'+(i+1)+'_Z'+z+'_'+w))],bf.quantum.history)
  if(bf?.dense)$('pl-dense-csv').onclick=()=>csv('dense',['time_ns','peak_TF_K','free_free_pJ','free_bound_pJ','satellites_pJ','cascade_count','ACD_1','ACD_2','ACD_3'],bf.dense.history)
  if(bf)$('pl-continuum-csv').onclick=()=>csv('continuum',['time_ns','RR_1','RR_2','RR_3','DR_1','DR_2','DR_3','RR_pJ','DR_pJ','peak_IPD_0_eV','peak_IPD_1_eV','peak_IPD_2_eV',...bf.excited.map(([z,v])=>'photo_Z'+z+'_'+v+'_cm_inv')],bf.history)
  const ph=cr.photons
  if(ph)$('pl-photo-csv').onclick=()=>csv('photons',['time_ns','photoelectron_pJ','ionized_Z0','ionized_Z1','ionized_Z2',...ph.pumped.map((_,i)=>'pumped_'+(i+1)),...ph.stark_nm.map((_,i)=>'peak_stark_nm_'+(i+1))],ph.history)
  const level=$('pl-cr-level')
  level.onchange=()=>{
   const i=level.selectedIndex+1
   chart($('pl-cr-chart'),cr.history.map(r=>[r[0],r[i]]),[i===1?'пДж':'шт.'],false,r=>{
    $('pl-cr-value').textContent=num(r[0],6)+' нс · '+fmt(r[1])+(i===1?' пДж':' шт.')
   },'нс')
  }
  level.onchange()
  $('pl-cr-csv').onclick=()=>csv('excitation',['time_ns','excitation_pJ',...cr.levels.map(([z,e])=>'count_Z'+z+'_'+e+'_cm_inv')],cr.history)
 }
 const amr=v.grid?.amr, factor=amr?2**(amr.depth||1):1
 const dims=[...v.shape].reverse().map(n=>n*factor),[nx,ny,nz]=dims,spacing=v.spacing_um.map(x=>x/factor)
 const cells=[], lookup=new Int32Array(nx*ny*nz)
 if(amr?.cells){
  for(const [x,y,z,step] of amr.cells){
   for(let k=0;k<step;k++)for(let j=0;j<step;j++)for(let i=0;i<step;i++)
    lookup[x+i+nx*(y+j+ny*(z+k))]=cells.length
   cells.push({start:[x,y,z],step})
  }
 }else if(amr){
  const split=new Set(amr.split)
  for(let parent=0;parent<amr.parents;parent++){
   const x=2*(parent%(nx/2)),y=2*(Math.floor(parent/(nx/2))%(ny/2)),z=2*Math.floor(parent/(nx*ny/4))
   const step=split.has(parent)?1:2
   for(let dz=0;dz<2;dz+=step)for(let dy=0;dy<2;dy+=step)for(let dx=0;dx<2;dx+=step){
    const start=[x+dx,y+dy,z+dz]
    for(let k=0;k<step;k++)for(let j=0;j<step;j++)for(let i=0;i<step;i++)
     lookup[start[0]+i+nx*(start[1]+j+ny*(start[2]+k))]=cells.length
    cells.push({start,step})
   }
  }
 }
 if($('pl-atom-csv'))$('pl-atom-csv').onclick=()=>csv('levels',['wavelength_nm','lower_cm_inv','upper_cm_inv','g_l','g_u','A_s_inv','charge','fwhm_nm','lower_count','upper_count','peak_W','spontaneous_pJ'],
  s.lines.filter(l=>l.transition).map(l=>[l.center_nm,...l.transition,l.lower_count,l.upper_count,l.peak_W,l.spontaneous_pJ]))
 const edges=v.grid?.edges_um||dims.map((n,j)=>Array.from({length:n+1},(_,i)=>(i-(j===2?0:n/2))*spacing[j]))
 const coord=(j,i)=>(edges[j][i]+edges[j][i+1])/2
 if(v.grid)$('pl-grid-csv').onclick=()=>csv('grid',['active_step','min_dx_um','min_dy_um','min_dz_um',...(amr?['split','leaves']:[])],v.grid.history)
 if(s.lines?.length){
  const select=$('pl-line'),channel=$('pl-channel')
  select.onchange=channel.onchange=()=>{
   const l=s.lines[select.selectedIndex],col=[5,3,2,4][channel.selectedIndex]
   const rows=l.samples.map(r=>[r[0],r[col]])
   chart($('pl-line-chart'),rows,['Плотность'],false,r=>{
    $('pl-value').textContent=num(r[0],7)+' нм · '+fmt(r[1])+' пДж/нм'
   },'нм')
  }
  select.onchange()
  $('pl-lines-csv').onclick=()=>csv('lines',['center_nm','charge','wavelength_nm','bin_nm','emitted_pJ_nm','returned_pJ_nm','gas_net_pJ_nm','escape_pJ_nm'],
   s.lines.flatMap(l=>l.samples.map(row=>[l.center_nm,l.charge,...row])))
 }
 const indexOf=p=>{const i=p[0]+nx*(p[1]+ny*p[2]);return amr?lookup[i]:i}
 const at=p=>v.fields[indexOf(p)]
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
   const leaf=cells[indexOf(point(i,j))],step=leaf?.step||1
   if(leaf&&(leaf.start[a]!==i||leaf.start[b]!==j))continue
   const x=left+scale*(edges[a][i]-edges[a][0]),y=base-scale*(edges[b][j+step]-edges[b][0])
   const dx=scale*(edges[a][i+step]-edges[a][i]),dy=scale*(edges[b][j+step]-edges[b][j])
   const row=at(point(i,j))
   ctx.fillStyle=color(row[k]/high);ctx.fillRect(x,y,dx+.1,dy+.1)
   if(v.grid){ctx.strokeStyle='#e7f5ff40';ctx.lineWidth=.5;ctx.strokeRect(x,y,dx,dy);ctx.lineWidth=1}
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
   const p=point(i,j),row=at(p),leaf=cells[indexOf(p)]
   if(leaf)leaf.start.forEach((x,k)=>p[k]=x+(leaf.step-1)/2)
   $('pl-inspect').textContent='(x, y, z) = ('+p.map((x,l)=>num(amr?edges[l][0]+(x+.5)*spacing[l]:coord(l,x),3)).join(' · ')+') мкм   |   '+names[k]+' = '+fmt(row[k])+'   |   |v| = '+fmt(Math.hypot(...row.slice(6)))+' м/с'
  }
  inspect(w>>1,h>>1)
  const find=(j,x)=>edges[j].findIndex(edge=>edge>edges[j][0]+x/scale)-1
  canvas.onpointermove=e=>inspect(find(a,e.offsetX*720/canvas.clientWidth-left),find(b,base-e.offsetY*340/canvas.clientHeight))
 }
 plane.onchange=()=>{
  const n=[ny,nx,nz][plane.selectedIndex]
  slice.max=n-1;slice.value=n>>1;paint()
 }
 field.onchange=slice.oninput=paint
 plane.onchange()
 $('pl-csv').onclick=()=>csv('plasma-volume',['x_um','y_um','z_um','rho_kg_m3','ne_m3','Te_K','Th_K','charge','pressure_MPa','vx_m_s','vy_m_s','vz_m_s',...(v.grid?['dx_um','dy_um','dz_um']:[])],
  v.fields.map((r,i)=>{
   if(amr){
    const {start,step}=cells[i]
    return [...start.map((x,j)=>edges[j][0]+(x+step/2)*spacing[j]),...r,...spacing.map(d=>d*step)]
   }
   const index=[i%nx,Math.floor(i/nx)%ny,Math.floor(i/(nx*ny))]
   return [...index.map((x,j)=>coord(j,x)),...r,...(v.grid?index.map((x,j)=>edges[j][x+1]-edges[j][x]):[])]
  }))
 $('pl-spectrum').onclick=()=>csv('spectrum',['upper_nm_zero_infinite','opacity_m2_kg','epsilon','emitted_uJ','returned_uJ','gas_net_uJ','escape_uJ'],s.bands)
}
