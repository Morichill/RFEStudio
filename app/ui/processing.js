import * as after from './afterpulse.js'
import {importer,denseInputs} from './atomicImport.js'
import {$,esc,num,chart,legend,csv,table} from './common.js'
import {plumePanel,showPlume} from './plume.js'
import {sprayPanel,showSpray} from './spray.js'
import {fieldSummary,renderFields} from './deposition.js'

const fmt=v=>Math.abs(v)>0&&(Math.abs(v)<.001||Math.abs(v)>=1e5)?v.toExponential(3):num(v,4)
const fields=[
 ['rho','Плотность, кг/м³',2000,1,1e6],['cp','Теплоёмкость, Дж/(кг·К)',1000,1,1e7],
 ['ks','κ твёрдой фазы, Вт/(м·К)',6,0,1e6],['kl','κ расплава, Вт/(м·К)',4,0,1e6],
 ['tm','Плавление, К',1200,.01,1e5],['tb','Кипение, К',2400,.01,1e6],
 ['fusion','Теплота плавления, Дж/кг',4e5,1,1e10],['vapor','Теплота испарения, Дж/кг',3e6,1,1e11],
 ['crystal_ns','Время кристаллизации, нс',5,1e-6,1e12],
 ['beta','Двухфотонное β, м/Вт',1e-8,0,1],['sigma','Сечение носителей, м²',1e-22,0,1e-8],
 ['isat','Насыщение, Вт/м² · 0 выкл.',1e14,0,1e35],['carrier_ns','Жизнь носителей, нс',1,1e-6,1e12],
 ['stored','Доля энергии пар, 0–1',.25,0,1],['dn','dn/dT, К⁻¹',1e-4,-1,1],['dk','dk/dT, К⁻¹',1e-5,-1,1]
]
const mechanisms={
 flow:['Гидродинамика расплава','Вязкость и поверхностные свойства общие для подвижной фазы.',[
  ['eta','Вязкость, Па·с',.005,1e-7,1e6],['gamma','Поверхностное натяжение, Н/м',.5,0,100],
  ['slope','dγ/dT, Н/(м·К)',-.0002,-.1,.1]]],
 spall:['Механический откол','Первый разрыв в твёрдой фазе. Прочность контакта относится к границе с предыдущим слоем.',[
  ['sound','Скорость звука, м/с',5000,1,1e5],['gruneisen','Параметр Грюнайзена',1,0,20],
  ['strength_MPa','Прочность на откол, МПа',500,1e-6,1e6]]],
 plasma:['Плазменное экранирование','В динамическом режиме ослабление относится к нейтральной части факела.',[
  ['opacity','Ослабление, м²/кг',2000,0,1e10],['lifetime_ns','Время рассеяния, нс',5,1e-6,1e12]]]
}
const advanced={
 flow:['ns','Тонкая плёнка','Навье — Стокс · r, z',[
  ['recoil','Скорость отдачи, м/с',0,0,1e5]]],
 plasma:['lte','Эффективное ослабление','Динамика факела · Саха и Друде',[
  ['mass_u','Масса атома, а. е. м.',28,1,500],['ion_eV','Ионизация, эВ',8,.1,100],
  ['collision_Hz','Частота столкновений, с⁻¹',1e14,1e6,1e18],['length_nm','Начальная высота, нм',500,.1,1e7],
  ['heat_fraction','Доля энергии пара в факеле',.1,0,1]]]
}
const extensions={
 flow:['sph','3D · SPH и турбулентность LES',[
  ['spacing_nm','Шаг частиц, нм',800,.01,1e6],['sph_sound','Скорость звука SPH, м/с',3800,10,1e5],
  ['span_ns','Интервал 3D, нс',12,1e-6,1e6],['cs','Коэффициент Смагоринского · 0 выкл.',.15,0,.4],
  ['lift','Добавочная скорость вверх, м/с',0,0,1e4],['spot_um','Радиус возмущения, мкм',3,1e-5,1e5],
  ['offset_um','Смещение по x, мкм',1.5,-1e5,1e5]],
  'Отдельный 3D-расчёт от максимума поверхностного расплава. Добавочная скорость задаёт внешний импульс. При нуле берутся только скорости из расчёта r, z.'],
 plasma:['kinetic','Неравновесная плазма · 0…+3',[
  ['second_eV','Вторая ионизация, эВ',16,.1,1000],['third_eV','Третья ионизация, эВ',32,.1,1000],
  ['impact','Коэффициент ионизации, м³/с',1e-15,0,1e-10],['recombine','Коэффициент рекомбинации, м³/с',1e-19,0,1e-10],
  ['exchange_ps','Обмен энергией, пс',100,.0001,1e9],['seed_pct','Первичная ионизация пара, %',.1,0,100]],
  'Четыре зарядовых состояния и две температуры. Коэффициенты скоростей требуют калибровки. При нулевой затравке нет электронного удара.'],
 spall:['repeat','Многократный откол',[
  ['limit','Максимум разрывов на кольцо',5,2,32],['delay_ps','Пауза между разрывами, пс',70,0,1e9]],
  'Отдельное событие при новом превышении прочности. Журнал содержит время и массу каждого фрагмента.']
}
function acousticParams(i){
 return i?[...mechanisms.spall[2],['bond_MPa','Прочность контакта, МПа',100,1e-6,1e6]]:mechanisms.spall[2]
}
function effectForm(key,layers,values,val){
 function group(params,old,suffix=''){
  return `<div class="ls-params">${params.map(([id,label,,lo,hi])=>val(id+suffix,label,old?.[id]??'',lo,hi,id==='limit'?1:'any')).join('')}</div>`
 }
 const [id,label,extra,note]=extensions[key]
 const extraPanel=`<fieldset id="ls-${id}-params">${group(extra,key==='spall'?values?.repeat:values)}<small>${note}</small></fieldset>`
 if(key==='spall'){
  const body=layers.length>1?layers.map((layer,i)=>
   `<h3>${i+1}. ${esc(layer.name)}</h3>${group(acousticParams(i),values?.layers?.[i],'-'+i)}`).join(''):group(mechanisms[key][2],values)
  return body+`<label class="ls-effect"><input id="ls-repeat" type="checkbox" ${values?.repeat?'checked':''}>${label}</label>`+extraPanel
 }
 const [mode,simple,full,params]=advanced[key]
 return `<label>Модель<select id="ls-${key}-model"><option value="">${simple}</option>
  <option value="${mode}" ${values?.model===mode?'selected':''}>${full}</option>
  <option value="${id}" ${values?.model===id?'selected':''}>${label}</option></select></label>
  ${group(mechanisms[key][2],values)}
  <fieldset id="ls-${key}-advanced">${group(params,values)}
  <small id="ls-${key}-note">${key==='flow'?'Давление динамического факела добавляется автоматически. При его использовании оставьте скорость отдачи нулевой, если нет отдельного источника импульса.':'Однородный факел над каждым кольцом. Одна эффективная компонента, локальное тепловое равновесие.'}</small></fieldset>${extraPanel}`
}
let previous
export function toggleEffects(){
 const linked=$('ls-kind').value==='coupled'
 const block=$('ls-linked')
 if(linked!==block.hasAttribute('data-active')){
  block.toggleAttribute('data-active',linked)
  const keys=['flow','plasma','spall']
  if(linked)previous=keys.map(k=>[$('ls-'+k).checked,$('ls-'+k+'-model')?.value])
  keys.forEach((k,i)=>{
   const field=$('ls-'+k),model=$('ls-'+k+'-model')
   field.checked=linked?k!=='spall':previous[i][0]
   field.disabled=linked
   if(model){
    model.value=linked?extensions[k][0]:previous[i][1]
    model.disabled=linked
   }
  })
 }
 block.disabled=block.hidden=!linked
 $('ls-adapter').disabled=$('ls-device').value!=='GPU'
 after.toggle()
 const volume=linked&&$('ls-volume').checked
 $('ls-spatial-params').disabled=$('ls-spatial-params').hidden=!volume||!$('ls-spatial').checked
 const angular=$('ls-angular').checked
 $('ls-angular-params').hidden=$('ls-angular-params').disabled=!angular
 $('ls-cr-params').hidden=$('ls-cr-params').disabled=!$('ls-cr').checked
 $('ls-strength').disabled=$('ls-strength').closest('label').hidden=angular
 $('ls-axial-note').hidden=angular
 $('ls-bands-panel').hidden=$('ls-bands-panel').disabled=!volume
 for(const id of ['epsilon','grey']){
  const el=$('ls-'+id)
  el.disabled=el.closest('label').hidden=volume
 }
 $('ls-length_nm').closest('label').firstChild.nodeValue=volume?'Шаг газа по z, нм':'Начальная высота, нм'
 $('ls-classic-note').hidden=linked
 $('ls-sph-params').querySelector('small').hidden=linked
 for(const k of ['lift','spot_um','span_ns']){
  const field=$('ls-'+k)
  field.disabled=field.closest('label').hidden=linked
 }
 for(const key of Object.keys(mechanisms)){
  const panel=$('ls-'+key+'-params')
  panel.hidden=panel.disabled=!$('ls-'+key).checked
  const id=extensions[key][0], more=$('ls-'+id+'-params')
  const on=key==='spall'?$('ls-repeat').checked:$('ls-'+key+'-model').value===id
  more.hidden=more.disabled=!on
  if(advanced[key]){
   $('ls-'+key+'-note').hidden=key==='plasma'&&on
   const child=$('ls-'+key+'-advanced')
   child.hidden=child.disabled=!$('ls-'+key+'-model').value
  }
 }
}
export function readEffects(read,layers){
 const values=(params,suffix='')=>Object.fromEntries(params.map(([id])=>[id,read(id+suffix)]))
 const result={}
 for(const [key,[,,params]] of Object.entries(mechanisms)){
  if(!$('ls-'+key).checked)continue
  if(key==='spall'&&layers.length>1){
   result.spall={layers:layers.map((_,i)=>values(acousticParams(i),'-'+i))}
  }else result[key]=values(params)
  if(key==='spall'){
   if($('ls-repeat').checked)result.spall.repeat=values(extensions.spall[2])
  }else{
   const model=$('ls-'+key+'-model').value
   if(model)Object.assign(result[key],{model},values(advanced[key][3]))
   if(model===extensions[key][0])Object.assign(result[key],values(extensions[key][2].filter(([id])=>!$('ls-'+id).disabled)))
  }
 }
 return result
}
export function processingInputs(layers,saved,wavelength,val){
 const c=saved.coupled||{}, angular=c.volume?.spatial?.angular
 return `<fieldset id="ls-material">
 <fieldset id="ls-linked">
 <h3>Объёмный расчёт от начала импульса</h3>
 <p>В объёмном режиме GPU рассчитывает SPH, поглощение лазера, спектральное излучение и кинетику. Потоки газа и обновление ячеек также выполняются на GPU. Адаптация и выбор шага остаются на CPU. В режиме отдельных столбцов GPU ускоряет только SPH и теплопроводность. Для GPU нужен системный драйвер OpenCL с FP64. Номер с нуля среди совместимых GPU.</p>
 <div class="ls-params">
 <label>Устройство<select id="ls-device"><option>CPU</option><option value="GPU" ${c.device==='GPU'?'selected':''}>GPU · OpenCL FP64</option></select></label>
 ${val('adapter','Номер GPU',c.adapter??0,0,31,1)}
 ${val('side','Частиц вдоль x и y',c.side??17,3,41,1)}
 ${val('epsilon','Излучательная способность',c.epsilon??.6,0,1)}
 ${val('grey','Поглощение ИК в газе, м²/кг',c.grey??2000,0,1e10)}
 </div>
 <label class="ls-effect"><input type="checkbox" id="ls-volume" ${!saved.coupled||c.volume?'checked':''}>Объёмная плазма, спектральный перенос и вязкий нагрев</label>
 <fieldset id="ls-bands-panel">
 ${after.inputs(c,val,layers)}
 ${val('nzgas','Ячеек газа по z',c.volume?.nz??8,3,32,1)}
 <label>Полосы · верхняя граница в нм, поглощение газа в м²/кг, излучательная способность тела
 <textarea rows="5" id="ls-bands" required>${esc((c.volume?.bands||[[400,3000,.4],[900,2000,.5],[3000,1000,.6],[0,500,.7]]).map(r=>r.join(' ')).join('\n'))}</textarea></label>
 <small>От 2 до 8 строк по возрастанию границ. Последняя граница 0 означает бесконечность. Коэффициенты для примера условные. До 16 384 ячеек. Высота ячейки задаётся в разделе плазмы.</small>
 <label class="ls-effect"><input type="checkbox" id="ls-spatial" ${c.volume?.spatial?'checked':''}>Адаптивная сетка, перенос света по x, y, z и линии</label>
 <fieldset id="ls-spatial-params">
 <div class="ls-params">${val('strength','Сгущение · 0 без адаптации',c.volume?.spatial?.strength??2,0,4)}
 ${val('interval','Период перестроения, шагов газа',c.volume?.spatial?.interval??12,4,200,1)}</div>
 <label>Центр линии, нм · ширина Лоренца, нм · интеграл поглощения, м²·нм/кг · заряд 0…3
 <textarea rows="3" id="ls-lines" placeholder="Пусто для расчёта без линий">${esc((c.volume?.spatial?.lines||[]).map(r=>r.join(' ')).join('\n'))}</textarea></label>
 <div class="row"><button id="ls-si-lines" type="button" style="flex:none">Пример Si I</button>
 <small>До четырёх строк. Длины волн Si I из NIST в воздухе, ширины и силы условные. Пример заполняет только пустое поле.</small></div>
 <label class="ls-effect"><input type="checkbox" id="ls-angular" ${angular?'checked':''}>Локальная сетка AMR, рассеяние и уровни атомов</label>
 <fieldset id="ls-angular-params">
 <div class="ls-params">
 ${val('depth','Уровни AMR · 1–3',angular?.depth??1,1,3,1)}
 ${val('parents','Лимит делений · 0 без AMR',angular?.parents??6,0,1024,1)}
 ${val('threshold','Порог скачка, доля максимума',angular?.threshold??.15,.000001,1)}
 <label>Направлений света<select id="ls-directions"><option>8</option><option ${angular?.directions===24?'selected':''}>24</option></select></label>
 ${val('scatter','Рассеяние газа, м²/кг',angular?.scatter??500,0,1e8)}
 ${val('phase-g','Средний косинус g · −0,95…0,95',angular?.g??0,-.95,.95)}
 </div>
 ${importer(angular)}
 <label>Переходы · нижний и верхний уровни в см⁻¹, веса gₗ и gᵤ, A в с⁻¹, заряд 0…3, ширина в нм
 <textarea rows="3" id="ls-transitions" placeholder="Пусто для расчёта без переходов">${esc((angular?.transitions||[]).map(r=>r.join(' ')).join('\n'))}</textarea></label>
 <button id="ls-atom" type="button">Переход Si I · 197,76 нм</button>
 <small>Уровни и A из NIST. Ширина и рассеяние условные. Для каждого заряда укажите переход с уровня 0. До четырёх линий вместе с ручными. Не дублируйте переход в обоих полях. Для первого расчёта попробуйте 5 × 5 × 5 и 8 направлений.</small>
 <label class="ls-effect"><input type="checkbox" id="ls-cr" ${angular?.upsilon?'checked':''}>Неравновесные уровни · столкновения и распад (CR)</label>
 <fieldset id="ls-cr-params">
 <label>Эффективные силы столкновений Υ по порядку переходов
 <textarea id="ls-upsilon" rows="2" required>${esc((angular?.upsilon||[.05]).join(' '))}</textarea></label>
 <small>По одному числу на переход для постоянных Υ. Таблица ниже заменяет эти значения.</small>
 <label class="ls-effect"><input type="checkbox" id="ls-pump" ${angular?.pump?'checked':''}>Радиационная накачка · прямой лазер и перепоглощение линий</label>
 <label>Сечения фотоионизации при пороге, м² · заряды 0, 1, 2
 <textarea id="ls-photo" rows="1" placeholder="Пусто для отключения">${esc((angular?.photo||[]).join(' '))}</textarea></label>
 <label>Таблица CR · Tₑ в К, затем все Υ и все ширины Штарка в нм при 10²³ м⁻³
 <textarea id="ls-rates" rows="3" placeholder="Пусто для постоянных Υ без Штарка">${esc((angular?.rates||[]).map(r=>r.join(' ')).join('\n'))}</textarea></label>
 <button id="ls-photo-demo" type="button">Пример фотопроцессов · один переход</button>
 <small>Условные данные. От 2 до 64 строк по возрастанию Tₑ. Интерполяция по ln Tₑ, за границами действуют крайние значения. Исходная ширина задаётся без Штарка. Эти три сечения относятся к основным состояниям. Исключите двойной учёт в фоновом поглощении.</small>
 <label>Фотоионизация возбуждённых уровней · заряд, уровень в см⁻¹, сечение в м²
 <textarea id="ls-excited" rows="2" placeholder="Например, 0 50566.414 2e-22">${esc((angular?.excited||[]).map(row=>row.join(' ')).join('\n'))}</textarea></label>
 <label>Рекомбинация · Tₑ в К, три RR, затем три DR в м³/с для зарядов +1, +2, +3
 <textarea id="ls-capture" rows="3" placeholder="Пусто для прежнего коэффициента рекомбинации">${esc((angular?.capture||[]).map(row=>row.join(' ')).join('\n'))}</textarea></label>
 <small>Таблица заменяет локальную рекомбинацию. Энергия фотонов поступает в перенос. RR — радиационная, DR — диэлектронная.</small>
 ${denseInputs(angular,val)}
 <button id="ls-continuum-demo" type="button">Пример Si I · возбуждение и рекомбинация</button>
 <small>Условные сечения и коэффициенты. Дебаевская оценка применима при слабой связи.</small>
 </fieldset>
 <small>При g &gt; 0 преобладает рассеяние вперёд, при g &lt; 0 — назад. Грани соседей согласуются в пределах 2:1. Для двух уровней начните с 12 делений. При выборе GPU угловой перенос, динамика газа и заряды идут на GPU. GPU также решает кинетику уровней CR. GPU вычисляет профили Фойгта. GPU вычисляет экранирование, рекомбинацию и прохождение лазера через газ. Лимит 1,2 млн комбинаций ячейки, интервала и направления.</small>
 </fieldset>
 <small id="ls-axial-note">Шесть направлений вдоль координатных осей. Меняются размеры ячеек газа, число ячеек сохраняется. До 450 000 пар «ячейка и спектральный интервал».</small>
 </fieldset>
 </fieldset>
 <small>До 4096 частиц. Шаг задаётся ниже, в гидродинамике. Смещение по x относится к пучку. Без отметки рассчитываются независимые столбцы с серым излучением. Акустический откол доступен отдельно в методе «Нелинейная оптика, плавление и кратер». Параметры по умолчанию условные.</small>
 </fieldset>
 <p>Одна экспозиция, осесимметричный пучок. На входе отражение по Френелю, внутри прямой проход без интерференции. Плотность и теплоёмкость задаются здесь. Энергия и время остывания берутся из вкладки «Лазер».</p>
 <div class="row"><button type="button" id="ls-synthetic">Заполнить пустые поля</button>
 <small>Тестовые числа без привязки к веществу</small></div>
 ${val('shield','Граница применимости по интенсивности, Вт/м² · 0 без проверки',saved.shield??0,0,1e35)}
 ${layers.map((l,i)=>{
  const old=saved.process?.[i]
  const v=old?.name===l.name&&old.material===JSON.stringify(l.mat)&&saved.wavelength===wavelength?old:{}
  return `<h3>${i+1}. ${esc(l.name)}</h3>
   <div class="ls-params">${fields.map(([key,label,,lo,hi])=>val('p-'+key+i,label,v[key]??'',lo,hi)).join('')}</div>
   <label>Таблица вместо производных · λ (нм), T (К), n, k через пробел
   <textarea rows="2" id="ls-nk${i}" placeholder="Необязательно. Одна строка на температуру при ${esc(wavelength)} нм">${esc(v.table)}</textarea></label>`
 }).join('')}
 <h3>Дополнительные механизмы</h3>
 <small id="ls-classic-note">Без отметок учитывается только испарение. Для примера включите механизмы и нажмите «Заполнить пустые поля». Коэффициенты условные.</small>
 ${Object.entries(mechanisms).map(([key,[name,note,params]])=>{
  const values=saved.wavelength===wavelength&&layers.length===saved.process?.length&&
   layers.every((l,i)=>saved.process[i]?.material===JSON.stringify(l.mat))?saved.effects?.[key]:null
  return `<label class="ls-effect"><input type="checkbox" id="ls-${key}" ${values?'checked':''}>${name}</label>
   <fieldset id="ls-${key}-params"><small>${note}</small>${effectForm(key,layers,values,val)}</fieldset>`
 }).join('')}</fieldset>`
}
export function fillProcess(layers){
 function fill(params,suffix=''){
  for(const [id,,value] of params){
   const el=$('ls-'+id+suffix)
   if(!el.value)el.value=value
  }
 }
 for(const [key,[,,params]] of Object.entries(mechanisms)){
  if(key==='spall'&&layers.length>1)layers.forEach((_,i)=>fill(acousticParams(i),'-'+i))
  else fill(params)
  if(key==='plasma'&&$('ls-kind').value==='coupled'&&$('ls-volume').checked&&!$('ls-length_nm').value)$('ls-length_nm').value=2000
  if(key==='flow'&&$('ls-kind').value==='coupled'&&!$('ls-spacing_nm').value)$('ls-spacing_nm').value=2000
  if(advanced[key])fill(advanced[key][3])
  fill(extensions[key][2])
 }
 layers.forEach((_,i)=>fields.forEach(([key,,example])=>{
  const element=$('ls-p-'+key+i)
  if(!element.value)element.value=example
 }))
}
export function readProcess(layers,read){
 return layers.map((l,i)=>({name:l.name,material:JSON.stringify(l.mat),
  ...Object.fromEntries(fields.map(([key])=>[key,read('p-'+key+i)])),table:$('ls-nk'+i).value.trim()}))
}
const cards=entries=>'<div class="ls-cards">'+entries.map(([name,x,unit])=>
 `<div>${name}<strong>${name==="Траектории"?num(x,0):fmt(x)} <small>${unit}</small></strong></div>`).join('')+'</div>'

function effectPlots(data){
 const enabled=key=>data.effects?.enabled.includes(key)
 const series=(name,col,label)=>[name,data.profile.map(r=>[r[0],r[col]]),[label],'мкм']
 const plots=[]
 if(data.effects)plots.push(['Вклад в глубину, нм',data.profile.map(r=>[r[0],r[5],r[6],-r[7]]),['Пар','Откол','Отток'],'мкм'])
 if(enabled('flow'))plots.push(series('Прирост от течения, нм',7,'Прирост'))
 if(enabled('spall'))plots.push(series('Пиковое растяжение, МПа',8,'Растяжение'))
 if(enabled('plasma'))plots.push(series('Доля энергии в факеле, %',9,'Экранировано'))
 const {plume,melt,stack}=data.effects||{}
 if(melt)plots.push(['Скорость расплава, м/с',melt.history,['Максимум'],'нс'])
 if(plume)for(const [i,name] of [plume.kinetic?'Температура электронов, К':'Температура факела, К','Электроны, м⁻³','Ионизация, %','Скорость факела, м/с','Давление факела, МПа','Высота факела, мкм'].entries())
  plots.push([name,plume.history.map(r=>[r[0],r[i+1]]),['Максимум'],'нс'])
 if(stack)stack.bonds.forEach(({upper_layer:l,strength_MPa:limit},i)=>{
  plots.push([`Контакт ${l}–${l+1}, МПа`,data.profile.map((r,j)=>[r[0],stack.bond_peak_MPa[j][i],limit]),['Растяжение','Прочность'],'мкм'])
 })
 if(stack?.events)plots.push(['Отколы по радиусу',data.profile.map((r,i)=>[r[0],stack.counts[i]]),['События'],'мкм'])
 if(plume?.kinetic){
  const h=plume.kinetic.history
  plots.push(['Температуры плазмы, К',h.map((r,i)=>[r[0],plume.history[i][1],r[1]]),['Электроны','Тяжёлые частицы'],'нс'],
   ['Средний заряд',h.map(r=>[r[0],r[2]]),['Пик по кольцам'],'нс'],
   ['Состав факела, %',h.map(r=>[r[0],r[3],r[4]]),['Нейтральные','+1'],'нс'],
   ['Многозарядные ионы, %',h.map(r=>[r[0],r[5],r[6]]),['+2','+3'],'нс'])
 }
 return plots
}
function effectStats(e){
 if(!e)return ''
 const items=[['Испарилось',e.vapor_pg,'пг']]
 if(e.enabled.includes('spall'))items.push(['Откололось',e.spall_pg,'пг'],['Растяжение',e.tension_MPa,'МПа'])
 if(e.enabled.includes('plasma'))items.push(['Экранировано',e.screened_uJ,'мкДж'],['Пик оптической толщины',e.tau_max,''])
 if(e.enabled.includes('flow'))items.push(['Валик',e.rim_nm,'нм'],['Перераспределено',e.displaced_um3,'мкм³'])
 if(e.melt)items.push(['Скорость расплава',e.melt.speed_m_s,'м/с'],['Модуль давления',e.melt.pressure_MPa,'МПа'])
 if(e.plume){
  const peak=i=>Math.max(...e.plume.peaks.map(row=>row[i]))
  items.push([e.plume.kinetic?'Электроны · T':'Факел',peak(0),'К'],['Электроны',peak(1),'м⁻³'],['Ионизация',peak(2),'%'])
 }
 if(e.plume?.kinetic)items.push(['Пик среднего заряда',Math.max(...e.plume.kinetic.mean_peak),''])
 if(e.stack?.events)items.push(['Разрывы в кольцах',e.stack.events.length,''],['Максимум в кольце',Math.max(...e.stack.counts),''])
 const bonds=e.stack?.bonds.length?table(['Контакт','Пик, МПа','Порог, МПа','Отслоилось, мкм²'],e.stack.bonds.map(b=>
  [b.upper_layer+'–'+(b.upper_layer+1),fmt(b.peak_MPa),fmt(b.strength_MPa),fmt(b.detached_um2)])):''
 return cards(items)+bonds+`<p>Выемка ${fmt(e.excavated_um3)} мкм³ · Невязка массы ${fmt(e.mass_error*100)} %</p>`
}
const plots3D=[
 ['Масса, пг',['Расплав','Кристаллы','Пар'],[2,3,4]],
 ['Температура, К',['Материал','Тяжёлые частицы','Электроны'],[1,5,6]],
 ['Излучение, мкДж',['Возврат к телу','Испущено телом','Ушло наружу'],[7,8,9]],
 ['Скорость, м/с',['Максимум'],[10]]
]
const plotsFor=data=>data.plasma?.volume?[...plots3D,['Вязкий нагрев, мкДж',['Накоплено'],[11]]]:plots3D
function coupledView(data){
 const last=data.history.at(-1)
 const names={film_abs:'Нагрев покрытия',film_refl:'Отражение покрытия',initial:'Начальное тепло со знаком минус',condensate:'Конденсат за вычетом скрытой теплоты',viscous_input:'Вклад вязкости (вычтен из итогового тепла)',outside:'Вне квадрата',reflection:'Отражение',transmission:'Прохождение',thermal:'Энтальпия тела',carriers:'Носители',rear:'Термостат',vapor:'Пар вне факела',through:'Избыток при пробое',gas:'Факел с учётом рассеяния',radiation:'Ушедшее излучение'}
 return `<h3>Связанный 3D · ${esc(data.device)} · ${data.steps} шагов</h3>
 ${cards([['Пик температуры',data.peak_K,'К'],['Скорость до',data.speed_m_s,'м/с'],['Испарилось',last[4],'пг'],['Возврат излучения',last[7],'мкДж']])}
 ${after.panel(data,cards)}
 ${sprayPanel(data.spray)}
 ${plumePanel(data)}
 <div class="row"><select aria-label="График" id="ls-graph">${plotsFor(data).map(([name])=>'<option>'+name+'</option>').join('')}</select>
 <button id="ls-csv" type="button">Динамика CSV</button></div>
 <div id="ls-history"></div><div id="ls-values"></div>
 <h3>Энергия импульса · ${fmt(data.pulse_uJ)} мкДж</h3>
 ${table(['Вклад','мкДж'],Object.entries(data.budget_uJ).map(([k,v])=>[names[k],fmt(v)]))}
 <p>${data.plasma.volume?'Учтено тепло парной вязкости. Работа давления и прочие механические потери в баланс не входят.':'Тепловой и оптический баланс без механической работы расплава.'} Невязка энергии ${fmt(100*data.energy_error)} %, массы ${fmt(100*data.mass_error)} %.</p>
 ${plumeBudget(data.plasma)}
 ${data.warnings.map(w=>'<p class="warning">'+esc(w)+'</p>').join('')}`
}
export function results(data){
 if(data.model==='coupled')return coupledView(data)
 const mc=data.model==='convergence', last=data.curves?.at(-1)
 const options=mc?['Границы ошибки, п. п.','Поглощение A, %']:
  ['Профиль кратера и расплава, нм','Температура, К','Отражение, %','Фронт обработки, нм',...effectPlots(data).map(p=>p[0])]
 const stats=mc?cards([['Траектории',data.histories,''],['Поглощение',last[1],'%'],['Ошибка A ≤',last[2],'п. п.'],['Ошибка ячейки ≤',last[3],'п. п.']]):
  cards([['Пик температуры',data.peak_K,'К'],['Расплав',data.melt_nm,'нм'],['Глубина кратера',data.crater_nm,'нм'],['Удалено',data.mass_pg,'пг']])
 const status=mc?`<p>${data.runs.length} серий · ${data.met?'Допуск достигнут':data.tolerance_pp?'Допуск не достигнут':'Фиксированный объём'} · Совместное покрытие 95 % · ${data.empty} ячеек без событий</p>`:
  `<p>${data.effects?"Объём уноса":"Объём кратера"} <b>${fmt(data.volume_um3)} мкм³</b> · Кристаллизовалось до <b>${fmt(data.regrown_nm)} нм</b> · Расплав до <b>${fmt(data.liquid_ns)} нс</b></p>`
 return `<h3>${mc?'Статистическая сходимость карты':(data.effects?'Лазерная обработка поверхности':'Нелинейное поглощение и тепловая абляция')}</h3>${stats}${effectStats(data.effects)}${status}
 ${sprayPanel(data.effects?.spray)}
 ${data.effects?.stack?.events?'<button style="margin-bottom:10px" type="button" id="ls-events">Журнал отколов CSV</button>':''}<div class="row"><select aria-label="График" id="ls-graph">${options.map(t=>'<option>'+t+'</option>').join('')}</select>
 <button id="ls-csv" type="button">${mc?'Сходимость':'Профиль'} CSV</button>${data.effects?.plume||data.effects?.melt?'<button type="button" id="ls-dynamic-csv">Динамика CSV</button>':''}</div>
 <div id="ls-history"></div><div id="ls-values"></div>
 ${fieldSummary(data)}
 ${mc?`<h3>Независимые серии</h3>
 <p>Стандартное отклонение A · ${fmt(data.sd_A*100)} п. п. · Ковариация R и T · ${fmt(data.covariance_RT)}</p>
 ${table(['N','A, %','Ошибка A, п. п.','Ошибка ячейки, п. п.','Отн. СКО карты, %'],data.curves.map(([n,a,e,m,s])=>[n,fmt(a),fmt(e),fmt(m),s===null?'—':fmt(100*s)]))}
 ${data.seed?'<label>Исходное значение серии<input readonly value="'+esc(data.seed)+'"></label>':''}`:
 `<h3>Баланс энергии</h3>
 ${table(['Вклад','мкДж'],[['Падает',data.incident_uJ],
 ...(data.effects?[['Экранировано факелом',data.effects.screened_uJ],['Унос с фрагментами',data.effects.fragment_uJ]]:[]),['Отражено',data.reflected_uJ],['Прошло',data.transmitted_uJ],['Поглощено',data.absorbed_uJ],['из него двухфотонное',data.nonlinear_uJ],['из него на носителях',data.free_uJ],['Запас тепла',data.retained_uJ],['У носителей',data.carrier_uJ],['Термостат',data.rear_uJ],['Унос с паром',data.carried_uJ],['Избыток при пробое насквозь',data.surplus_uJ]].map(([a,b])=>[a,fmt(b)]))}
 ${data.effects?.plume?plumeBudget(data.effects.plume):''}
 <p>Сгенерировано пар · ${fmt(data.generated_pairs)}. Невязка оптики · ${fmt(100*data.optical_error)} %, тепла · ${fmt(100*data.energy_error)} %.</p>`}
 ${data.warnings.map(w=>'<p class="warning">'+esc(w)+'</p>').join('')}`
}
function plumeBudget(p){
 return `<h3>Факел</h3>${table(['Вклад','мкДж'],[['Поглощено из пучка',p.absorbed_uJ],['Отражено факелом',p.reflected_uJ],['Из энергии пара',p.injected_uJ],...(p.net_radiation_uJ===undefined?[]:[['Радиационный обмен',p.net_radiation_uJ]]),['Осталось',p.remaining_uJ],['Ушло при рассеянии',p.escaped_uJ]].map(([k,v])=>[k,fmt(v)]))}
 <small>Невязка энергии факела ${fmt(p.energy_error*100)} %. Отражённый свет не нагревает газ.</small>`
}
export function drawResults(data){
 if(data.model==='coupled'){
  showSpray(data.spray)
  showPlume(data.plasma)
  after.draw(data)
  const graph=$('ls-graph')
  graph.onchange=()=>{
   const [,labels,cols]=plotsFor(data)[graph.selectedIndex]
   const rows=data.history.map(r=>[r[0],...cols.map(i=>r[i])])
   chart($('ls-history'),rows,labels,false,null,'нс')
   $('ls-values').innerHTML=table(['нс',...labels],[rows.at(-1).map(fmt)])
  }
  graph.onchange()
  $('ls-csv').onclick=()=>csv('coupled',['time_ns','solid_peak_K','liquid_pg','grown_pg','vapor_pg','heavy_K','electron_K','return_uJ','emission_uJ','escape_uJ','speed_m_s',...(data.plasma.volume?['viscous_uJ']:[]),'ne_m3','ion_pct',data.plasma.volume?'max_gas_speed_m_s':'front_m_s','pressure_MPa',data.plasma.volume?'z99_um':'height_um','mean_charge','neutral_pct','ion1_pct','ion2_pct','ion3_pct'],
   data.history.map((r,i)=>[...r,...data.plasma.history[i].slice(2),...data.plasma.kinetic.history[i].slice(2)]))
  return
 }
 const mc=data.model==='convergence'
 renderFields(data)
 $('ls-csv').onclick=()=>mc?
  csv('convergence',['N','A_pct','A_error_pp','cell_error_pp','relative_SE'],data.curves):
  csv('crater',['r_um','depth_nm','max_melt_nm','regrown_nm','liquid_ns',...(data.effects?['evaporated_nm','spalled_nm','flow_gain_nm','tension_MPa','screened_pct']:[])],data.profile)
 const {plume,melt,stack}=data.effects||{}
 showSpray(data.effects?.spray)
 if(stack?.events)$('ls-events').onclick=()=>csv('spalls',['ring','r_um','number','time_ns','plane_cell','bond','thickness_nm','mass_pg','tension_MPa'],
  stack.events.map(d=>[d.ring+1,data.profile[d.ring][0],d.number,d.time_ns,d.plane,d.bond,d.thickness_nm,d.mass_pg,d.tension_MPa]))
 if(melt||plume)$('ls-dynamic-csv').onclick=()=>csv('dynamics',
  ['time_ns',...(plume?[plume.kinetic?'Te_K':'gas_K','ne_m3','ion_pct','front_m_s','gas_MPa','height_um']:[]),...(melt?['melt_m_s']:[]),...(plume?.kinetic?['Th_K','max_mean_charge','neutral_pct','ion1_pct','ion2_pct','ion3_pct']:[])],
  (plume||melt).history.map((r,i)=>[...r,...(plume&&melt?[melt.history[i][1]]:[]),...(plume?.kinetic?.history[i].slice(1)||[])]))
 if(stack)$('ls-csv').onclick=()=>csv('crater',
  ['r_um','depth_nm','max_melt_nm','regrown_nm','liquid_ns','evaporated_nm','spalled_nm','flow_gain_nm','tension_MPa','screened_pct',
   ...(stack.events?['last_cut_ns','last_plane_cell']:['cut_ns','plane_cell']),...stack.bonds.map(b=>'bond_'+b.upper_layer+'_MPa')],
  data.profile.map((r,i)=>[...r,stack.cut_ns[i],stack.plane_cell[i],...stack.bond_peak_MPa[i]]))
 function draw(){
  const index=$('ls-graph').selectedIndex
  const [rows,labels,x]=mc?
   (index===0?[data.curves.map(r=>[r[0],r[2],r[3]]),['A','Ячейка'],'N']:[data.curves.map(r=>r.slice(0,2)),['A'],'N']):
   [[data.profile.map(r=>r.slice(0,4)),['Кратер','Расплав','Кристаллизация'],'мкм'],
    [data.history.map(r=>r.slice(0,2)),['Максимум'],'нс'],
    [data.history.filter(r=>r[2]!=null).map(r=>[r[0],r[2]*100]),['R'],'нс'],
    [data.history.map(r=>[r[0],r[3],r[4]]),['Расплав','Кратер'],'нс'],...effectPlots(data).map(p=>p.slice(1))][index]
  chart($('ls-history'),rows,labels,false,r=>{
   $('ls-values').innerHTML='<b>'+fmt(r[0])+' '+x+'</b> '+legend(labels,r.slice(1).map(fmt))
  },x)
 }
 $('ls-graph').onchange=draw
 draw()
}
