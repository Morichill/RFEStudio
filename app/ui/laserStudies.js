import {$,esc,num,dialog,download,table,chart} from './common.js'

export function laserReferences(){
 dialog('Библиотека моделей · лазерное воздействие',`
  <article class="ls-doc">
   <h3>Тепло от серии импульсов</h3>
   <p>Оптика плоских слоёв рассчитывается методом матриц переноса. Тепло распространяется по радиусу и глубине между импульсами. На границах слоёв принят идеальный контакт. Плотность, теплоёмкость, теплопроводность и спектр постоянны. Оплавление, абляция и релаксация электронов не моделируются.</p>
   <p>Используйте 2–32 одинаковых импульса. Период должен вмещать всю огибающую (6 длительностей по полувысоте для гауссовой). Сравните пиковую температуру на двух сетках и проверьте баланс энергии.</p>
   <a target="_blank" rel="noopener" href="https://pubmed.ncbi.nlm.nih.gov/24921828/">Weber и др. · Heat accumulation during pulsed laser materials processing</a>
   <a target="_blank" rel="noopener" href="https://obnb.uk/p12604558-conduction-of-heat-in-solids">Carslaw и Jaeger · Conduction of Heat in Solids, 1959</a>
   <h3>Монте-Карло · перенос фотонов</h3>
   <p>В плоских слоях длина пробега экспоненциальна. Поглощение μa = 4πk/λ, рассеяние описывает функция Хеньи — Гринстейна. μs в мм⁻¹ задаётся без множителя (1 − g). Положительный g означает преимущественно прямое рассеяние. Значения μs и g вводит исследователь для выбранной длины волны.</p>
   <p>С обеих сторон воздух. Падающий свет направлен по нормали. Используются некогерентные коэффициенты Френеля для вещественного n, без памяти поляризации. Для интерференционных плёнок применяйте TMM. Нагрев из траекторий не вычисляется. U — доля историй, не завершившихся за 512 событий.</p>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1016/0169-2607(95)01640-F">Wang, Jacques, Zheng · MCML, 1995</a>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1086/144246">Henyey и Greenstein · Diffuse radiation in the Galaxy, 1941</a>
   <a target="_blank" rel="noopener" href="https://doi.org/10.1007/978-1-4757-4145-2">Robert и Casella · Monte Carlo Statistical Methods, 2004</a>
   <h3>Случайные последовательности</h3>
   <p>Системный генератор получает новые байты от ОС. Для повтора HMAC_DRBG сохраните начальное значение из отчёта. Оно открыто и служит только для моделирования. Статистический разброс проверяйте независимыми сериями и увеличением числа траекторий.</p>
   <a target="_blank" rel="noopener" href="https://doi.org/10.6028/NIST.SP.800-90Ar1">NIST SP 800-90A Rev. 1 · HMAC_DRBG</a>
   <a target="_blank" rel="noopener" href="https://doi.org/10.2307/2276774">Wilson · интервалы для долей, 1927</a>
  </article>`,760)
}

const val=(id,label,x,min,max,step='any')=>`<label>${label}<input required id="ls-${id}" type="number" min="${min}" max="${max}" step="${step}" value="${esc(x)}"></label>`
const read=id=>$('ls-'+id).valueAsNumber
const pct=value=>num(100*value,4)+' %'
const ci=([a,b])=>pct(a)+' – '+pct(b)

function resultView(data,isMC){
 const warnings=data.warnings.map(w=>'<p class="warning">'+esc(w)+'</p>').join('')
 if(isMC)return `<h3>Исходы · ${num(data.histories)} фотонов · ${num(data.energy_uJ,6)} мкДж</h3>
  ${table(['Исход','Траектории','Доля','95 % · Уилсон'],Object.entries({R:'Отражение',T:'Пропускание',A:'Поглощение',U:'Без исхода'}).map(([k,name])=>[name,data.hits[k],pct(data[k]),ci(data.ci95[k])]))}
  ${warnings}
  <h3>Энергия по слоям</h3>${table(['Слой','μa, мм⁻¹','A','95 % · Уилсон','мкДж'],data.layers.map(l=>[l.name,num(l.mua_mm,5),pct(l.A),ci(l.ci95),num(l.absorbed_uJ,8)]))}
  ${data.seed?'<label>Начальное значение для повтора<input readonly value="'+esc(data.seed)+'"></label>':''}`
 return `<div class="ls-stats"><strong>${num(data.peak_K,3)} К</strong> при ${num(data.time_ns,3)} нс · поглощено ${num(data.absorbed_uJ,6)} из ${num(data.incident_uJ,6)} мкДж</div>
 <p>В образце ${num(data.retained_uJ,6)} мкДж · отведено ${num(data.removed_uJ,6)} мкДж · невязка ${pct(data.energy_error)}</p>
 <h3>Температура, К · поверхность и максимум по образцу</h3><div id="ls-history"></div>
 ${table(['Слой','Поглощение','Максимум, К','Средняя при пике, К'],data.layers.map(l=>[l.name,pct(l.A),num(l.peak_K,3),num(l.mean_K,3)]))}${warnings}`
}

export function experiment(env,cfg,physics){
 const project=env.getProject(), saved=env.getSettings().experiment||{}
 const layers=project.layers, avg=cfg.mode==='average'
 dialog('Лазер · дополнительные расчёты',`
 <div class="ls-doc">
 <p>${esc(project.name)} · ${esc(cfg.wavelength)} нм · ${esc(cfg.duration)} нс · CPU</p>
 <form id="ls-form"><fieldset id="ls-options">
 <label>Метод<select id="ls-kind"><option value="photons">Монте-Карло · перенос фотонов</option><option value="pulse_train">Нагрев серией импульсов</option></select></label>
 <fieldset id="ls-mc">
 <div class="pair">${val('n','Число траекторий',saved.histories??20000,100,500000,1)}
 <label>Генератор<select id="ls-rng"><option value="system">Системный CSPRNG</option><option value="sha256">HMAC_DRBG · SHA-256</option><option value="sha512">HMAC_DRBG · SHA-512</option></select></label></div>
 <label id="ls-replay">Начальное значение для повтора<input id="ls-seed" placeholder="Пусто — новая серия. Для повтора вставьте 96 знаков из результата." pattern="[0-9a-fA-F]{96}"></label>
 <p>Рассеяние в плоских слоях, без интерференции. Введите измеренные μs и g при ${esc(cfg.wavelength)} нм. Нулевое μs отключает рассеяние.</p>
 ${layers.map((l,i)=>{
  const old=saved.medium?.[i], same=old?.name===l.name&&saved.wavelength===cfg.wavelength
  return `<div class="ls-layer"><b>${i+1}. ${esc(l.name)}</b>${val('s'+i,'μs, мм⁻¹',same?old.mus:0,0,1e7)}${val('g'+i,'Анизотропия g',same?old.g:0,-.999,.999)}</div>`
 }).join('')}
 </fieldset>
 <fieldset id="ls-train"><div class="pair">${val('count','Импульсы',saved.pulses??3,2,32,1)}${val('rate','Частота, Гц',avg?cfg.rate:saved.rate??cfg.rate,1e-9,1e15)}</div>
 <p>Пучок и сетка берутся из вкладки «Лазер». Для всех слоёв нужны ρ, cₚ и κ. Время остывания отсчитывается от последнего импульса. ${avg?'Частота задана в параметрах средней мощности.':''}</p></fieldset>
 </fieldset>
 <div class="row"><button class="primary" id="ls-go">Рассчитать</button><button type="button" id="ls-stop" disabled>Остановить</button><span class="push"></span><button type="button" id="ls-save" disabled>Сохранить JSON</button></div>
 </form><p id="ls-status" role="status"></p><div id="ls-result"></div>
 <small>Методы, пределы применимости и публикации доступны в «Библиотеки → Модели лазера».</small></div>`,820)
 const select=$('ls-kind'), rng=$('ls-rng'), form=$('ls-form'), box=$('ls-result'), status=$('ls-status')
 let busy=false
 $('ls-rate').readOnly=avg
 if(saved.generator)rng.value=saved.generator
 if(saved.kind==='pulse_train')select.value=saved.kind
 function reset(){
  if(busy)return
  const mc=select.value==='photons'
  $('ls-mc').hidden=$('ls-mc').disabled=!mc
  $('ls-train').hidden=$('ls-train').disabled=mc
  $('ls-replay').hidden=$('ls-seed').disabled=rng.value==='system'
  $('ls-history')?._observer?.disconnect()
  box.replaceChildren();status.textContent='';$('ls-save').disabled=true
 }
 reset();form.oninput=reset
 $('ls-stop').onclick=()=>env.stopStudy()
 $('dialog').addEventListener('close',()=>{if(busy)env.stopStudy();$('ls-history')?._observer?.disconnect()},{once:true})
 form.onsubmit=async e=>{
  e.preventDefault()
  if(busy)return
  reset()
  const kind=select.value, mc=kind==='photons', laser={...cfg}
  const medium=layers.map((l,i)=>({name:l.name,mus:read('s'+i),g:read('g'+i)}))
  const histories=read('n'),pulses=read('count'),rate=read('rate'),generator=rng.value
  if(!mc)laser.rate=rate
  const options=mc?{laser,medium:medium.map(({mus,g})=>({mus,g})),histories,generator,seed:generator==='system'?'':$('ls-seed').value}:{laser,physics,pulses}
  env.saveSettings({...cfg,experiment:{kind,generator,medium,histories,pulses,rate,wavelength:cfg.wavelength}})
  busy=true;$('ls-options').disabled=$('ls-go').disabled=true;$('ls-stop').disabled=false
  const update=(p,label)=>status.textContent=label+' · '+Math.round(p)+' %'
  try{
   const data=await env.study(kind,{...project,lo:cfg.wavelength,hi:cfg.wavelength,count:1},options,update)
   if(!form.isConnected||!$('dialog').open)return
   box.innerHTML=resultView(data,mc)
   if(!mc)chart($('ls-history'),data.history,['Поверхность','Максимум'],false,null,'нс')
   $('ls-save').disabled=false
   $('ls-save').onclick=()=>download(kind+'.json',JSON.stringify({version:'0.1',kind,project,materials:Object.fromEntries(layers.filter(l=>typeof l.mat==='string'&&env.getCustom()[l.mat]).map(l=>[l.mat,env.getCustom()[l.mat]])),options:mc?{...options,seed:data.seed||''}:options,result:data},null,2))
  }catch(err){status.textContent=err.message}
  finally{
   busy=false
   if(form.isConnected){$('ls-options').disabled=$('ls-go').disabled=false;$('ls-stop').disabled=true}
  }
 }
}
