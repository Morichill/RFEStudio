// Fluence series, measured after cooling. Both coordinates are in the laboratory frame.
export const calHeader='F_J_cm2;lambda_probe_nm;n;k;sigma_S_m'
export function parseSeries(raw){
 const lines=raw.replace(/^\uFEFF/,'').split(/\r?\n/).map(x=>x.trim()).filter(x=>x&&!x.startsWith('#'))
 const h=lines.shift()||''
 const sep=h.includes(';')?';':h.includes('\t')?'\t':','
 const names=h.split(sep).map(x=>x.trim())
 if(![4,5].includes(names.length)||names.join(';')!==calHeader.split(';').slice(0,names.length).join(';'))throw Error('Нужны столбцы из шаблона, последний столбец необязателен.')
 if(!lines.length||lines.length>100000)throw Error('Допустимо до 100 000 строк измерений.')
 const spectra=new Map()
 for(const [i,line] of lines.entries()){
  const v=line.split(sep).map(x=>x.trim())
  if(v.length!==names.length||v.slice(0,4).some(x=>!x))throw Error('Неполная строка данных № '+(i+1))
  const [F,w,n,k,s]=v.map(x=>x?Number(x.replace(',','.')):undefined)
  if(![F,w,n,k,s??0].every(t=>Number.isFinite(t)&&t>=0)||w<=0||n<=0)throw Error('Проверьте значения в строке данных № '+(i+1))
  if(!spectra.has(F))spectra.set(F,{F,rows:[]})
  const z=spectra.get(F)
  if(s!=null){
   if(z.sigma!=null&&z.sigma!==s)throw Error('Для одного значения F допустима одна проводимость постоянного тока.')
   z.sigma=s
  }
  z.rows.push([w,n,k])
 }
 const result=[...spectra.values()].sort((a,b)=>a.F-b.F)
 for(const x of result){
  x.rows.sort((a,b)=>a[0]-b[0])
  if(x.rows.length<2||x.rows.some(([w],i)=>i&&w===x.rows[i-1][0]))throw Error('Нужно хотя бы две разные λ для каждого F, без повторов.')
  if(x.rows.length!==result[0].rows.length||x.rows.some(([w],i)=>w!==result[0].rows[i][0]))throw Error('Все спектры должны использовать одинаковую сетку длин волн.')
 }
 return result
}
export function atFluence(series,F){
 if(!Number.isFinite(F)||F<series[0].F||F>series.at(-1).F)throw Error('Выберите F в пределах измерений. Экстраполяция отключена.')
 const i=series.findIndex(x=>x.F>=F),b=series[i]
 if(b.F===F)return {...b,method:'измеренная точка'}
 const a=series[i-1],t=(F-a.F)/(b.F-a.F)
 const mix=(v,w)=>v+(w-v)*t
 return {F,rows:a.rows.map(([w,n,k],j)=>[w,mix(n,b.rows[j][1]),mix(k,b.rows[j][2])]),
  sigma:a.sigma!=null&&b.sigma!=null?mix(a.sigma,b.sigma):undefined,
  method:'линейная интерполяция между '+a.F+' и '+b.F+' Дж/см²'}
}
