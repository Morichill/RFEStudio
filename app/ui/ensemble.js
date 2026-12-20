// The independent unit is a whole simulation. Never pool PIC particles or time steps.
export function ensemble(){
 const cells=new Map(), headers=['window','step','time_s','x_m','y_m','z_m','dx_m','dy_m','dz_m']
 const names=['Te_K','P_parallel_Pa','P_perp_Pa','anisotropy']
 const seenSeeds=[new Set(),new Set()]
 let runs=0
 function add(text){
  const [head,...lines]=text.replace(/^\uFEFF/,'').trim().split(/\r?\n/)
  const fields=head.split(';')
  const indices=['Txx_K','Tyy_K','Tzz_K','P_parallel_Pa','P_perp_Pa','anisotropy','N_eff'].map(k=>fields.indexOf(k))
  if(indices.includes(-1)||headers.some((h,i)=>h!==fields[i]))throw Error('Нужны CSV тензора с давлениями.')
  const seeds=['pic_seed','pic_initial_seed'].map((name,i)=>{
   const at=fields.indexOf(name),v=lines[0]?.split(';')[at]
   if(!v||!Number.isInteger(+v)||seenSeeds[i].has(+v))throw Error('Для каждого запуска нужны разные seed электронов и PIC-MCC.')
   seenSeeds[i].add(+v)
   return [at,v]
  })
  const seen=new Set()
  for(const line of lines){
   const parts=line.split(';')
   if(seeds.some(([at,v])=>parts[at]!==v)||parts.length!==fields.length||parts.slice(0,9).some(x=>!x.trim()||!Number.isFinite(+x)))throw Error('Повреждённая строка CSV.')
   const coords=parts.slice(0,9).map(Number),key=coords.join(';')
   if(seen.has(key))throw Error('Одна ячейка встречается дважды в одном кадре.')
   seen.add(key)
   const [x,y,z,par,perp,a,n]=indices.map(i=>parts[i].trim()===''?null:Number(parts[i]))
   if(![x,y,z,n].every(Number.isFinite))throw Error('Проверьте значения тензора.')
   if(n<=1+1e-9)continue
   if(!runs)cells.set(key,{coords,m:names.map(()=>[0,0,0])})
   const row=cells.get(key)
   if(!row)continue
   ;[(x+y+z)/3,par,perp,a].forEach((value,i)=>{
    if(value===null)return
    if(!Number.isFinite(value))throw Error('Недопустимое давление или анизотропия.')
    const m=row.m[i],delta=value-m[1]
    m[1]+=delta/++m[0]
    m[2]+=delta*(value-m[1])
   })
  }
  runs++
 }
 function result(){
  if(runs<2)throw Error('Выберите минимум два независимых запуска.')
  const rows=[]
  for(const {coords,m} of cells.values()){
   if(m[0][0]!==runs)continue
   rows.push([...coords,runs,...m.flatMap(([n,mean,v])=>n===runs?[mean,Math.sqrt(Math.max(0,v)/(n*(n-1)))]:['',''])])
  }
  if(!rows.length)throw Error('Нет общих ячеек с Nэфф > 1 во всех запусках.')
  return {header:[...headers,'runs',...names.flatMap(x=>[x,'SE_run_'+x])],rows}
 }
 return {add,result}
}
