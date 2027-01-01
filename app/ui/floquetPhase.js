// Longitudinal wave number for a propagating vacuum order, in rad/nm.
export function vacuumWaveNumber(sample,grid,m,n){
 const {wavelength,theta,phi}=sample.row
 const angle=theta*Math.PI/180,azimuth=phi*Math.PI/180
 const kx=Math.sin(angle)*Math.cos(azimuth)/wavelength+m/grid.px
 const ky=Math.sin(angle)*Math.sin(azimuth)/wavelength+n/grid.py
 if(grid.solver==='Meep'){
  const {step}=grid,courant=sample.yee_courant
  if(!(step>0&&courant>0))throw Error('Для переноса фаз Meep нужны шаг Йи и число Куранта.')
  const temporal=Math.sin(Math.PI*courant*step/wavelength)/courant
  const q2=temporal**2-Math.sin(Math.PI*step*kx)**2-Math.sin(Math.PI*step*ky)**2
  if(!(q2>0&&q2<=1))throw Error('Порядок не распространяется на этой сетке Йи.')
  return 2*Math.asin(Math.sqrt(q2))/step
 }
 const q2=1/wavelength**2-kx**2-ky**2
 if(!(q2>0))throw Error('Порядок находится на отсечке.')
 return 2*Math.PI*Math.sqrt(q2)
}

export function rephase(reference,planes,grid){
 if(!planes.every(Number.isFinite)||!(grid.depth>0)||planes[0]>0||planes[1]<grid.depth)
  throw Error('Плоскости для сравнения должны находиться в воздухе с обеих сторон опорной структуры.')
 const [r,t]=reference.planes_nm
 const inc=vacuumWaveNumber(reference,grid,0,0)
 const orders=reference.orders.map(order=>{
  const exit=vacuumWaveNumber(reference,grid,order[0],order[1])
  const rPhase=(inc+exit)*(r-planes[0])
  const tPhase=(exit-inc)*(planes[1]-t)
  const result=order.slice(0,6)
  for(const [index,phase] of [[6,rPhase],[8,rPhase],[10,tPhase],[12,tPhase]]){
   const [x,y]=order.slice(index,index+2)
   const cos=Math.cos(phase),sin=Math.sin(phase)
   result.push(x*cos-y*sin,x*sin+y*cos)
  }
  return result
 })
 return {...reference,planes_nm:planes,orders,original_planes_nm:reference.planes_nm,
  phase_method:grid.solver==='Meep'?'Yee':'vacuum'}
}
