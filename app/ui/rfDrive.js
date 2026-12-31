// Power waves at the Touchstone reference planes. Column indices follow
// rf_network.CSV_COLUMNS and are resolved once per change of excitation.
export function driveSpectrum(result,share,phaseDegrees){
 if(result.ports!==2||!Number.isFinite(share)||share<0||share>1||!Number.isFinite(phaseDegrees))
  throw Error('Для двух портов задайте долю мощности от 0 до 1 и конечную разность фаз.')
 const [s11,s12,s21,s22]=['S11','S12','S21','S22'].map(k=>result.columns.indexOf(k+'_re'))
 if([s11,s12,s21,s22].includes(-1))throw Error('Нужны все четыре комплексных S-параметра.')
 const a=Math.sqrt(1-share),b=Math.sqrt(share),angle=phaseDegrees*Math.PI/180
 const x=b*Math.cos(angle),y=b*Math.sin(angle)
 function power(r,i,j){
  const re=a*r[i]+x*r[j]-y*r[j+1]
  const im=a*r[i+1]+x*r[j+1]+y*r[j]
  return re*re+im*im
 }
 return result.rows.map(row=>{
  const output1=power(row,s11,s12),output2=power(row,s21,s22)
  return [row[0],output1,output2,1-output1-output2]
 })
}
