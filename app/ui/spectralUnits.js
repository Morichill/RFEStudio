// SI vacuum speed of light, exact. Conversion is for display only.
export const c0=299792458
export const units={GHz:'ГГц',THz:'ТГц',um:'мкм',cm:'см⁻¹',nm:'нм'}
export function coordinate(hz,unit){
 if(!(hz>=0&&Number.isFinite(hz)))throw Error('Некорректная частота.')
 if(hz===0&&(unit==='nm'||unit==='um'))return null
 switch(unit){
  case 'GHz':return hz/1e9
  case 'THz':return hz/1e12
  case 'um':return c0*1e6/hz
  case 'nm':return c0*1e9/hz
  case 'cm':return hz/(100*c0)
  default:throw Error('Неизвестная единица спектра.')
 }
}
export function fromWavelength(nm,unit){
 return unit==='nm'?nm:coordinate(c0*1e9/nm,unit)
}

export function spectralOptions(selected){
 return Object.entries(units).map(([k,name])=>
  `<option value="${k}"${k===selected?' selected':''}>${name}</option>`).join('')
}
