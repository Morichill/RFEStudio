import assert from 'node:assert/strict'
import {driveSpectrum} from '../app/ui/rfDrive.js'

const columns=['frequency_hz',...['S11','S21','S12','S22'].flatMap(s=>[s+'_re',s+'_im'])]
const network={ports:2,columns,rows:[
 [1e9,.5,0,.7,0,.7,0,.5,0],
 [2e9,0,0,1,0,-1,0,0,0],
 [3e9,.5,0,-.5,0,-.5,0,.5,0],
 [4e9,.5,0,.5,0,0,.5,0,.5]
]}
const near=(x,y)=>assert(Math.abs(x-y)<1e-12,`${x} ≠ ${y}`)
const same=driveSpectrum(network,.5,0)
near(same[0][3],-.44)
near(same[2][3],1)
near(driveSpectrum(network,.5,180)[0][3],.96)
near(driveSpectrum(network,.5,90)[3][3],1)
near(driveSpectrum(network,.5,-90)[3][3],0)
for(const p of [0,.25,.5,.75,1])for(const phi of [-180,-75,0,37,90,360]){
 const result=driveSpectrum(network,p,phi)
 near(result[1][1],p)
 near(result[1][2],1-p)
 near(result[2][3],.5+Math.sqrt(p*(1-p))*Math.cos(phi*Math.PI/180))
 for(const [,o1,o2,residual] of result)near(o1+o2+residual,1)
}
for(const invalid of [-1,1.1,NaN])assert.throws(()=>driveSpectrum(network,invalid,0))
assert.throws(()=>driveSpectrum(network,0,Infinity))
assert.throws(()=>driveSpectrum({...network,ports:1},0,0))
console.log('RF drive: power split, phase sign, gyrator and coherent output cancellation OK')
