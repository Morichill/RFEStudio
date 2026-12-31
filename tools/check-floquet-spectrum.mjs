// Run with Node 22+ from a checkout. Does not require a browser or a solver.
import assert from 'node:assert/strict'
import {compare,comparisonRows,section,signal,snapshot,trace} from '../app/ui/floquetSpectrum.js'

const point=(wavelength,theta,phi,A,orders)=>({
 row:{wavelength,theta,phi,R:0,T:1-A,A},orders,planes_nm:[-36000,72000]
})
const zeroth=[0,0,0,0,0,1,0,0,0,0,0,0,1,0]
const diffracted=[-1,0,0,0,.25,.25,0,0,0,-.5,0,0,.5,0]
const other=[...diffracted]
other[8]=.5
other[9]=0
const a=point(72000,22,36,.2,[zeroth,diffracted])
const b=point(68000,22,36,.25,[zeroth])
const c=point(72000,18,36,.22,[zeroth])
const d=point(72000,22,40,.35,[zeroth])
const spectra=[a,b,c,d]
const config={px:84000,py:84000,pol:'p',dx:3000}
const now=snapshot(config,{spectra,maps:{Q:[]}})
const ref=snapshot(config,{harmonics:49,spectra:[
 point(68000,22,36,.25,[zeroth,diffracted]),point(72000,22,36,.201,[other,zeroth])
]})
assert(!('maps' in now))
assert.deepEqual(section(spectra,a,'wavelength'),[b,a])
assert.deepEqual(section(spectra,a,'theta'),[c,a])
assert.deepEqual(section(spectra,a,'phi'),[a,d])
const changingAngle={...b,row:{...b.row,theta:20}}
assert.deepEqual(section([a,changingAngle],a,'wavelength',true),[changingAngle,a])
assert.deepEqual(section([a,changingAngle],a,'wavelength'),[a])
assert.equal(compare(now,{...ref,spectra:[{...a,planes_nm:[-36000.00000000001,72000]}]}).matches.size,1)
assert.equal(signal(diffracted,'Rp').phase,-90)
assert.equal(signal(diffracted,'Rs').phase,null)
assert.equal(signal(diffracted,'Tp').magnitude,.5)

const {matches,maxA,maxS,incomplete}=compare(now,ref)
assert.equal(matches.size,2)
assert.equal(incomplete,1)
assert.equal(maxA.point,a)
assert(Math.abs(maxA.delta+.1)<1e-12)
assert.equal(maxS.key,'-1,0')
assert.equal(maxS.channel,'Rp')
// Both amplitudes have modulus 0.5. The 90 degree rotation is detectable.
assert(Math.abs(maxS.magnitude-Math.SQRT1_2)<1e-12)
const read=view=>trace([b,a,c],'wavelength',view,'-1,0','Rp',matches).rows
assert.deepEqual(read('phase'),[[68000,null],[72000,-90],[72000,null]])
assert.deepEqual(read('order')[0],[68000,null,null])
assert.deepEqual(read('order')[1],[72000,.25,.25])
assert.deepEqual(read('complex')[1],[72000,0,-.5])
assert.deepEqual(read('amplitude')[1],[72000,.5])
assert.deepEqual(read('difference')[1],[72000,-.5,-.5,Math.hypot(.5,.5)])
assert.deepEqual(read('balance')[2],[72000,null,null,null])
assert.equal(read('balance')[1][3],maxA.delta)
const {header,rows}=comparisonRows(now,ref,matches)
assert.equal(rows.length,12)
assert(rows.every(r=>r.length===header.length))
const line=rows.find(r=>r[header.indexOf('channel')]==='Rp'&&r[header.indexOf('m')]===-1)
assert.equal(line[header.indexOf('abs_delta')],maxS.magnitude)
assert.equal(line[header.indexOf('delta_A_pp')],maxA.delta)
for(const patch of [{pol:'s'},{px:42000},{py:84001},{spectra:[a,a]},
 {spectra:[{...a,planes_nm:[-36000,72001]}]},{spectra:[{...a,row:{...a.row,wavelength:72001}}]}]){
 const result=compare(now,{...ref,...patch})
 assert(result.reason)
 assert.equal(result.matches.size,0)
}
console.log('Floquet spectrum: three axes, cutoffs, port matching, phase, complex residuals and CSV OK')
