// Run with Node 22+ from a checkout. Does not require a browser or a solver.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {compare,comparisonRows,section,signal,snapshot,trace} from '../app/ui/floquetSpectrum.js'
import {rephase,vacuumWaveNumber} from '../app/ui/floquetPhase.js'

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
const transport=snapshot({...config,depth:36000},{harmonics:49,spectra:[a]})
const planes=[-12000,50000]
const shifted=rephase(a,planes,transport)
const k0=2*Math.PI*Math.cos(22*Math.PI/180)/72000
assert(Math.abs(shifted.orders[0][12]-1)<1e-14)
assert(Math.abs(shifted.orders[0][13])<1e-14)
const k1=vacuumWaveNumber(a,transport,-1,0)
const phase=(k0+k1)*(-36000-planes[0])
assert(Math.abs(shifted.orders[1][8]-.5*Math.sin(phase))<1e-14)
assert(Math.abs(shifted.orders[1][9]+.5*Math.cos(phase))<1e-14)
assert.equal(shifted.orders[1][4],a.orders[1][4])
const shiftedNow=snapshot({...config,depth:36000},{harmonics:49,spectra:[shifted]})
assert.equal(compare(shiftedNow,transport).matches.size,0)
const aligned=compare(shiftedNow,transport,true)
assert.equal(aligned.matches.size,1)
assert.equal(aligned.shifted,1)
assert.equal(aligned.maxS.magnitude,0)
assert.equal(comparisonRows(shiftedNow,transport,aligned.matches).rows[0].at(-1),'vacuum')
const invalid={...shifted,planes_nm:[-12000,34000]}
assert.equal(compare({...shiftedNow,spectra:[invalid]},transport,true).failed,1)
const lattice={...transport,solver:'Meep',step:3000}
const sample={...a,yee_courant:.45}
const refWave=vacuumWaveNumber(sample,lattice,0,0)
const distance=77.3
const p=rephase(sample,[a.planes_nm[0]-distance,a.planes_nm[1]],lattice)
assert.equal(p.phase_method,'Yee')
assert(refWave>0&&Math.abs(refWave-k0)>1e-10)
assert.throws(()=>rephase(a,planes,lattice),/Куранта/)
if(process.argv.length===3){
 const {samples}=JSON.parse(readFileSync(process.argv[2]))
 assert.equal(samples.length,4)
 for(const {solver,pol,first,second} of samples){
  const before=snapshot(first.config,first.analysis)
  const after=snapshot(second.config,second.analysis)
  const old=before.spectra[0],current=after.spectra[0]
  // Compare as if the two files had claimed equal planes, for the control only.
  const unshifted=compare(after,{...before,spectra:[{...old,planes_nm:current.planes_nm}]})
  const recovered=compare(after,before,true)
  assert(recovered.maxS.magnitude<unshifted.maxS.magnitude)
  if(solver==='RCWA')assert(recovered.maxS.magnitude<1e-12)
  console.log(solver,pol,'max complex residual:',
   unshifted.maxS.magnitude.toExponential(6),'→',recovered.maxS.magnitude.toExponential(6))
 }
}
console.log('Floquet spectrum: three axes, cutoffs, port matching, phase, complex residuals and CSV OK')
