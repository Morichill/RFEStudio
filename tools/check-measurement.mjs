import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {compareMeasurement,makeReference,measurementCSV,validReference} from '../app/ui/measurement.js'
import {c0,coordinate,fromWavelength} from '../app/ui/spectralUnits.js'

const near=(a,b,tol=1e-12)=>assert(Math.abs(a-b)<tol,`${a} != ${b}`)
const config={px:27000,py:27000,dx:1000,pol:'s'}
const spec=(nm,theta=60,orders=null)=>({
 row:{wavelength:nm,theta,phi:0,R:0,T:1,A:0},
 planes_nm:[-10000,50000],orders:orders||[[0,0,theta,0,0,1,0,0,0,0,1,0,0,0]]
})
const sample=(rows,ports=2)=>({
 rows,ports,z0_ohm:ports===1?[50]:[50,50],
 columns:['frequency_hz','S11_re','S11_im','S21_re','S21_im']
})
const a=spec(120000),b=spec(60000)
const ref=makeReference(config,{spectra:[b,a,spec(90000,10)],harmonics:25},a)
assert(validReference(ref))
assert.deepEqual(ref.points.map(p=>p.nm),[120000,60000])
assert.throws(()=>makeReference(config,{spectra:[a,a]},a))
for(const patch of [{pol:'x'},{points:[]},{points:[...ref.points].reverse()},{planes:[0,0]},
 {points:[{...ref.points[0],r:['nan',0]}]},{version:2}]){
 assert(!validReference({...ref,...patch}))
}
near(coordinate(c0,'cm'),.01)
near(coordinate(1e12,'GHz'),1000)
near(coordinate(1e12,'um'),299.792458)
near(fromWavelength(1e4,'cm'),1000)
near(fromWavelength(299792.458,'THz'),1)
assert.equal(coordinate(0,'nm'),null)
assert.equal(coordinate(0,'GHz'),0)
assert.throws(()=>coordinate(-1,'GHz'))
const f=c0*1e9/120000
// Empty cell, theta = 60°, z distance 60 µm. VNA phase -π/2 and -π.
const blank=sample([[f,0,0,0,-1],[2*f,0,0,-1,0]])
const comparison=compareMeasurement(ref,blank)
assert.equal(comparison.matched,2)
near(comparison.r.rms,0)
near(comparison.t.rms,0)
near(comparison.t.max,0)
assert.equal(comparison.points[0].r.phase,null)
near(comparison.points[0].t.phase,0)
near(compareMeasurement(ref,blank,{through:'air'}).t.max,2)
near(compareMeasurement(ref,blank,{convention:'solver'}).t.max,2)
const one=sample([[f,.6,.8]],1)
const oneResult=compareMeasurement(ref,one)
assert.equal(oneResult.t,null)
assert.equal(oneResult.points[0].fileBalance,null)
assert.equal(oneResult.counts.outside,1)
near(oneResult.r.rms,1)
const order00=[0,0,0,0,.26,.25,.1,0,0,.5,0,.4,.3,0]
const cross=spec(120000,0,[[-1,0,0,0,.02,.08,0,0,0,0,0,0,0,0],order00])
Object.assign(cross.row,{R:.28,T:.33,A:.39})
const p=makeReference({...config,pol:'p'},{spectra:[cross]},cross)
near(p.points[0].cross,.17)
near(p.points[0].diffracted,.1)
const exact=sample([[f,0,-.5,.3,0]])
const projection=compareMeasurement(p,exact,{through:'air'})
near(projection.points[0].fileBalance,.66)
near(projection.points[0].calcBalance,.66)
near(projection.points[0].r.norm,0)
near(projection.points[0].t.norm,0)
near(compareMeasurement(p,sample([[f,.5,0]],1)).points[0].r.phase,90)
const distant=sample([[f*.98,0,0,0,1],[f*1.02,0,0,0,1]])
assert.equal(compareMeasurement(ref,distant).counts.off_grid,1)
assert.equal(compareMeasurement(ref,distant,{interpolate:true}).counts.gap,1)
const freeSpace=sample([.99,1.01].map(x=>[x*f,0,0,Math.cos(x*Math.PI/2),-Math.sin(x*Math.PI/2)]))
const interp=compareMeasurement(ref,freeSpace,{interpolate:true,gapPercent:3})
assert.equal(interp.counts.interpolated,1)
assert.equal(interp.counts.outside,1)
near(interp.t.rms,0)
const duplicate=sample([[f*(1-1e-11),.5,0],[f*(1+1e-11),.3,0]],1)
assert.equal(compareMeasurement(ref,duplicate).counts.ambiguous,1)
for(const [file,out] of [[blank,comparison],[one,oneResult],[freeSpace,interp]]){
 const {header,rows}=measurementCSV(ref,file,out)
 assert.equal(new Set(header).size,header.length)
 assert.equal(rows.length,2)
 assert(rows.every(r=>r.length===header.length))
 if(!out.two)assert.equal(rows[0][header.indexOf('file_port_residual')],null)
}
if(process.argv.length===4){
 const analysis=JSON.parse(readFileSync(process.argv[2]))
 const file=JSON.parse(readFileSync(process.argv[3]))
 const spectra=analysis.spectra
 const model=makeReference({...config,px:24000,py:24000},{...analysis},spectra[0])
 const result=compareMeasurement(model,file)
 assert.equal(result.matched,31)
 assert(result.t.max<1e-10&&result.r.max<1e-10)
 console.log('Standard film',result.matched,'points, max |Δr|',result.r.max,'max |Δt|',result.t.max)
}
console.log('Measurement: SI units, port phase, diffraction, single port, interpolation, gaps and CSV OK')
