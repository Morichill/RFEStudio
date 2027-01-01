// Browser-free checks for calibration controls and full precision RI export.
import assert from 'node:assert/strict'
import {statfsSync} from 'node:fs'
import {freemem} from 'node:os'

globalThis.window={}
const {calibrationControls,calibrationOutput,mountCalibration,serializeTouchstone}=
 await import('../app/ui/portCalibration.js')

const columns=['frequency_Hz','S11_re','S11_im','S21_re','S21_im','R','S12_re','S12_im','S22_re','S22_im']
const result={
 ports:2,columns,z0_ohm:[75,25],
 calibration:{delay_ns:[1.25,-.1],original_z0_ohm:[50,50],z0_ohm:[75,25]},
 rows:[[1e9,0,-.2,.3,.4,null,-.5,.6,-.7,.8],
       [1e9+Number.EPSILON*1e9,1.0000000000000002,.2,-.3,.4,null,.5,-.6,.7,-.8]]
}
const ts=serializeTouchstone(result)
assert.equal(ts.name,'rf-spectrum.ts')
assert.match(ts.text,/\[Version\] 2\.0\n# Hz S RI R 75\n\[Number of Ports\] 2\n/)
assert.match(ts.text,/\[Two-Port Data Order\] 21_12\n\[Number of Frequencies\] 2\n\[Reference\] 75 25\n/)
assert.match(ts.text,/\[End\]\n$/)
const network=ts.text.split('[Network Data]\n')[1].split('\n')
for(let i=0;i<result.rows.length;i++){
 assert.deepEqual(network[i].split(' ').map(Number),result.rows[i].filter(v=>v!==null))
}
const equal={...result,z0_ohm:[50,50],calibration:null}
assert.equal(serializeTouchstone(equal).name,'rf-spectrum.s2p')
assert.doesNotMatch(serializeTouchstone(equal).text,/\[Reference\]|Applied/)
const one=serializeTouchstone({...equal,z0_ohm:[50],ports:1})
assert.equal(one.name,'rf-spectrum.s1p')
assert.match(one.text,/# Hz S RI R 50\n1000000000 0 -0.2\n/)
assert.match(serializeTouchstone({...equal,z0_ohm:[50],ports:1,rows:[[1,-.5,-0]]}).text,/1 -0.5 -0\n/)
for(const bad of [{rows:[result.rows[0],result.rows[0]]},{rows:[[NaN]]},{z0_ohm:[50,0]},
                  {rows:[result.rows[0].slice(0,9)]},{columns:columns.slice(0,8)}]){
 assert.throws(()=>serializeTouchstone({...result,...bad}))
}

// Stub only elements present in the markup. Disabled fields still carry values
// when the caller locks the panel just before the request.
const markup=calibrationControls()+calibrationOutput()
const nodes=new Map()
for(const [,id] of markup.matchAll(/id="([^"]+)"/g)){
 assert(!nodes.has(id))
 nodes.set('#'+id,{validity:{badInput:false},get valueAsNumber(){
  return this.value===''?NaN:Number(this.value)
 }})
}
const get=id=>nodes.get('#rf-'+id)
const ui=mountCalibration({querySelector:selector=>nodes.get(selector)})
assert.equal(ui.read(),undefined)
assert(get('ports-fields').disabled&&get('ports-save').disabled)
get('ports-enable').checked=true
get('ports-enable').onchange()
assert(!get('ports-fields').disabled&&!get('ports-active').hidden)
get('tau1').value='1.25'
get('tau2').value='-0.1'
get('zref1').value='75'
get('zref2').value='25'
ui.busy(true)
assert.deepEqual(ui.read(),{delay_ns:[1.25,-.1],z0_ohm:[75,25]})
ui.show(result)
assert(get('ports-save').disabled)
ui.busy(false)
assert(!get('ports-save').disabled)
get('ports').oninput()
assert(get('ports-status').textContent.length)
get('zref2').value='0'
assert.throws(()=>ui.read())
get('zref2').value=''
get('zref2').validity.badInput=true
assert.throws(()=>ui.read())
get('zref2').validity.badInput=false
assert.deepEqual(ui.read().z0_ohm,[75,null])
get('tau2').value=''
assert.throws(()=>ui.read())
ui.reset('new.S1P')
assert.equal(ui.read(),undefined)
assert(get('port-2').hidden&&get('ports-save').disabled&&!get('ports').open)
assert(get('ports-active').hidden)
assert(!get('ports-save').onclick&&!get('ports-note').textContent&&!get('ports-status').textContent)
get('ports-enable').checked=true
assert.deepEqual(ui.read(),{delay_ns:[0],z0_ohm:[null]})
ui.reset('new.ts')
assert(!get('port-2').hidden)
get('ports-enable').checked=true
assert.deepEqual(ui.read(),{delay_ns:[0,0],z0_ohm:[null,null]})

if(process.argv.includes('--large')){
 const {bavail,bsize}=statfsSync('.')
 assert(freemem()>640*2**20&&bavail*bsize>256*2**20,'Недостаточно свободной памяти или места на диске')
 const long=-1.0000000000000002e-6
 assert.equal(String(long).length,25)
 const rows=Array.from({length:100000},(_,i)=>[-long+i*Number.EPSILON*1e-6,...Array(9).fill(long)])
 const bytes=Buffer.byteLength(serializeTouchstone({...result,rows}).text)
 assert(bytes>22*2**20&&bytes<24*2**20)
 console.log('100 000 frequencies, 8 × 25-character S components, '+bytes+' bytes')
}
console.log('Touchstone RI export and port controls OK')
