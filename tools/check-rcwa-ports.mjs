import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {specularTouchstone} from '../app/ui/rcwaPorts.js'
const pt=(wavelength,theta)=>({
 row:{wavelength,theta,phi:25},planes_nm:[-100,200],
 two_port:{z0_ohm:{s:375,p:377},s:[.1,.2,.3,.4,.5,.6,.7,.8],p:[.8,.7,.6,.5,.4,.3,.2,.1]}
})
const analysis={spectra:[pt(600,0),pt(550,4),pt(700,0)]}
const result=specularTouchstone(analysis,analysis.spectra[0],'p')
assert.equal(result.filename,'rcwa-specular-p.s2p')
assert.equal(result.count,2)
const lines=result.text.split('\n').filter(line=>line&&!line.startsWith('!'))
assert.equal(lines[0],'# Hz S RI R 377')
const values=lines.slice(1).map(l=>l.trim().split(/\s+/).map(Number))
assert(values[0][0]<values[1][0])
assert.deepEqual(values[0].slice(1),[.8,.7,.6,.5,.4,.3,.2,.1])
assert.throws(()=>specularTouchstone(analysis,analysis.spectra[0],'TM'))
analysis.spectra.at(-1).planes_nm[0]=-201
assert.throws(()=>specularTouchstone(analysis,analysis.spectra[0],'s'),/плоскости/i)
if(process.argv.length===4){
 const samples=JSON.parse(readFileSync(process.argv[2]))
 const fixture=specularTouchstone(samples,samples.spectra[0],'s')
 writeFileSync(process.argv[3],fixture.text,{flag:'wx'})
 console.log('Saved',fixture.count,'points to re-import from RCWA')
}
console.log('Complete two-port data, frequency order and fixed geometry verified')
