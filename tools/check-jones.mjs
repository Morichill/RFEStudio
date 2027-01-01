// Node 22+. Pure postprocessing tests, with optional live RCWA analysis on stdin.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {jonesSource,jonesResponse,jonesRows,jonesCurve,jonesLimitRows} from '../app/ui/jones.js'

const near=(x,y,tol=3e-14)=>assert.ok(Math.abs(x-y)<tol,`${x} ≠ ${y}`)
const vector=(actual,expected)=>expected.forEach((v,i)=>near(actual[i],v))
const zero=Array(8).fill(0)
const I=[1,0,0,0,0,0,1,0]
const order=(m,r,t)=>[m,0,...r,...t]
const sample=(...jones)=>({row:{case:1,wavelength:600,theta:10,phi:30},planes_nm:[-90,140],
 orders:jones.map(([m,n])=>[m,n,m?40:10,m?-145:30]),jones})
const plus=jonesSource(1,1,0),circular=jonesSource(1,1,90)
const plane=sample(order(0,zero,I))
for(const bad of [[0,0,0],[-1,0,0],[1,0,361],[Infinity,0,0],[0,NaN,0],[0,1,NaN]]){
 assert.throws(()=>jonesSource(...bad),RangeError)
}
near(jonesSource(1.7e308,1.7e308,0).p,Math.SQRT1_2)
vector(jonesResponse(plane,plus).orders[0].t,[1,0,1,0])
vector(jonesResponse(plane,circular).orders[0].t,[1,0,0,1])
vector(jonesResponse(plane,jonesSource(1,1,-90)).orders[0].t,[1,0,0,-1])
vector(jonesResponse(plane,null).orders[0].t,[1,0,0,0])
assert.equal(jonesResponse(plane,plus).best,null)

// Quarter wave plate. A positive 90° retardance sends +45° to V/I=+1.
const plate=sample(order(0,zero,[1,0,0,0,0,0,0,1]))
vector(jonesResponse(plate,plus).orders[0].t,[1,0,0,1])
vector(jonesResponse(plate,circular).orders[0].t,[1,0,-1,0])

// A rank-one ideal polarizer removes half the power of unpolarized light.
const polarizer=sample(order(0,zero,[1,...zero.slice(1)]))
const mixed=jonesResponse(polarizer,null)
vector(mixed.orders[0].t,[.5,.5,0,0])
near(mixed.A,.5)
near(mixed.min,0)
near(mixed.max,1)
near(mixed.best.p,1)
near(jonesResponse(polarizer,mixed.best).A,1)

// A circular null in transmission and a reflected -1 order. The sign of
// the optimum phase depends on using conj(s)*p for the off-diagonal entry.
const splitter=sample(order(0,zero,[.5,0,0,.5,0,0,0,0]),order(-1,I.map(v=>.5*v),zero))
const split=jonesResponse(splitter,null)
near(split.best.phase,90)
near(split.R,.25)
near(split.T,.25)
near(split.A,.5)
near(split.min,.25)
near(split.max,.75)
near(jonesResponse(splitter,split.best).A,.75)
near(jonesResponse(splitter,jonesSource(1,1,-90)).A,.25)

// A family of complex matrices covers both branches of the eigenvector formula.
for(let k=1;k<=50;k++){
 const v=Array.from({length:16},(_,i)=>.20*Math.sin(k*i+.4*i*i))
 const s=sample([0,0,...v])
 const {best,min,max,A}=jonesResponse(s,null)
 near(A,(min+max)/2)
 near(jonesResponse(s,best).A,max)
 near(jonesResponse(s,jonesSource(best.p,best.s,best.phase+180)).A,min)
 for(let deg=0;deg<360;deg+=15){
  const test=jonesResponse(s,jonesSource(k,51-k,deg))
  assert.ok(test.A>=min-1e-14&&test.A<=max+1e-14)
  for(const [i,q,u,v] of [test.orders[0].r,test.orders[0].t])near(i,Math.hypot(q,u,v))
 }
}

function checkCSV(analysis,source){
 const [header,...rows]=jonesRows(analysis,source)
 assert.equal(rows.length,analysis.spectra.reduce((n,s)=>n+s.jones.length,0))
 assert.equal(header.length,46)
 assert.equal(new Set(header).size,header.length)
 for(const row of rows){
  assert.equal(row.length,header.length)
  assert.equal(row[header.indexOf('input')],source?'coherent':'unpolarized')
  if(!source)assert.equal(row[header.indexOf('p_minus_s_deg')],undefined)
 }
 return rows
}
const table={jones_columns:Array.from({length:18},(_,i)=>'c'+i),spectra:[plane,splitter]}
checkCSV(table,null)
const rows=checkCSV(table,circular)
vector(rows.at(-1).slice(18,22),[40,-145,-1,0])
vector(rows.at(-1).slice(-8),[.25,0,0,.25,0,0,0,0])

// Follow the same section and the ascending abscissa of the main plot,
// including fixed transverse k (the polar angle then varies with wavelength).
const shifted={...splitter,row:{...splitter.row,wavelength:750}}
const oblique={...polarizer,row:{...polarizer.row,theta:20,case:2}}
const fixedK={...polarizer,row:{...polarizer.row,wavelength:900,theta:31}}
const sweep={spectra:[oblique,shifted,plane,fixedK]}
const chart=(axis,unit='nm',fixed=false)=>jonesCurve(sweep,plane,circular,axis,unit,fixed)
const angular=chart('theta')
vector(angular.points.map(p=>p.x),[10,20])
vector(angular.points.map(p=>p.max),[0,1])
const spectral=chart('wavelength','THz')
assert.equal(spectral.points[0].sample,shifted)
near(spectral.points[0].x,299792458/750000,1e-12)
near(spectral.points[0].A,.75)
const limits=chart('wavelength','um',true)
vector(limits.points.map(p=>p.x),[.6,.75,.9])
const [header,...data]=jonesLimitRows(limits)
assert.equal(header[0],'x_um')
assert.equal(data.length,3)
assert.ok(data.every(row=>row.length===header.length))
vector(data.map(row=>row[header.indexOf('A_max')]),[0,.75,1])
vector(data.map(row=>row[header.indexOf('A_min')]),[0,.25,0])
vector(data.map(row=>row[header.indexOf('p_minus_s_deg')]),[90,90,90])
console.log('Jones · Stokes, loss bounds, optimum polarization, spectra and CSV passed')

if(process.argv.includes('--stdin')){
 const analysis=JSON.parse(readFileSync(0,'utf8').replace(/^\uFEFF/,''))
 const source=analysis.incident_polarization==='s'?jonesSource(1,0,0):jonesSource(0,1,0)
 checkCSV(analysis,source)
 for(const point of analysis.spectra){
  const {R,T,A,best,max}=jonesResponse(point,source)
  vector([R,T,A],[point.row.R,point.row.T,point.row.A])
  if(best)near(jonesResponse(point,best).A,max)
 }
 const center=analysis.spectra[Math.floor(analysis.spectra.length/2)]
 const {R,T,A,min,max,best}=jonesResponse(center,source)
 console.log(analysis.coefficient_device,analysis.spectra.length,'points',center.row.wavelength,'nm',
  center.row.theta,'deg',center.jones.length,'orders',{R,T,A,min,max,best})
}
