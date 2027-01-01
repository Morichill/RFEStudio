import assert from 'node:assert/strict'
import {nearestPoint,envelopeRows} from '../app/ui/chartData.js'

function brute(a,x){
 let best=0
 for(let i=1;i<a.length;i++)if(Math.abs(a[i][0]-x)<Math.abs(a[best][0]-x))best=i
 return best
}
for(const a of [[[2]],[[1],[2],[4]],[[5],[4],[2]],[[1],[1],[2]],[[1],[4],[2]]]){
 const find=nearestPoint(a)
 for(let x=-1;x<=7;x+=.25)assert.equal(find(x),brute(a,x))
}
const dense=Array.from({length:100000},(_,i)=>[i*i/1e9,Math.sin(.002*i),Math.cos(.002*i)])
dense[5013][2]=-8
dense[5014][1]=12
dense[5015][1]=null
dense[5017][1]=null
for(let i=5101;i<=5147;i++)dense[i][2]=null
const reduced=envelopeRows(dense,800)
assert(reduced.length<8000)
for(const i of [0,5013,5014,5015,5016,5017,5018,5100,5101,5147,5148,99999])
 assert(reduced.includes(dense[i]))
assert(reduced.every((r,i)=>!i||r[0]>reduced[i-1][0]))
const shuffled=[...dense.slice(0,200)].reverse()
assert.equal(envelopeRows(shuffled,10),shuffled)
const find=nearestPoint(dense)
for(const i of [0,17,5201,49999,99999])assert.equal(find(dense[i][0]),i)
console.log('Full resolution cursor, isolated samples, extrema and gaps OK.',dense.length,'→',reduced.length)
if(process.argv.includes('--bench')){
 const inputs=Array.from({length:500},(_,i)=>dense[(i*7919)%dense.length][0])
 function measure(f){
  const t=performance.now()
  const indices=inputs.map(f)
  return {ms:performance.now()-t,indices}
 }
 const linear=measure(x=>brute(dense,x)),binary=measure(find)
 assert.deepEqual(linear.indices,binary.indices)
 console.log('500 queries on 100k rows, ms. Linear',linear.ms.toFixed(2),'binary',binary.ms.toFixed(2))
}
