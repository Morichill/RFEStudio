import assert from 'node:assert/strict'
import {ensemble} from '../app/ui/ensemble.js'
let run=0
const input=(x,p)=>'window;step;time_s;x_m;y_m;z_m;dx_m;dy_m;dz_m;Txx_K;Tyy_K;Tzz_K;P_parallel_Pa;P_perp_Pa;anisotropy;N_eff;pic_seed;pic_initial_seed\n'+
 '1;2;3;0;0;0;1;1;1;'+[x,x,x,p,1,.5,20,++run,run+100].join(';')
const data=ensemble()
data.add(input(1,2))
assert.throws(()=>data.result())
data.add(input(3,6))
assert.deepEqual(data.result().rows[0].slice(9),[2,2,1,4,2,1,0,.5,0,'',''])
data.add(input(2,''))
assert.deepEqual(data.result().rows[0].slice(12,14),['',''])
const dup=ensemble(),same=input(1,2)
dup.add(same)
assert.throws(()=>dup.add(same))
const other=ensemble()
other.add(input(1,2))
other.add(input(1,2).replace('1;2;3','1;2;4'))
assert.throws(()=>other.result())
console.log('Independent-run statistics OK')

function mesh(seed,n){
 const head=input(0,0).split('\n')[0]+',agyrotropy_Q,electron_weight,base_dx_m,base_dy_m,base_dz_m'.replaceAll(',',';')
 const rows=[head]
 for(let x=0;x<n;x++)for(let y=0;y<n;y++)for(let z=0;z<n;z++){
  const t=2*(x+.5)/n,w=t/(n**3)
  rows.push([1,0,0,(x+.5)/n,(y+.5)/n,(z+.5)/n,1/n,1/n,1/n,t,t,t,t,3*t,.2,4,seed,seed+100,.25,w,1,1,1].join(';'))
 }
 return rows.join('\n')
}
const base=ensemble(true)
base.add(mesh(1,1))
base.add(mesh(2,2))
const {rows}=base.result()
assert.equal(rows.length,1)
// Fine leaves have mean T=1.25 weighted by electrons, P_parallel=1 by volume.
assert.deepEqual(rows[0].slice(9),[2,1.125,.125,1,0,3,0,.2,0,.25,0,1,0])
assert.throws(()=>ensemble(true).add(mesh(1,2).split('\n').slice(0,-1).join('\n')))
assert.throws(()=>ensemble(true).add(mesh(1,2)+'\n'+mesh(1,1).split('\n')[1]))
console.log('Conservative AMR comparison OK')
