import assert from 'node:assert/strict'
import {ensemble} from '../app/ui/ensemble.js'
let run=0
const input=(x,p)=>'window;step;time_s;x_m;y_m;z_m;dx_m;dy_m;dz_m;Txx_K;Tyy_K;Tzz_K;P_parallel_Pa;P_perp_Pa;anisotropy;N_eff;pic_seed;pic_initial_seed\n'+
 '1;2;3;0;0;0;1;1;1;'+[x,x,x,p,1,.5,20,++run,run+100].join(';')
const data=ensemble()
data.add(input(1,2))
assert.throws(()=>data.result())
data.add(input(3,6))
assert.deepEqual(data.result().rows[0].slice(9),[2,2,1,4,2,1,0,.5,0])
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
