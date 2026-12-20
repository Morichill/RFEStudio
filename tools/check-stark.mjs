// Run with Node.js 22+ from any working directory.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {parseStark} from '../app/ui/stark.js'

const demo=readFileSync(new URL('../media/stark-demo.tsv',import.meta.url),'utf8')
const rows=parseStark(demo,1)
assert.equal(rows.length,5)
assert.deepEqual(rows[2],[1,1e16,12500,160000,40,1e20])
assert.deepEqual(parseStark('1e16 12500 10000 0.1 2e18',1),[[1,1e16,12500,10000,.1,2e18]])
assert.throws(()=>parseStark('1e16 12500 10000 0.1 -3',1))
const compact='N;lambda;T;We\r\n1D16;12500;15000;0.3\r\n1D16;12500;5000;0.1'
assert.deepEqual(parseStark(compact,2),[[2,1e16,12500,5000,.1],[2,1e16,12500,15000,.3]])
assert.deepEqual(parseStark('1e16 12500 10000 0.1',3),[[3,1e16,12500,10000,.1]])
for(const invalid of ['# empty','1e16 12500 10000 -1',demo+demo,
                      demo+'2e16 12500 6000 0.1',demo+'1e16 12100 6000 0.1']){
 assert.throws(()=>parseStark(invalid,1))
}
assert.throws(()=>parseStark(demo,0))
console.log('STARK-B text import OK')
