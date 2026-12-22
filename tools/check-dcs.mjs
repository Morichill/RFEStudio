import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {parseDCS} from '../app/ui/dcs.js'

const text=readFileSync(new URL('../examples/electron-dcs.csv',import.meta.url),'utf8')
const rows=parseDCS(text)
assert.equal(rows.length,6)
assert.deepEqual(rows[1],[1,4,0.1,90,1e-21])
for(const delimiter of [';', ' ', '\t'])assert.deepEqual(parseDCS(text.replaceAll(',',delimiter)),rows)
for(const bad of ['',text+text,text.replace('0.1,90','0.1,91'),text.replace('90,1e','90,-1e'),
                  text.replace('0.1,90','0.1,,90'),text.replaceAll('1,4','1,5')]){
 assert.throws(()=>parseDCS(bad))
}
const resolved=rows.map(r=>[r[0],2,...r.slice(2),1])
assert.deepEqual(parseDCS(resolved.map(r=>r.join(',')).join('\n')),resolved)
assert.throws(()=>parseDCS(rows.map(r=>[...r,1].join(',')).join('\n')))
const levels=resolved.map(r=>[...r.slice(0,5),0,8000])
assert.deepEqual(parseDCS(levels.map(r=>r.join(',')).join('\n')),levels)
assert.throws(()=>parseDCS(levels.map(r=>[...r.slice(0,5),9000,8000].join(',')).join('\n')))
console.log('DCS import OK')
