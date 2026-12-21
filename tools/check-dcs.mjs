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
console.log('DCS import OK')
