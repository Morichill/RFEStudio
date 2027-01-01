// Keep the full resolution for the readout, even if the polyline is reduced.
// The general-purpose chart also accepts unordered parameter sweeps.
export function nearestPoint(rows){
 const ordered=rows.every((r,i)=>!i||r[0]>rows[i-1][0])
 if(!ordered)return x=>{
  let best=0
  for(let i=1;i<rows.length;i++)
   if(Math.abs(rows[i][0]-x)<Math.abs(rows[best][0]-x))best=i
  return best
 }
 return x=>{
  let l=0,h=rows.length
  while(l<h){
   const mid=(l+h)>>>1
   if(rows[mid][0]<x)l=mid+1
   else h=mid
  }
  if(!l)return 0
  return l===rows.length||x-rows[l-1][0]<=rows[l][0]-x?l-1:l
 }
}

// Keep both ends and every channel extremum in each horizontal pixel.
// Retain missing-value edges so that a gap never becomes a connecting line.
export function envelopeRows(rows,pixels){
 if(!(pixels>=1)||rows.length<=4*pixels)return rows
 const x0=rows[0][0],span=rows.at(-1)[0]-x0
 if(!(span>0)||rows.some((r,i)=>i&&r[0]<rows[i-1][0]))return rows
 const keep=new Uint8Array(rows.length)
 const bucket=i=>Math.floor((rows[i][0]-x0)/span*pixels)
 let start=0
 while(start<rows.length){
  const b=bucket(start)
  let end=start+1
  while(end<rows.length&&bucket(end)===b)end++
  keep[start]=keep[end-1]=1
  for(let c=1;c<rows[start].length;c++){
   let min=start,max=start
   for(let j=start+1;j<end;j++){
    const y=rows[j][c]
    if((y==null)!==(rows[j-1][c]==null))keep[j-1]=keep[j]=1
    if(y==null)continue
    if(rows[min][c]==null||y<rows[min][c])min=j
    if(rows[max][c]==null||y>rows[max][c])max=j
   }
   keep[min]=keep[max]=1
  }
  start=end
 }
 return rows.filter((_,i)=>keep[i])
}
