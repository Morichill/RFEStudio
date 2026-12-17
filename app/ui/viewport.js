/*
 * Orthographic optics viewport. World coordinates follow the calculation:
 * +z points into the sample, x,y are the cell axes. A 2D canvas is enough
 * for these analytically projected solids. The stack and the disjoint
 * periodic cells can be drawn in depth order without a GPU depth buffer.
 */
const PI = Math.PI, TAU = 2*PI, FONT = '"Segoe UI", Arial, sans-serif';
const clamp = (x,l,h) => Math.min(h,Math.max(l,x));
const pos = (x,d=1) => Number.isFinite(+x) && +x>0 ? +x : d;
const sq = (a,b) => Math.hypot(a[0]-b[0],a[1]-b[1]);
const fmt = x => (+x).toLocaleString('ru-RU',{maximumFractionDigits:2});
const nm = x => fmt(x)+' нм';
const COLORS={r:'#49d9fb',t:'#ffbd65',source:'#dceaff'};
const MONITORS={r:'Отражение',t:'Прохождение',source:'Источник'};
const PALETTE=['#68c9e6','#99e2cc','#8cacee','#a69aea','#e7b37f','#6ad9bf'];

function color(c,k=1,opacity=1){
  const n = parseInt(c.slice(1),16);
  const channel = shift => {
    const v=n>>shift&255;
    return Math.round(k>1 ? v+(255-v)*(k-1) : v*k);
  };
  return 'rgba('+[channel(16),channel(8),channel(0),opacity].join(',')+')';
}
function poly(pts,close=true){
  const path = new Path2D();
  path.moveTo(...pts[0]);
  for(let i=1;i<pts.length;i++) path.lineTo(...pts[i]);
  if(close)path.closePath();
  return path;
}
function disc(x,y,r){
  const path=new Path2D();
  path.arc(x,y,r,0,TAU); return path;
}
function mid(a,b){return [(a[0]+b[0])/2,(a[1]+b[1])/2]}
function coords(a,b,t){return [a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])]}
function cross(a,b,c){return (b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1])}

// Axis-aligned half widths in world units after rotating about +Z.
export function halfExtents(layer){
  if(!layer || layer.shape==='film')return [0,0];
  const u=((layer.angle||0)%360)*PI/180, r=layer.x/2;
  const abs=x=>Math.abs(x)<1e-15?0:Math.abs(x);
  const c=abs(Math.cos(u)),s=abs(Math.sin(u));
  if(layer.shape==='ellipse')return [Math.hypot(r*c,layer.y*s/2),Math.hypot(r*s,layer.y*c/2)];
  const h=['square','pyramid'].includes(layer.shape)?r*(c+s):r;
  return [h,h];
}

export function createViewport(container, onSelect=()=>{}, onMove=null, overlay=null){
  const canvas=document.createElement('canvas');
  canvas.style.cssText='display:block;width:100%;height:100%;position:absolute;inset:0;touch-action:none;user-select:none;cursor:grab';
  if(getComputedStyle(container).position==='static') container.style.position='relative';
  container.prepend(canvas);
  canvas.setAttribute('role','img');
  const ctx=canvas.getContext('2d',{alpha:false});
  let project,selection,planes=true,array=true,hover=null,raf=0,drag=null;
  let az=0.56,el=.405,zoom=1,panX=0,panY=0;
  let w=0,h=0,ratio=1,frame=null,hits=[];
  const request = ()=>{ if(!raf)raf=requestAnimationFrame(draw); };
  function resize(){
    const rect=canvas.getBoundingClientRect();
    w=rect.width; h=rect.height;
    ratio=clamp(window.devicePixelRatio || 1,1,3);
    const cw=Math.max(1,Math.round(w*ratio)), ch=Math.max(1,Math.round(h*ratio));
    if(canvas.width!==cw || canvas.height!==ch){canvas.width=cw; canvas.height=ch;}
    request();
  }
  const obs=new ResizeObserver(resize); obs.observe(container); resize();

  function fill(p,c){ctx.fillStyle=c;ctx.fill(p)}
  function stroke(p,c,width=1,dash=[]){
    ctx.lineWidth=width; ctx.strokeStyle=c;ctx.setLineDash(dash);ctx.stroke(p);
    if(dash.length)ctx.setLineDash([]);
  }
  function line(a,b,c,lw=1,dash=[]){stroke(poly([a,b],false),c,lw,dash)}
  function grad(a,b,colors){
    const g=ctx.createLinearGradient(...a,...b);
    colors.forEach(([u,c])=>g.addColorStop(u,c));return g;
  }
  function txt(s,x,y,c,size=11,weight=500,align='left'){
    ctx.fillStyle=c;ctx.textBaseline='middle';ctx.textAlign=align;
    ctx.font=weight+' '+size+'px '+FONT; ctx.fillText(s,x,y);
  }
  function arrow(a,b,c,length=6,lw=1.25){
    let u=sq(a,b);
    if(u<3)return;
    const dx=(b[0]-a[0])/u,dy=(b[1]-a[1])/u,L=Math.min(length,u*.57);
    const [x,y]=[b[0]-L*dx,b[1]-L*dy];
    line(a,[x,y],c,lw);
    fill(poly([b,[x-.4*L*dy,y+.4*L*dx],[x+.4*L*dy,y-.4*L*dx]]),c);
  }

  function draw(){
    raf=0;
    if(!project || w<5 || h<5)return;
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.lineJoin=ctx.lineCap='round'; hits=[];
    const c=Math.cos(az),s=Math.sin(az),a=Math.sin(el),b=Math.cos(el);
    const faceDown=a>=0, top=Math.abs(b)<.04;
    const showPlanes=planes && !top;
    const px=pos(project.px,400),py=pos(project.py,400),reps=array?3:1;
    const sx=reps*px, sy=reps*py, span=Math.max(sx,sy);
    const nodes=(project.layers||[]).map((layer,i)=>({
      i, shape:layer.shape || 'film', t:pos(layer.thickness),
      x:pos(layer.x,px*.5), y:pos(layer.y,py*.5),
      cx:layer.cx||0,cy:layer.cy||0,theta:((layer.angle||0)%360)*PI/180,
      col:/^#[0-9a-f]{6}$/i.test(layer.color)?layer.color:PALETTE[i%PALETTE.length]
    }));
    // For macroscopic panes mixed with nanofilms the schematic scale is
    // deliberately limited. Labels and the project always use real lengths.
    const realGap={r:pos(project.r),t:pos(project.t),source:pos(project.pad)};
    const spanZ=nodes.reduce((sum,n)=>sum+n.t,0)+(showPlanes?realGap.r+realGap.t+realGap.source:0);
    const shorten = spanZ>1.9*span;
    const widen=spanZ<.16*span;
    const mapped=t=>shorten ? Math.min(.5*span,Math.max(.018*span,t)) : widen && spanZ>0?t*.16*span/spanZ:t;
    let sample=0;
    for(const n of nodes){
      n.z0=sample; sample+=n.shape==='sphere'?n.x:mapped(n.t); n.z1=sample;
    }
    const original={r:-mapped(realGap.r),t:sample+mapped(realGap.t)};
    original.source=original.r-mapped(realGap.source);
    const zmin=showPlanes?original.source:0,zmax=showPlanes?original.t:sample;
    const midz=.5*(zmin+zmax);
    const projectedWidth=Math.abs(c)*sx+Math.abs(s)*sy;
    const projectedHeight=(Math.abs(s)*sx+Math.abs(c)*sy)*Math.abs(a)+(zmax-zmin)*Math.abs(b);
    const small=container.classList.contains('pane');const innerH=Math.max(24,h-(small?36:80)),innerW=Math.max(40,w-(showPlanes && w>465 ? 196:100));
    const scale=zoom*Math.min(innerW/projectedWidth,innerH/Math.max(1e-8,projectedHeight));
    const ox=w/2+panX,oy=h/2+7+panY;
    const unit={r:mapped(realGap.r)/realGap.r,t:mapped(realGap.t)/realGap.t};
    frame={ox,oy,scale,b,unit};
    const z={...original};
    if(drag && drag.plane && drag.moved){
      const dz=(drag.y-drag.sy)/scale/b;
      const side=drag.plane;
      drag.value=Math.max(2*pos(project.dx),Math.round(realGap[side]+(side==='r'?-1:1)*dz/unit[side]));
      realGap[side]=drag.value;
      if(side==='r'){
        z.r=-drag.value*unit.r; z.source=z.r-mapped(realGap.source);
      }else z.t=sample+drag.value*unit.t;
    }
    const P=(x,y,z)=>[ox+scale*(x*c-y*s),oy+scale*(a*(x*s+y*c)+b*(z-midz))];
    const rect=(x,y,width,height,z)=>[
      P(x-width*.5,y-height*.5,z),P(x+width*.5,y-height*.5,z),
      P(x+width*.5,y+height*.5,z),P(x-width*.5,y+height*.5,z)
    ];
    const boxZ=value=>rect(0,0,sx,sy,value);
    const oblique=(n,x,y,u,v,z)=>{
      const ca=Math.cos(n.theta), sa=Math.sin(n.theta);
      return P(x+ca*u-sa*v,y+sa*u+ca*v,z);
    };
    const square=(n,x,y,z)=>[[-1,-1],[1,-1],[1,1],[-1,1]].map(([u,v])=>
      oblique(n,x,y,u*n.x/2,v*n.x/2,z));
    const mark=(path,id,line=false)=>{hits.push({path,id,line})};
    const chosen=id=>id===selection || id===hover;
    const bg=ctx.createRadialGradient(w/2,h*.45,0,w/2,h*.5,Math.hypot(w,h)*.6);
    bg.addColorStop(0,'#1b314c');bg.addColorStop(1,'#0e1929');
    ctx.fillStyle=bg;ctx.fillRect(0,0,w,h);
    ctx.fillStyle='#7792ae35';
    for(let i=w/2%22;i<w;i+=22)for(let j=h/2%22;j<h;j+=22)ctx.fillRect(i-.65,j-.65,1.3,1.3);
    // Faint perspective-free engineering grid behind the unit cell.
    if(!top && Math.abs(a)>.08){
      const gz=faceDown?zmax:zmin;
      ctx.save();
      const depth=Math.max(sx,sy);
      const fade=ctx.createRadialGradient(...P(0,0,gz),0,...P(0,0,gz),depth*scale*1.25);
      fade.addColorStop(0,'#6789ae45'); fade.addColorStop(1,'#6789ae00');
      for(let i=-9;i<=9;i++){
        const d=depth/6*i;
        line(P(d,-2*depth,gz),P(d,2*depth,gz),fade,.7);
        line(P(-2*depth,d,gz),P(2*depth,d,gz),fade,.7);
      }
      ctx.restore();
    }
    function plane(id){
      const v=z[id],corn=boxZ(v),path=poly(corn),col=COLORS[id],active=chosen(id);
      const isSource=id==='source';
      const L=corn.reduce((p,q)=>p[0]<q[0]?p:q),U=corn.reduce((p,q)=>p[0]>q[0]?p:q);
      fill(path,grad(L,U,[[0,color(col,1,active?.20:.10)],[.55,color(col,1,isSource?.012:.035)],[1,color(col,1,active?.15:.07)]]));
      if(array){
        for(const m of [-1,1]){
          line(P(m*px/2,-sy/2,v),P(m*px/2,sy/2,v),color(col,1,.29),.8,[3,4]);
          line(P(-sx/2,m*py/2,v),P(sx/2,m*py/2,v),color(col,1,.29),.8,[3,4]);
        }
      }
      stroke(path,color(col,1,active?1:isSource?.72:.90),active?1.8:1.15,isSource?[6,4]:[]);
      if(!isSource){
        for(const [i,p] of corn.entries()){
          for(const j of [1,3]){
            const end=corn[(i+j)%4];line(p,coords(p,end,Math.min(.4,12/Math.max(1,sq(p,end)))),col,1.7);
          }
        }
      }
      mark(path,id,true);
      if(isSource){
        for(const f of [-.32,0,.32]){
          const A=P(f*sx,-f*sy,z.source),B=P(f*sx,-f*sy,z.r);
          const base=coords(A,B,.07),head=coords(A,B,.76);
          if(sq(base,head)>10){
            line(base,coords(base,head,.84),'#07101f50',3);
            arrow(base,head,'#eef6ff',7,1.35);
          }
        }
      }
    }
    function prism(n,x,y,film=false){
      const {z0,z1,col,i}=n,active=chosen(i);
      const dx=film?sx:n.x, dy=film?sy:n.x;
      const front=faceDown?z0:z1,back=faceDown?z1:z0;
      const outline=z=>film?rect(x,y,dx,dy,z):square(n,x,y,z);
      const A=outline(front),B=outline(back);
      const cs=Math.cos(az+(film?0:n.theta)), sn=Math.sin(az+(film?0:n.theta));
      const cap=poly(A), sides=[-cs,sn,cs,-sn];
      const width=active?1.45:.8;
      if(film)stroke(poly(B),color(col,1,.42),.85);
      for(let j=0;j<4;j++){
        if(sides[j]<1e-9) continue;
        const k=(j+1)%4,left=mid(A[j],B[j]),right=mid(A[k],B[k]);
        const path=poly([A[j],A[k],B[k],B[j]]);
        const power=j%2===0?.97:.74;
        fill(path,grad(left,right,[
          [0,color(col,power*.80,.95)],[.19,color(col,power,.90)],
          [.68,color(col,power*.84,.93)],[1,color(col,power*.66,.93)]
        ]));
        fill(path,grad(A[j],B[j],[[0,'#ffffff25'],[.12,'#ffffff03'],[.91,'#00102625'],[1,'#00081745']]));
        stroke(path,color(col,active?1.46:1.05,active?.94:.80),width);
        mark(path,i);
      }
      const L=A.reduce((p,q)=>p[0]<q[0]?p:q),R=A.reduce((p,q)=>p[0]>q[0]?p:q);
      fill(cap,grad(L,R,[
        [0,color(col,.82,film?.73:.97)],[.33,color(col,1.19,film?.77:.99)],
        [.43,color(col,1.31,film?.84:.99)],[.49,color(col,1.16,film?.77:.99)],
        [.95,color(col,.9,film?.67:.97)],[1,color(col,.82,film?.7:.97)]
      ]));
      if(film && array){
        for(const m of [-1,1]){
          line(P(m*px/2,-sy/2,front),P(m*px/2,sy/2,front),'#e2f6ff54',.7);
          line(P(-sx/2,m*py/2,front),P(sx/2,m*py/2,front),'#e2f6ff54',.7);
        }
      }
      stroke(cap,color(col,active?1.65:1.33),width);
      mark(cap,i);
    }
    // A tilted ellipse projects to another ellipse. Parameterize it from
    // the rightmost silhouette point to distinguish front and back arcs.
    function round(n,x,y){
      const {z0,z1,col,i}=n,active=chosen(i);
      const A=n.x/2,B=n.shape==='ellipse'?n.y/2:A;
      const origin=Math.atan2(-Math.sin(az+n.theta)*B,Math.cos(az+n.theta)*A);
      const at=(theta,z)=>oblique(n,x,y,A*Math.cos(theta+origin),B*Math.sin(theta+origin),z);
      const arc=(z,m=1)=>Array.from({length:36*m+1},(_,j)=>at(PI*j/36,z));
      const capZ=faceDown?z0:z1,backZ=faceDown?z1:z0;
      const [rx,ry]=at(0,capZ),[lx,ly]=at(PI,capZ);
      const outline=color(col,active?1.66:1.18,active?.98:.89);
      const side=poly([...arc(capZ),...arc(backZ).reverse()]);
      fill(side,grad([lx,ly],[rx,ry],[
        [0,color(col,.53)],[.065,color(col,.86)],[.22,color(col,1.27)],
        [.32,color(col,1.05)],[.55,color(col,.79)],[.86,color(col,.53)],[1,color(col,.82)]
      ]));
      fill(side,grad(P(x,y,capZ),P(x,y,backZ),[[0,'#ffffff20'],[.3,'#ffffff00'],[1,'#061b3860']]));
      stroke(side,outline,active?1.15:.8); mark(side,i);
      const cap=poly(arc(capZ,2));
      fill(cap,grad([lx,ly],[rx,ry],[
        [0,color(col,.92)],[.35,color(col,1.49)],[.53,color(col,1.28)],[1,color(col,.92)]
      ]));
      stroke(cap,outline,active?1.3:.88);
      stroke(poly(arc(capZ),false),color(col,1.87,.78),active?1.4:1);
      mark(cap,i);
    }
    function sphere(n,x,y){
      const {z0,z1,col,i}=n,active=chosen(i);
      const [xx,yy]=P(x,y,(z0+z1)/2),radius=n.x*scale/2;
      const path=disc(xx,yy,radius);
      const g=ctx.createRadialGradient(xx-.36*radius,yy-.47*radius,.02*radius,xx-.04*radius,yy-.09*radius,radius*1.15);
      for(const [p,k] of [[0,1.92],[.12,1.5],[.4,1.05],[.79,.49],[.89,.5],[1,1.3]])g.addColorStop(p,color(col,k));
      fill(path,g);stroke(path,color(col,active?1.66:1.14),active?1.4:.9);
      mark(path,i);
    }
    function tapered(n,x,y){
      const {z0,z1,col,i}=n,active=chosen(i);
      const point=P(x,y,z0),pyramid=n.shape==='pyramid';
      const ring=pyramid?square(n,x,y,z1):Array.from({length:72},(_,j)=>P(x+n.x/2*Math.cos(TAU*j/72),y+n.x/2*Math.sin(TAU*j/72),z1));
      const tris=[],width=active?1.3:.82;
      for(let j=0;j<ring.length;j++){
        const p=ring[j],q=ring[(j+1)%ring.length];
        if(cross(point,p,q)<0)continue;
        if(pyramid)tris.push([point,p,q,j]);
      }
      if(pyramid){
        for(const [u,v,m,j] of tris){
          const k=[1.28,.76,1.03,1.23][j];
          const path=poly([u,v,m]);
          fill(path,grad(point,mid(v,m),[[0,color(col,1.29)],[.93,color(col,k)],[1,color(col,k*.87)]]));
          stroke(path,color(col,active?1.64:1.24),width);mark(path,i);
        }
      }else{
        // Convex hull of the projected base and apex.
        const pts=[...ring,point].sort((a,b)=>a[0]-b[0] || a[1]-b[1]);
        const hull=list=>{
          const result=[];
          for(const p of list){
            while(result.length>=2 && cross(result.at(-2),result.at(-1),p)<=0)result.pop();
            result.push(p);
          }
          result.pop(); return result;
        };
        const path=poly([...hull(pts),...hull(pts.reverse())]);
        const g=ctx.createConicGradient(0,...point);
        for(let j=0;j<=96;j++){
          const theta=j*TAU/96;
          g.addColorStop(j/96,color(col,1+.37*Math.cos(theta-1.97)+.16*Math.sin(theta*3+1.6)));
        }
        fill(path,g);
        fill(path,grad(point,P(x,y,z1),[[0,'#ffffff30'],[1,'#061b3830']]));
        stroke(path,color(col,active?1.68:1.28),width);mark(path,i);
      }
      if(!faceDown){
        const path=poly(ring);
        fill(path,color(col,1.08));stroke(path,color(col,1.44),width);mark(path,i);
      }
    }
    if(showPlanes){if(faceDown)plane('t');else{plane('source');plane('r')}}
    const cells=[];
    for(let i=-(reps-1)/2;i<=reps/2;i++)for(let j=-(reps-1)/2;j<=reps/2;j++){
      const x=i*px,y=j*py;cells.push([x,y,s*x+c*y]);
    }
    cells.sort((p,q)=>p[2]-q[2]);
    for(const node of (faceDown?[...nodes].reverse():nodes)){
      if(node.shape==='film'){prism(node,0,0,true);continue}
      for(const [xx,yy] of cells){
        const x=xx+node.cx,y=yy+node.cy;
        if(!top && faceDown && node.shape!=='sphere'){
          const A=P(x,y,node.z1),dw=scale*node.x*.81;
          const g=ctx.createRadialGradient(...A,0,...A,dw);
          g.addColorStop(0,'#02102869');g.addColorStop(1,'#02102800');
          ctx.save();ctx.translate(...A);ctx.scale(1,Math.max(.025,Math.abs(a)));ctx.translate(-A[0],-A[1]);
          fill(disc(...A,dw),g);ctx.restore();
        }
        if(node.shape==='square')prism(node,x,y);
        else if(node.shape==='sphere')sphere(node,x,y);
        else if(node.shape==='cone' || node.shape==='pyramid')tapered(node,x,y);
        else round(node,x,y);
      }
    }
    if(showPlanes){if(faceDown){plane('r');plane('source')}else plane('t')}
    if(top && nodes.length && array){
      stroke(poly(rect(0,0,px,py,0)),'#18273cbe',2.2);
      stroke(poly(rect(0,0,px,py,0)),'#f8fbff',1.25,[5,4]);
    }
    // Keep annotations readable as the camera rotates. Leader lines
    // point to actual object edges even when labels are shifted apart.
    function badge(id,target,col,left,text,y=target[1],symbol=''){
      const active=chosen(id);
      const str=symbol || (id==='source'?'S':String(id).toUpperCase());
      ctx.font='500 11px '+FONT;
      const tw=ctx.measureText(text).width;
      const compact=w<490 || Math.abs(target[0]-(left?0:w))<tw+50;
      const width=compact?23:tw+36;
      const edge=ox+projectedWidth*scale*.5;
      const xx=clamp(left?target[0]-width-20:Math.max(target[0],edge)+20,8,w-width-8);
      const yy=clamp(y,58,h-48);
      const endpoint=left?xx+width:xx;
      const lead=poly([target,[endpoint+(left?8:-8),yy],[endpoint,yy]],false);
      stroke(lead,'#0c182890',2.5);
      stroke(lead,color(col,1,.82),1);
      fill(disc(...target,2.4),col);
      const shape=new Path2D();shape.roundRect(xx,yy-11,width,22,5);
      fill(shape,active?color(col,.29,.93):'#101e31f2');stroke(shape,color(col,1,active?.92:.46),active?1.35:.85);
      txt(str,xx+11.5,yy+.5,col,11,750,'center');
      if(!compact)txt(text,xx+24,yy+.5,'#e1ebf8',11,500);
      mark(shape,id);
    }
    if(showPlanes && (!small||h>200)){
      const labels=['source','r','t'].map(id=>{
        const target=boxZ(z[id]).reduce((p,q)=>p[0]<q[0]?p:q);
        return {id,target,y:target[1]};
      }).sort((u,v)=>u.y-v.y);
      if(h>=168){
        labels[0].y=clamp(labels[0].y,58,h-108);
        labels[1].y=clamp(labels[1].y,labels[0].y+29,h-78);
        labels[2].y=clamp(labels[2].y,labels[1].y+29,h-48);
      }
      for(const {id,target,y} of labels){
        badge(id,target,COLORS[id],true,id==='source'?project.pol==='Ey'?'Ey':'Ex':nm(realGap[id]),y);
      }
    }
    const current=nodes[selection];
    if(current && !top && w>400 && !overlay && !small){
      const l=current.shape==='film'?boxZ((current.z0+current.z1)/2):
        cells.map(([x,y])=>P(x+current.cx,y+current.cy,(current.z0+current.z1)/2));
      let q=l.reduce((p,q)=>p[0]>q[0]?p:q);
      if(current.shape!=='film')q=[q[0]+current.x*.29*scale,q[1]];
      badge(selection,q,current.col,false,nm(current.t),q[1],'d');
    }
    const axisRight=showPlanes && ox-projectedWidth*scale*.5<184;
    const distorted=Math.abs((zmax-zmin)-spanZ)>1e-6;
    if(!top && distorted)txt('Схема · Z '+(shorten?'сжат':'растянут'),axisRight?14:w-14,h-42,'#adbed3',11,500,axisRight?'left':'right');
    if(w>360 && h>200 && !small){
      const origin=[axisRight?w-52:52,h-78];
      const axes=[['x',c,a*s,s*b,'#ff8b89'],['y',-s,a*c,c*b,'#61dcba'],['z',0,b,-a,'#75acff']].sort((p,q)=>p[3]-q[3]);
      for(const [name,dx,dy,,col] of axes){
        if(Math.hypot(dx,dy)<.08){
          stroke(disc(...origin,4.8),col,1.2); continue;
        }
        arrow(origin,[origin[0]+dx*26,origin[1]+dy*26],col,5,1.35);
        txt(name,origin[0]+dx*36,origin[1]+dy*36,col,11,650,'center');
      }
      fill(disc(...origin,2.1),'#c3d6e8');
    }
    if(overlay){
      ctx.save();
      overlay(ctx,{P,nodes,a,b,c,s,scale,w,h,top,faceDown,hit,az,el,zoom});
      ctx.restore();
    }
  }

  function local(e){
    const r=canvas.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top];
  }
  function hit(x,y){
    ctx.save();ctx.resetTransform();ctx.lineWidth=8;
    let id=null;
    for(let j=hits.length-1;j>=0;j--){
      const k=hits[j];
      if(k.line?ctx.isPointInStroke(k.path,x,y):ctx.isPointInPath(k.path,x,y)){id=k.id;break}
    }
    ctx.restore();return id;
  }
  function draggable(id){return !!onMove && (id==='r'||id==='t') && Math.abs(frame?.b)>.15}
  function cursor(id){
    canvas.style.cursor=draggable(id)?'ns-resize':id!==null?'pointer':'grab';
    const layer=project?.layers?.[id];
    canvas.title=layer ? (layer.name||'Слой '+(id+1))+' · '+nm(layer.thickness):
        MONITORS[id]? MONITORS[id]+(draggable(id)?' · Перетащите для перемещения':''):
        'Вращение · Колесо для масштаба · Shift и перетаскивание для сдвига';
  }
  function fit(){
    panX=0;panY=0;zoom=1;request();
  }
  canvas.addEventListener('contextmenu',e=>e.preventDefault());
  canvas.addEventListener('pointerdown',e=>{
    if(drag || !frame)return;
    e.preventDefault();canvas.setPointerCapture(e.pointerId);
    const [x,y]=local(e),id=hit(x,y),pan=e.shiftKey||e.button!==0;
    drag={pointer:e.pointerId,x,y,sx:x,sy:y,az,el,px:panX,py:panY,id,pan,plane:!pan&&draggable(id)?id:null,moved:false};
    canvas.style.cursor=pan?'move':drag.plane?'ns-resize':'grabbing';
  });
  canvas.addEventListener('pointermove',e=>{
    const [x,y]=local(e);
    if(!drag){
      const id=hit(x,y);
      if(id!==hover){hover=id;cursor(hover);request()}
      return;
    }
    if(drag.pointer!==e.pointerId)return;
    const dx=x-drag.sx,dy=y-drag.sy;
    if(!drag.moved && Math.abs(dx)+Math.abs(dy)<4)return;
    drag.moved=true;drag.x=x;drag.y=y;
    if(drag.pan){panX=drag.px+dx;panY=drag.py+dy}
    else if(!drag.plane && !container.dataset.lock){az=drag.az+dx*.009;el=clamp(drag.el-dy*.008,-PI/2,PI/2)}
    request();
  });
  function release(e){
    if(!drag || drag.pointer!==e.pointerId)return;
    const d=drag;
    if(e.type==='pointerup' && d.plane && d.moved){
      const delta=(d.y-d.sy)/(frame.scale*frame.b*frame.unit[d.plane]);
      d.value=Math.max(2*pos(project.dx),Math.round(+project[d.plane]+(d.plane==='r'?-delta:delta)));
    }
    drag=null;hover=null;cursor(null);
    if(e.type==='pointerup' && !d.pan){
      if(d.plane && d.moved)onMove(d.plane,d.value);
      else if(!d.moved && d.id!==null)onSelect(d.id);
    }
    request();
  }
  for(const name of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(name,release);
  canvas.addEventListener('pointerleave',()=>{if(!drag){hover=null;cursor(null);request()}});
  canvas.addEventListener('dblclick',fit);
  canvas.addEventListener('wheel',e=>{
    e.preventDefault();
    if(drag || !frame)return;
    const [x,y]=local(e),prev=zoom;
    zoom=clamp(zoom*Math.exp(-e.deltaY*(e.deltaMode?.04:.00135)),.25,24);
    panX+=(x-frame.ox)*(1-zoom/prev);panY+=(y-frame.oy)*(1-zoom/prev);
    request();
  },{passive:false});
  return {
    update(p,id){
      project=p; selection=id;
      canvas.setAttribute('aria-label','Оптическая структура. Слоёв '+p.layers.length+'. Падение по оси +Z. Экраны R и T.');
      request();
    },
    view(mode){
      if(mode==='iso'){az=.56;el=.405}
      else if(mode==='xz'){az=0;el=0}
      else if(mode==='yz'){az=-PI/2;el=0}
      else if(mode==='xy'){az=0;el=PI/2}
      fit();
    },
    togglePlanes(){planes=!planes;fit();return planes},
    toggleArray(){array=!array;fit();return array},
    dispose(){obs.disconnect();cancelAnimationFrame(raf);canvas.remove()}
  };
}
