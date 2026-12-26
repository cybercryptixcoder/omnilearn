// Few-shot custom teaching: synthetic hand-wobbled drawings of new things, taught from 5 drawings each.
globalThis.window=globalThis;globalThis.atob=s=>Buffer.from(s,"base64").toString("binary");
require(process.env.DATA||"./app_data.js");const OE=require("./engine.js");
let seed=3;const r=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
const wob=(pts,a)=>{const ox=(r()-.5)*a*2,oy=(r()-.5)*a*2;return pts.map(([x,y],i)=>[x+ox+(r()-.5)*a+8*Math.sin(i*.3+seed%7),y+oy+(r()-.5)*a])};
const arc=(cx,cy,R,a0,a1,n=30)=>Array.from({length:n},(_,i)=>[cx+R*Math.cos(a0+(a1-a0)*i/(n-1)),cy+R*Math.sin(a0+(a1-a0)*i/(n-1))]);
const gens={
 smiley:()=>[wob(arc(100,100,90,0,6.3),6),wob([[70,70],[72,74]],4),wob([[130,70],[132,74]],4),wob(arc(100,105,50,0.4,2.7,15),5)],
 star:()=>{const p=[];for(let i=0;i<=5;i++){const a=-1.57+i*2*2.513;p.push([100+90*Math.cos(a),100+90*Math.sin(a)])}return [wob(p,10)]},
 heart:()=>[wob([...arc(70,70,35,3.1,6.0,15),[100,170],...arc(130,70,35,3.4,6.3,15).reverse().reverse()],6)],
 arrow:()=>[wob([[0,100],[200,100]],6),wob([[150,60],[200,100],[150,140]],6)],
 spiral:()=>[wob(Array.from({length:60},(_,i)=>[100+i*1.5*Math.cos(i*.35),100+i*1.5*Math.sin(i*.35)]),4)],
};
(async()=>{
 for(const variations of [false,true]){
  const E=await OE.load(window.OMNI_DATA,{head:process.env.HEAD||"gauss"});for(let i=0;i<18;i++)await E.teachPack(i);const before=E.quiz().overall.omni;
  for(const [name,g] of Object.entries(gens)){const feats=[];for(let k=0;k<5;k++)for(const v of E.drawingFeatures(g(),variations))feats.push(v.f);await E.teach("My drawings",[{label:name,feats}]);}
  let ok=0,n=0;const conf={};for(const [name,g] of Object.entries(gens))for(let k=0;k<20;k++){const p=E.predict(E.drawingFeatures(g())[0].f,1)[0];n++;if(p.label===name)ok++;else conf[name+"->"+p.label]=(conf[name+"->"+p.label]||0)+1}
  const after=E.quiz().overall.omni;
  console.log("variations",variations,"custom recall",(ok/n*100).toFixed(0)+"%","pack quiz before",(before*100).toFixed(1),"after",(after*100).toFixed(1),JSON.stringify(conf));
 }
})()
