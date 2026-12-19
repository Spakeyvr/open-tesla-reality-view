import * as T from "three";

// Distances are in metres. Only perspective changes the apparent width.
const width=1.65, length=23, step=.25, fade=6;
const samples=1+Math.round(length/step);

export function ribbon(scene, route) {
  const geometry=new T.BufferGeometry();
  const xyz=new T.BufferAttribute(new Float32Array(samples*2*3),3);
  const rgba=new T.BufferAttribute(new Float32Array(samples*2*4),4);
  geometry.setAttribute("position",xyz);
  geometry.setAttribute("color",rgba);
  const triangles=[];
  for(let i=0;i<2*(samples-1);i+=2)triangles.push(i,i+1,i+2,i+1,i+3,i+2);
  geometry.setIndex(triangles);
  const body=new T.Mesh(geometry,new T.MeshBasicMaterial({
    side:T.DoubleSide,color:0x317efa,vertexColors:true,transparent:true,
    depthWrite:false,opacity:.8,toneMapped:false,polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-1
  }));
  body.frustumCulled=false;
  body.renderOrder=-2;
  scene.add(body);
  // Skip repeated distances at a standstill while respecting recording cuts.
  const ahead=new Uint32Array(route.length);
  const last=route.length-1;
  ahead[last]=last;
  for(let i=last-1;i>=0;--i) {
    const b=route[i+1];
    ahead[i]=b[14] ? i : b[7]>route[i][7] ? i+1 : Math.max(i,ahead[i+1]);
  }
  const position=new T.Vector3(), next=new T.Vector3();
  const orientation=new T.Quaternion(), q=new T.Quaternion();
  const left=new T.Vector3(), right=new T.Vector3();
  let on=true, previousCount=0;
  function show(j) {
    const start=route[j][7];
    let n=0, i=j;
    for(; n<samples; n++) {
      const target=start+n*step;
      while(ahead[i]>i && route[ahead[i]][7]<target) i=ahead[i];
      const a=route[i], b=route[ahead[i]];
      if(b[7]<target) break;
      const f=b[7]>a[7] ? (target-a[7])/(b[7]-a[7]) : 0;
      position.fromArray(a).lerp(next.fromArray(b),f);
      orientation.fromArray(a,3).slerp(q.fromArray(b,3),f);
      left.set(-width/2,.035,0).applyQuaternion(orientation).add(position);
      right.set(width/2,.035,0).applyQuaternion(orientation).add(position);
      xyz.setXYZ(2*n,right.x,right.y,right.z);
      xyz.setXYZ(2*n+1,left.x,left.y,left.z);
    }
    // Fade to the actual last sample, including at the end of a short clip.
    if(n!==previousCount) {
      for(let k=0;k<n;k++) {
        const a=T.MathUtils.smoothstep((n-1-k)*step,0,fade);
        rgba.setXYZW(2*k,1,1,1,a);
        rgba.setXYZW(2*k+1,1,1,1,a);
      }
      rgba.needsUpdate=true;
      previousCount=n;
    }
    body.visible=on && n>1;
    geometry.setDrawRange(0,Math.max(0,6*(n-1)));
    xyz.needsUpdate=true;
  }
  return {show, toggle(){on=!on;return on;}};
}
