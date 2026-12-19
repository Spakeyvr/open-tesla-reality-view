import * as T from "three";
import {OrbitControls} from "three/addons/controls/OrbitControls.js";
import {cloud} from "./cloud.js";
import {buildCar} from "./car.js";
import {roadUsers} from "./road-users.js";
import {ribbon} from "./path.js";

const el = id => document.getElementById(id);
const base = new URL("./", location.href).href;
const options = new URLSearchParams(location.search);
const recording = options.get("render") === "1";
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const vector = a => new T.Vector3().fromArray(a);
const renderer = new T.WebGLRenderer({antialias:true, preserveDrawingBuffer:recording, powerPreference:"high-performance"});
renderer.setPixelRatio(recording ? 1 : Math.min(devicePixelRatio, 2));
renderer.toneMapping = T.ACESFilmicToneMapping;
renderer.toneMappingExposure = .92;
document.body.prepend(renderer.domElement);
const scene = new T.Scene();
const camera = new T.PerspectiveCamera(26, 16/9, .25, 450);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enabled = !recording;
controls.minDistance = 1.4;
controls.maxDistance = 58;
controls.maxPolarAngle = Math.PI * .499;
controls.minPolarAngle = .015;
const textureLoader = new T.TextureLoader();

function light(sky) {
  const sun = new T.DirectionalLight(0xfff3e2,1.7);
  sun.position.set(.42,.82,-.38);
  scene.add(sun,new T.HemisphereLight(0xdfe8f2,0x3a3a36,.35));
  const canvas=document.createElement("canvas");
  canvas.width=64;
  canvas.height=128;
  const ctx=canvas.getContext("2d");
  const g=ctx.createLinearGradient(0,0,0,128);
  g.addColorStop(0,"#a4b9c9");
  g.addColorStop(.47,"#d4dfe3");
  g.addColorStop(.50,"#899b90");
  g.addColorStop(.56,"#5c5e60");
  g.addColorStop(1,"#3a3b3c");
  ctx.fillStyle=g;
  ctx.fillRect(0,0,64,128);
  const texture=new T.CanvasTexture(canvas);
  texture.mapping=T.EquirectangularReflectionMapping;
  texture.colorSpace=T.SRGBColorSpace;
  scene.environment=texture;
  scene.environmentIntensity=.85;
  const haze = new T.Color(...sky.map(x => x/255)).convertSRGBToLinear();
  scene.background = haze;
  const dome = new T.Mesh(new T.SphereGeometry(438,64,32), new T.ShaderMaterial({
    uniforms: {haze:{value:haze}}, toneMapped:false, side:T.BackSide, depthWrite:false,
    vertexShader:`
    varying float h;
    void main() {
      h=normalize(position).y;
      gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);
    }`,
    fragmentShader:`
    varying float h;
    uniform vec3 haze;
    void main() {
      vec3 sky=haze * (1.1 - .42*smoothstep(-.05,.5,h));
      vec3 ground=haze*vec3(.31,.36,.25);
      gl_FragColor=vec4(mix(ground,sky,smoothstep(-.031,.02,h)),1.0);
      #include <colorspace_fragment>
    }`
  }));
  dome.renderOrder = -100;
  dome.frustumCulled = false;
  scene.add(dome);
  return dome;
}

async function bytes(name) {
  const result = await fetch(new URL(name, base));
  if (!result.ok) throw new Error("Missing geometry " + name);
  return result.arrayBuffer();
}

async function road(info) {
  const [buffer, texture] = await Promise.all([bytes(info.mesh), textureLoader.loadAsync(new URL(info.texture,base).href)]);
  const n = info.vertices;
  const geometry = new T.BufferGeometry();
  geometry.setAttribute("position",new T.BufferAttribute(new Float32Array(buffer,0,n*3),3));
  geometry.setAttribute("uv",new T.BufferAttribute(new Float32Array(buffer,n*12,n*2),2));
  geometry.setIndex(new T.BufferAttribute(new Uint32Array(buffer,n*20,info.indices),1));
  texture.flipY=false;
  texture.colorSpace=T.SRGBColorSpace;
  texture.anisotropy=Math.min(12,renderer.capabilities.getMaxAnisotropy());
  const material = new T.MeshBasicMaterial({map:texture,side:T.DoubleSide,toneMapped:false});
  const body = new T.Mesh(geometry,material);
  scene.add(body);
  return {dispose(){scene.remove(body);geometry.dispose();texture.dispose();material.dispose();}};
}

function shadow() {
  const mat = new T.ShaderMaterial({
    transparent:true,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-1,
    vertexShader:`varying vec2 tile;
      void main(){tile=position.xy;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
    fragmentShader:`varying vec2 tile;
      void main() {
        vec2 d=abs(tile);
        float k=max(0.,max(d.x-.82,d.y-1.96));
        vec2 tire=d-vec2(.82,1.445);
        float a=.4*exp(-k*k/.16)+.28*exp(-k*k/.036)+.4*exp(-dot(tire*tire,vec2(55.,10.4)));
        gl_FragColor=vec4(0.,0.,0.,min(.85,a));
      }`
  });
  const ground=new T.Mesh(new T.PlaneGeometry(3.7,6.6),mat);
  ground.rotation.x=-Math.PI/2;
  ground.position.y=.018;
  return ground;
}

// Each confirmed lamp belongs to a stationary head with a measured position.
// The housing and lenses occlude normally. Unobserved intervals remain unlit.
function signals(heads, fps) {
  const colors = {red:0xff4434, amber:0xffb835, green:0x36ed98};
  const dark=new T.MeshBasicMaterial({color:0x333733,toneMapped:false});
  const inside=new T.MeshBasicMaterial({color:0x192323,toneMapped:false});
  const lamps=heads.map(({xyz,normal,radius,spacing,runs})=>{
    const group=new T.Group();
    group.position.fromArray(xyz);
    group.quaternion.setFromUnitVectors(new T.Vector3(0,0,1),vector(normal).normalize());
    const casework=new T.Mesh(new T.BoxGeometry(1.23*spacing,3.2*spacing,.56*spacing),dark);
    casework.position.z=-.31*spacing;
    group.add(casework);
    const lenses=Object.entries(colors).map(([name,color],k)=>{
      const mat=new T.MeshBasicMaterial({color,toneMapped:false});
      const lens=new T.Mesh(new T.SphereGeometry(radius,18,10),inside);
      lens.position.y=(1-k)*spacing;
      lens.scale.z=.22;
      group.add(lens);
      return {name,lens,mat};
    });
    scene.add(group);
    return {runs,lenses,group};
  });
  return frame=>{
    const t=frame/fps;
    for(const {runs,lenses,group} of lamps) {
      const run=runs.find(r=>r.start<=t && t<r.end);
      group.visible=t>=runs[0].start && t<runs[runs.length-1].end;
      for(const {name,lens,mat} of lenses) lens.material=run?.state===name?mat:inside;
    }
  };
}

// Recovered panels have fixed metric dimensions and a surveyed orientation.
// The front carries the measured print. The edge, back and post are solid.
async function signs(panels) {
  const groups=new Map();
  const metal=new T.MeshBasicMaterial({color:0x858e89,toneMapped:false});
  const support=new T.MeshBasicMaterial({color:0x9ca5a0,toneMapped:false});
  const down=new T.Vector3(0,1,0);
  for (const {group=0} of panels) {
    if (!groups.has(group)) {
      const root=new T.Group();
      groups.set(group,root);
      scene.add(root);
    }
  }
  await Promise.all(panels.map(async panel=>{
    const root=groups.get(panel.group??0);
    const face=new T.Group();
    face.name="Road sign";
    face.position.fromArray(panel.center);
    const normal=vector(panel.normal).normalize();
    const across=vector(panel.up).cross(normal).normalize();
    const up=normal.clone().cross(across);
    face.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(across,up,normal));
    const w=panel.width, h=panel.height;
    const diamond=panel.kind==="diamond";
    const corners=diamond ? [[0,1],[1,0],[0,-1],[-1,0]] : [[-1,1],[1,1],[1,-1],[-1,-1]];
    const profile=new T.Shape(corners.map(([x,y])=>new T.Vector2(.499*w*x,.499*h*y)));
    const plate=new T.Mesh(new T.ExtrudeGeometry(profile,{depth:.014,bevelEnabled:false}),metal);
    plate.position.z=-.020;
    face.add(plate);
    const texture=await textureLoader.loadAsync(new URL(panel.texture,base).href);
    texture.colorSpace=T.SRGBColorSpace;
    texture.anisotropy=Math.min(12,renderer.capabilities.getMaxAnisotropy());
    const ink=new T.MeshBasicMaterial({
      map:texture,alphaTest:.45,alphaToCoverage:true,toneMapped:false,
      polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-1,
    });
    face.add(new T.Mesh(new T.PlaneGeometry(w,h),ink));
    root.add(face);
    if (panel.post) {
      const top=face.position.clone().addScaledVector(normal,-.055);
      const foot=vector(panel.post).addScaledVector(normal,-.055);
      const arm=top.clone().sub(foot);
      const pole=new T.Mesh(new T.CylinderGeometry(.032,.032,arm.length(),10),support);
      pole.position.copy(top).lerp(foot,.5);
      pole.quaternion.setFromUnitVectors(down,arm.normalize());
      root.add(pole);
    }
  }));
  return id=>{for (const [k,root] of groups) root.visible=(k===id);};
}

function streaming(data) {
  const tiles = new Map(), chunks = new Map();
  let field = null, fieldKey = "";
  let anchor = NaN, group = -1;
  async function load(row, id) {
    const s = row[7];
    if (group===id && Math.abs(s-anchor)<25) return;
    const wanted = info => (info.group??0)===id && info.a<=s+508 && info.b>=s-508;
    for(const [item,tile] of tiles) if(!wanted(item)) {tile.dispose();tiles.delete(item);}
    for(const item of chunks.keys()) if(!wanted(item)) chunks.delete(item);
    const roads = data.roads.filter(wanted);
    const sets = data.clouds.filter(wanted);
    const pending = [];
    for(const item of roads) if(!tiles.has(item))
      pending.push(road(item).then(value=>tiles.set(item,value)));
    for(const item of sets) if(!chunks.has(item))
      pending.push(bytes(item.file).then(value=>chunks.set(item,value)));
    await Promise.all(pending);
    const key=sets.map(item=>item.file).join(",");
    if(key!==fieldKey) {
      field?.dispose();
      field=cloud(scene,sets.map(item=>chunks.get(item)));
      fieldKey=key;
    }
    group=id;
    anchor=s;
  }
  return {load,update(){field?.update(camera,renderer);}};
}

async function start() {
  const data = await (await fetch("./scene.json")).json();
  const {route, fps} = data;
  if (!route.length || data.version!==1) throw new Error("Unrecognized 3D replay");
  const dome=light(data.sky);
  const terrain=streaming(data);
  const follow=ribbon(scene,route);
  const updateSignals=signals(data.signals??[],fps);
  const updateSigns=await signs(data.signs??[]);
  const rig=new T.Group();
  const chaseRotation=new T.Quaternion();
  scene.add(rig);
  rig.add(shadow());
  let sampleEgo;
  if(data.ego==="ModelY") {
    const {loadModelY}=await import("./model-y.js");
    sampleEgo=await loadModelY(rig,base);
  } else {
    const car=buildCar(T,{paint:"#abb9c5",detailed:true});
    car.group.rotation.y=Math.PI;
    rig.add(car.group);
    sampleEgo=(row,frame,fps)=>{
      const on=row.length>=23 ? !row[21] || ((frame-row[20])/fps*1.5)%1<.5 : row[13]*1.5%1<.55;
      car.setBrake(!!row[10]);
      car.setBlink(on && !!row[11],on && !!row[12]);
      car.setSteer?.(-T.MathUtils.degToRad(row[9])/13);
      car.setWheelSpin?.((row[19]??row[7])/.365);
    };
  }
  const gl=renderer.getContext();
  const actors=await roadUsers(T,scene,data.vehicles,base,gl.getParameter(gl.SAMPLES));
  const ids=new Uint32Array(route.length);
  for(let i=1;i<route.length;i++)ids[i]=ids[i-1]+Number(route[i][14]);
  const last=route.length-1;
  const defaultView={side:0,back:17.5,up:3.9,look:12,y:.82,x:0,fov:40};
  const above={back:9,up:23,look:2,y:0,fov:63};
  let index=0, playing=false, custom=false, preset={}, request=0;
  let attached=null;
  function size() {
    renderer.setSize(innerWidth,innerHeight);
    camera.aspect=innerWidth/innerHeight;
    camera.updateProjectionMatrix();
  }
  size();
  function aim(pose) {
    const {side,back,up,look,y,x,fov}=Object.assign({},defaultView,pose);
    camera.fov=2*Math.atan(Math.tan(Math.PI*fov/360)/camera.aspect)*180/Math.PI;
    camera.updateProjectionMatrix();
    camera.position.set(side,up,back).applyQuaternion(chaseRotation).add(rig.position);
    controls.target.set(x,y,-look).applyQuaternion(chaseRotation).add(rig.position);
    // Keep the focus near the vehicle even when the lens looks down the road.
    if(look>0 && back>0) controls.target.lerp(camera.position,look/(look+back));
    camera.lookAt(controls.target);
    if(!recording) controls.update();
  }
  function draw() {
    dome.position.copy(camera.position);
    terrain.update();
    renderer.render(scene,camera);
  }
  function tell(i) {
    el("seek").value=String(i);
    const t=(data.first+i)/fps;
    el("clock").textContent=Math.floor(t/60)+":"+(t%60).toFixed(2).padStart(5,"0");
  }
  async function render(j,pose) {
    const i=clamp(Math.round(j),0,last);
    const row=route[i];
    await terrain.load(row,ids[i]);
    const old=rig.position.clone();
    const jump=ids[index]!==ids[i];
    index=i;
    rig.position.fromArray(row);
    rig.quaternion.fromArray(row,3);
    chaseRotation.fromArray(row,row.length>=19?15:3);
    sampleEgo(row,data.first+i,fps);
    follow.show(i);
    updateSignals(i);
    updateSigns(ids[i]);
    actors.setFrame(i);
    if(custom && !pose && !jump) {
      const dt=rig.position.clone().sub(old);
      camera.position.add(dt);
      controls.target.add(dt);
      controls.update();
    } else {
      if(jump) custom=false;
      aim(pose||preset);
    }
    draw();
    if(!recording)tell(i);
  }
  function update(j) {
    const token=++request;
    attached=(attached||Promise.resolve()).then(async()=>{
      if(token===request) await render(j);
    }).catch(err=>{fail(err);playing=false;});
    return attached;
  }
  if(recording) {
    document.querySelector("header").hidden=true;
    el("status").hidden=true;
    return {render, count:route.length, first:data.first, frameRate:fps, canvas:renderer.domElement};
  }
  const seek=el("seek");
  seek.max=last;
  const initial=clamp(Math.round((Number(options.get("t"))||0)*fps)-data.first,0,last);
  await render(initial);
  el("status").hidden=true;
  document.querySelector("footer").hidden=false;
  controls.addEventListener("start",()=>{custom=true;});
  controls.addEventListener("change",()=>{if(custom) draw();});
  addEventListener("resize",()=>{size();update(index);});
  let epoch=0;
  function pause() {playing=false;el("play").textContent="Play";}
  function jumpTo(j) {pause();return update(j);}
  function reset(view) {custom=false;preset=view;return update(index);}
  async function animate(now) {
    if(!playing) return;
    const j=Math.round((now-epoch)*fps/1000);
    if(j!==index) await update(j);
    if(j>=last)pause();
    if(playing)requestAnimationFrame(animate);
  }
  function toggle() {
    if(playing) return pause();
    playing=true;
    epoch=performance.now()-(index===last?0:index)*1000/fps;
    el("play").textContent="Pause";
    requestAnimationFrame(animate);
  }
  function togglePath() {el("path").setAttribute("aria-pressed",String(follow.toggle()));update(index);}
  el("play").onclick=toggle;
  seek.oninput=()=>jumpTo(Number(seek.value));
  el("reset").onclick=()=>reset({});
  el("step").onclick=()=>jumpTo(index+1);
  el("overhead").onclick=()=>reset(above);
  el("path").onclick=togglePath;
  addEventListener("keydown",event=>{
    if(event.altKey||event.metaKey||event.ctrlKey)return;
    const actions={" ":toggle,"1":()=>reset({}),"2":()=>reset(above),p:togglePath,
        ArrowLeft:()=>jumpTo(index-1),ArrowRight:()=>jumpTo(index+1)};
    if(Object.hasOwn(actions,event.key)) {event.preventDefault();actions[event.key]();}
  });
  return {count:route.length, first:data.first};
}
function fail(error) {
  el("status").textContent=location.protocol==="file:" ? "Double-click Open Reality.command in this folder." : error.message;
  el("status").hidden=false;
  console.error(error);
}
window.world=start();
window.world.catch(fail);
