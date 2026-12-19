// Each instance is a stationary 3D Gaussian. Project its covariance into the
// current camera, with depth testing against solid geometry. Only order changes.
import * as T from "three";

const vertexShader = `
precision highp float;
precision highp int;
uniform highp usampler2D samples;
uniform mat4 viewMatrix;
uniform mat4 projectionMatrix;
uniform vec2 viewport;
uniform vec3 cameraPosition;
in vec3 position;
in float indexInCloud;
out vec2 delta;
out vec4 tint;

void main() {
  int k = int(indexInCloud);
  ivec2 at = ivec2((k & 1023) * 2, k >> 10);
  uvec4 p = texelFetch(samples, at, 0);
  uvec4 c = texelFetch(samples, at + ivec2(1,0), 0);
  vec2 xxxy = unpackHalf2x16(c.x);
  vec2 xzyy = unpackHalf2x16(c.y);
  vec2 yzzz = unpackHalf2x16(c.z);
  mat3 cov = mat3(xxxy.x, xxxy.y, xzyy.x, xxxy.y, xzyy.y, yzzz.x, xzyy.x, yzzz.x, yzzz.y);
  vec3 v = mat3(viewMatrix) * (uintBitsToFloat(p.xyz) - cameraPosition);
  float iz = -1.0 / v.z;
  mat3 rows = transpose(mat3(viewMatrix));
  float scale = 0.5 * viewport.y * projectionMatrix[1][1] * iz;
  vec3 jx = (rows[0] + v.x * iz * rows[2]) * scale;
  vec3 jy = (rows[1] + v.y * iz * rows[2]) * scale;
  float xx = dot(jx, cov * jx), xy = dot(jx, cov * jy), yy = dot(jy, cov * jy);
  // A subpixel footprint avoids flicker under minification.
  float avg = 0.5 * (xx + yy) + 0.28;
  float disc = length(vec2(0.5 * (xx - yy), xy));
  float major = max(0.28, avg + disc), minor = max(0.28, avg - disc);
  vec2 axis = abs(xy) < 1e-6 ? (xx > yy ? vec2(1,0) : vec2(0,1))
                              : normalize(vec2(major - yy - 0.28, xy));
  vec2 sigma = min(vec2(160.0), sqrt(vec2(major, minor)));
  tint = vec4(uvec4(p.w, p.w >> 8u, p.w >> 16u, p.w >> 24u) & 255u) / 255.0;
  tint.a *= 1.0 - smoothstep(320.0, 425.0, -v.z);
  delta = position.xy * min(3.2, sqrt(max(0.01, 2.0 * log(255.0 * tint.a + 1.0))));
  vec2 shift = mat2(axis, vec2(-axis.y,axis.x)) * (sigma * delta);
  gl_Position = projectionMatrix * vec4(v, 1.0);
  gl_Position.xy += shift * (2.0 / viewport) * gl_Position.w;
}`;

const fragmentShader = `
precision highp float;
in vec2 delta;
in vec4 tint;
out vec4 pixel;
void main() {
  float a = tint.a * exp(-0.5 * dot(delta, delta));
  if (a < 0.0039) discard;
  pixel = vec4(tint.rgb, min(0.995, a));
}`;

const groupSize = 128;
const boundsCache = new WeakMap();

// Each sphere encloses every centre plus its entire footprint. Reuse these
// bounds when streaming a neighbour. Older unsorted blocks work as well.
function spheres(block) {
  if (boundsCache.has(block)) return boundsCache.get(block);
  const rows = new Float32Array(block);
  const bounds = new Float64Array(4 * Math.ceil(rows.length / (8 * groupSize)));
  for (let first=0, b=0; first<rows.length; first+=8*groupSize, b+=4) {
    let x0=Infinity, y0=Infinity, z0=Infinity, x1=-Infinity, y1=-Infinity, z1=-Infinity, r=0;
    for (let j=first, end=Math.min(first+8*groupSize,rows.length); j<end; j+=8) {
      const x=rows[j], y=rows[j+1], z=rows[j+2];
      x0=Math.min(x,x0); y0=Math.min(y,y0); z0=Math.min(z,z0);
      x1=Math.max(x,x1); y1=Math.max(y,y1); z1=Math.max(z,z1);
      r=Math.max(r,rows[j+7]);
    }
    bounds[b]=(x0+x1)*.5;
    bounds[b+1]=(y0+y1)*.5;
    bounds[b+2]=(z0+z1)*.5;
    bounds[b+3]=.5*Math.hypot(x1-x0,y1-y0,z1-z0)+r+1e-5;
  }
  boundsCache.set(block,bounds);
  return bounds;
}

export function cloud(scene, blocks) {
  const count = blocks.reduce((n, data) => n + data.byteLength / 32, 0);
  if (!count) return { update() {}, dispose() {} };
  const height = Math.ceil(count / 1024);
  if (height > 8192) throw new Error("Too much geometry loaded in one region");
  const array = new Uint32Array(2048 * height * 4);
  let at = 0;
  const groups = [];
  for (const data of blocks) {
    array.set(new Uint32Array(data), at);
    groups.push({first:at/8, end:at/8+data.byteLength/32, bounds:spheres(data)});
    at += data.byteLength / 4;
  }
  const pixels = new T.DataTexture(array, 2048, height, T.RGBAIntegerFormat, T.UnsignedIntType);
  pixels.internalFormat = "RGBA32UI";
  pixels.needsUpdate = true;

  const geometry = new T.InstancedBufferGeometry();
  geometry.setAttribute("position", new T.Float32BufferAttribute([-1,-1,0, 1,-1,0, 1,1,0, -1,1,0], 3));
  geometry.setIndex([0,1,2, 0,2,3]);
  const order = new T.InstancedBufferAttribute(new Float32Array(count), 1);
  order.setUsage(T.DynamicDrawUsage);
  geometry.setAttribute("indexInCloud", order);
  const viewport = new T.Vector2();
  const material = new T.RawShaderMaterial({
    glslVersion: T.GLSL3, vertexShader, fragmentShader, transparent: true, depthWrite: false,
    uniforms: { samples: {value: pixels}, viewport: {value: viewport} },
  });
  const body = new T.Mesh(geometry, material);
  body.frustumCulled = false;
  body.renderOrder = 20;
  scene.add(body);
  const floats = new Float32Array(array.buffer);
  const hist = new Uint32Array(65536);
  const ids = new Uint32Array(count), depths = new Uint16Array(count);
  const last = new T.Matrix4();
  function update(camera, renderer) {
    renderer.getDrawingBufferSize(viewport);
    camera.updateMatrixWorld();
    if (camera.matrixWorldInverse.equals(last) && camera.zoom === update.zoom && camera.fov === update.fov
        && camera.aspect === update.aspect) return;
    update.zoom = camera.zoom;
    update.fov = camera.fov;
    update.aspect = camera.aspect;
    last.copy(camera.matrixWorldInverse);
    const m = camera.matrixWorldInverse.elements;
    const proj = camera.projectionMatrix.elements;
    const sx = 1.02 / proj[0], sy = 1.02 / proj[5];
    let n = 0;
    hist.fill(0);
    for (const {first, end, bounds} of groups) {
      for (let b=0, start=first; b<bounds.length; b+=4, start+=groupSize) {
        const cx=bounds[b], cy=bounds[b+1], cz=bounds[b+2], radius=bounds[b+3];
        const depth=-(m[2]*cx+m[6]*cy+m[10]*cz+m[14]);
        const far=depth+radius;
        if (far < camera.near || depth-radius > 425) continue;
        if (Math.abs(m[0]*cx+m[4]*cy+m[8]*cz+m[12]) > sx*far+radius) continue;
        if (Math.abs(m[1]*cx+m[5]*cy+m[9]*cz+m[13]) > sy*far+radius) continue;
        for (let i=start, limit=Math.min(end,start+groupSize), j=start*8; i<limit; ++i, j+=8) {
          const x = floats[j], y = floats[j+1], z = floats[j+2];
          const d = -(m[2]*x+m[6]*y+m[10]*z+m[14]);
          if (d < camera.near || d > 425) continue;
          const r = floats[j+7];
          if (Math.abs(m[0]*x+m[4]*y+m[8]*z+m[12]) > sx*d+r) continue;
          if (Math.abs(m[1]*x+m[5]*y+m[9]*z+m[13]) > sy*d+r) continue;
          const key = d * 154 | 0;
          ++hist[key];
          ids[n] = i;
          depths[n++] = key;
        }
      }
    }
    let sum = 0;
    for (let k=hist.length-1; k>=0; --k) {
      const value = hist[k];
      hist[k] = sum;
      sum += value;
    }
    for (let k=0; k<n; ++k) order.array[hist[depths[k]]++] = ids[k];
    order.clearUpdateRanges();
    if (n) order.addUpdateRange(0, n);
    order.needsUpdate = true;
    geometry.instanceCount = n;
  }
  return {
    update,
    dispose() {
      scene.remove(body);
      geometry.dispose();
      material.dispose();
      pixels.dispose();
    }
  };
}
