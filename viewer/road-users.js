// Coordinates, interleaved mesh layout and pose rows match tsplat/reality/vehicles.py.
// One indexed draw per body including solid wheels, plus a soft ground shadow.
const bodyVertex = `
  #include <common>
  #include <logdepthbuf_pars_vertex>
  uniform vec2 spin;
  uniform vec3 hubs;
  varying vec2 texel;
  varying vec3 eyeRay;
  varying vec3 surface;
  varying float sky;
  void main() {
    vec3 p = position;
    vec3 n = normal;
    texel = abs(uv);
    if (uv.x < 0.0) {
      // The axle is parallel to X. Forward is -Z in the exported scene.
      vec2 hub = vec2(hubs.z, p.z > 0.0 ? hubs.x : hubs.y);
      mat2 roll = mat2(spin.x, -spin.y, spin.y, spin.x);
      p.yz = hub + roll * (p.yz - hub);
      n.yz = roll * n.yz;
    }
    vec4 view = modelViewMatrix * vec4(p, 1.0);
    eyeRay = -view.xyz;
    surface = normalMatrix * n;
    sky = max(n.y, 0.0);
    gl_Position = projectionMatrix * view;
    #include <logdepthbuf_vertex>
  }
`;

const bodyFragment = `
  #include <logdepthbuf_pars_fragment>
  uniform sampler2D atlas;
  uniform float visibility;
  uniform float coverageSamples;
  varying vec2 texel;
  varying vec3 eyeRay;
  varying vec3 surface;
  varying float sky;
  void main() {
    // Cover individual multisamples, not entire pixels. Use the same mask on
    // every face so that the nearest surface still wins each depth test.
    float coverage = 1.0;
    if (visibility < 1.0) {
      float noise = fract(52.982 * fract(dot(gl_FragCoord.xy, vec2(0.06711, 0.00584))));
      float n = visibility * coverageSamples;
      coverage = (floor(n) + float(fract(n) > noise)) / coverageSamples;
      if (coverage == 0.0) discard;
    }
    #include <logdepthbuf_fragment>
    vec3 paint = texture2D(atlas, texel).rgb;
    float facing = abs(dot(normalize(surface), normalize(eyeRay)));
    float rim = pow(max(0.0, 1.0 - facing), 4.0);
    // The atlas already includes daylight from the real camera exposures.
    vec3 color = paint * (0.925 + 0.095 * sky) + vec3(0.023, 0.026, 0.030) * rim;
    gl_FragColor = vec4(color, coverage);
    #include <colorspace_fragment>
  }
`;

const shadowVertex = `
  #include <common>
  #include <logdepthbuf_pars_vertex>
  varying vec2 xz;
  void main() {
    xz = vec2(position.x, -position.y);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    #include <logdepthbuf_vertex>
  }
`;

const shadowFragment = `
  #include <logdepthbuf_pars_fragment>
  uniform vec4 footprint;
  uniform float boxBody;
  uniform float visibility;
  varying vec2 xz;
  void main() {
    #include <logdepthbuf_fragment>
    // A wide raised cargo floor extends back beyond the axle. Its
    // penumbra is broader, with a tighter shadow at the paired tires.
    vec2 d = abs(xz) - footprint.xy * mix(vec2(0.33, 0.375), vec2(0.385, 0.438), boxBody);
    float edge = length(max(d, 0.0)) - 0.129;
    float broad = max(0.0, edge);
    float tight = max(0.0, edge + 0.07);
    float lateral = abs(xz.x) - mix(0.435, 0.40, boxBody) * footprint.x;
    float axle = min(abs(xz.y - footprint.z), abs(xz.y - footprint.w));
    float contact = exp(-lateral*lateral / mix(0.023, 0.058, boxBody) - axle*axle / 0.074);
    float shade = 0.38 * exp(-broad*broad / mix(0.104, 0.236, boxBody))
                + 0.31 * exp(-tight*tight / mix(0.028, 0.055, boxBody));
    gl_FragColor = vec4(0.0, 0.0, 0.0, visibility * min(0.92, shade + 0.41 * contact));
  }
`;

function build(T, buffer, info, atlas, samples) {
  const { offset, count, vertices, indices, axles, size } = info;
  const poses = new Float32Array(buffer, offset, count * 9);
  const packed = new Float32Array(buffer, offset + poses.byteLength, vertices * 8);
  const triangles = new Uint16Array(buffer, packed.byteOffset + packed.byteLength, indices);
  const vbo = new T.InterleavedBuffer(packed, 8);
  const geometry = new T.BufferGeometry();
  geometry.setAttribute("position", new T.InterleavedBufferAttribute(vbo, 3, 0));
  geometry.setAttribute("normal", new T.InterleavedBufferAttribute(vbo, 3, 3));
  geometry.setAttribute("uv", new T.InterleavedBufferAttribute(vbo, 2, 6));
  geometry.setIndex(new T.BufferAttribute(triangles, 1));

  atlas.flipY = false;
  atlas.colorSpace = T.SRGBColorSpace;
  atlas.anisotropy = 4;
  const spin = new T.Vector2(1, 0);
  const visibility = { value: 1 };
  const body = new T.Mesh(geometry, new T.ShaderMaterial({
    uniforms: {
      atlas: { value: atlas },
      spin: { value: spin },
      hubs: { value: new T.Vector3(axles[0], axles[1], info.radius) },
      coverageSamples: { value: samples },
      visibility,
    },
    vertexShader: bodyVertex, fragmentShader: bodyFragment,
    alphaToCoverage: samples > 1,
    side: T.DoubleSide, toneMapped: false,
  }));
  body.name = "Traffic " + info.id;
  body.visible = false;
  const plane = new T.PlaneGeometry(size[0] + 1.54, size[2] + 1.66);
  const shadow = new T.Mesh(plane, new T.ShaderMaterial({
    uniforms: {
      footprint: { value: new T.Vector4(size[0], size[2], axles[0], axles[1]) },
      boxBody: { value: info.kind === 3 ? 1 : 0 },
      visibility,
    },
    vertexShader: shadowVertex, fragmentShader: shadowFragment,
    depthWrite: false, transparent: true, toneMapped: false,
    polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1,
  }));
  shadow.name = "Contact shadow";
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.y = 0.012;
  body.add(shadow);
  return { info, poses, body, shadow, atlas, spin, visibility };
}

function update(car, frame, next) {
  const { info, poses, body, visibility, spin } = car;
  const local = frame - info.first;
  body.visible = local >= 0 && local < info.count;
  if (!body.visible) return;
  const index = Math.floor(local);
  const a = index * 9;
  const b = Math.min(index + 1, info.count - 1) * 9;
  const f = local - index;
  const mix = k => poses[a + k] + f * (poses[b + k] - poses[a + k]);
  body.position.set(mix(0), mix(1), mix(2));
  body.quaternion.fromArray(poses, a + 3);
  if (f) body.quaternion.slerp(next.fromArray(poses, b + 3), f);
  const phase = mix(7);
  spin.set(Math.cos(phase), Math.sin(phase));
  visibility.value = mix(8);
  body.visible = visibility.value > 0;
}

export async function roadUsers(T, scene, data, base, samples = 1) {
  if (!data?.tracks?.length) return { setFrame() {}, dispose() {} };
  const response = await fetch(new URL(data.file, base));
  if (!response.ok) throw new Error("Cannot load traffic geometry (" + response.status + ")");
  const buffer = await response.arrayBuffer();
  const loader = new T.TextureLoader();
  const cars = [];
  const next = new T.Quaternion();
  const resident = new Set();
  let pixels = 0;

  // Keep the source image handles for instant seeks. Only retain a working
  // set of recently displayed mipmapped textures on the GPU.
  function setFrame(j) {
    for (const car of cars) {
      update(car, j, next);
      if (!car.body.visible) continue;
      if (!resident.delete(car)) {
        pixels += car.atlas.image.width * car.atlas.image.height;
        car.atlas.needsUpdate = true;
      }
      resident.add(car);
    }
    for (const car of resident) {
      if (pixels <= 12 * 1024 * 1024) break;
      if (car.body.visible) continue;
      resident.delete(car);
      pixels -= car.atlas.image.width * car.atlas.image.height;
      car.atlas.dispose();
    }
  }

  function dispose() {
    for (const { body, shadow, atlas } of cars) {
      scene.remove(body);
      body.geometry.dispose();
      body.material.dispose();
      shadow.geometry.dispose();
      shadow.material.dispose();
      atlas.dispose();
    }
    cars.length = 0;
    resident.clear();
  }

  // Bounded parallel decoding and deterministic scene order. Wait for in-flight
  // loads on failure so no dangling materials can appear after disposal.
  let index = 0, failure;
  async function load() {
    while (!failure && index < data.tracks.length) {
      const row = data.tracks[index++];
      try {
        const atlas = await loader.loadAsync(new URL(row.atlas, base).href);
        cars.push(build(T, buffer, row, atlas, Math.max(1, samples)));
      } catch (error) {
        failure = error;
      }
    }
  }
  await Promise.all(Array.from({ length: Math.min(4, data.tracks.length) }, load));
  if (failure) {
    dispose();
    throw failure;
  }
  cars.sort((a, b) => a.info.id - b.info.id);
  for (const car of cars) scene.add(car.body);
  return { setFrame, dispose };
}
