// Optional layers built from the same camera exposures as the splat.
export async function makeReplay(THREE, features, scene, look, M, up, camera, lastPose = Infinity) {
  const loader = new THREE.TextureLoader();
  const surface = new THREE.Group();
  const roadVisibility = [];
  scene.add(surface);
  const texture = async (url) => {
    const map = await loader.loadAsync(url).catch(async () => {
      try { return await loader.loadAsync(url); }
      catch { throw new Error("Cannot read camera texture " + url); }
    });
    map.colorSpace = THREE.SRGBColorSpace;
    map.anisotropy = 4;
    return map;
  };
  if (features?.road) {
    const { tiles } = await fetch("road.json").then(r => r.json());
    const axis = tile => {
      const mid = Math.floor(tile.cols / 2);
      return new THREE.Vector3().fromArray(tile.xyz, 3 * ((tile.rows - 1) * tile.cols + mid))
        .sub(new THREE.Vector3().fromArray(tile.xyz, 3 * mid)).normalize();
    };
    const bends = tiles.some(tile => axis(tile).dot(axis(tiles[0])) < 0.84);
    await Promise.all(tiles.map(async tile => {
      const { rows, cols } = tile;
      const uv = [], faces = [];
      for (let i = 0; i < rows; ++i) for (let j = 0; j < cols; ++j) {
        uv.push(j / (cols - 1), 1 - i / (rows - 1));
        if (i + 1 < rows && j + 1 < cols) {
          const k = i * cols + j;
          faces.push(k, k + 1, k + cols, k + 1, k + 1 + cols, k + cols);
        }
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.Float32BufferAttribute(tile.xyz, 3));
      g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
      g.setIndex(faces);
      g.computeVertexNormals(); // GTAO reads the mesh normals even for unlit road textures.
      const mat = new THREE.MeshBasicMaterial({ map: await texture(tile.map), side: THREE.DoubleSide,
        vertexColors: bends, transparent: true, depthWrite: false, toneMapped: false });
      if (bends) roadVisibility.push(bendMask(THREE, g, tile, M, up, camera));
      mat.forceSinglePass = true;
      const mesh = new THREE.Mesh(g, mat);
      mesh.renderOrder = -20;
      surface.add(mesh);
    }));
    look.adoptOverlay(surface);
  }
  const data = features?.traffic ? await fetch("traffic.json").then(r => r.json()) : null;
  const backdrop = features?.backdrop && new URLSearchParams(location.search).get("detail") !== "0"
    ? await makeBackdrop(THREE, scene, look, texture, data?.signals?.depth) : null;
  const vehicles = [];
  let updateLights;
  if (data) {
    if (data.signals) updateLights = await signals(THREE, data.signals, scene, look, texture, up);
    const sheets = await Promise.all((data.pages ?? []).map(texture));
    for (const track of data.tracks) {
      if (track.frames?.length < 2) continue;
      const photo = track.kind === "cutout";
      if (!photo && !["boxTruck", "hull"].includes(track.kind)) continue;
      const body = photo ? roadUser(THREE, sheets, data.sheet)
        : track.kind === "hull" ? visualHull(THREE, track) : await boxTruck(THREE, track, texture);
      body.scale.setScalar(M);
      look.adoptOverlay(body);
      scene.add(body);
      vehicles.push({ body, photo, frames: track.frames.map(a => ({
        ...a, p: new THREE.Vector3(...a.p), f: photo ? null : new THREE.Vector3(...a.f),
      })) });
    }
  }
  const matrix = new THREE.Matrix4(), forward = new THREE.Vector3(), left = new THREE.Vector3();
  return {
    update(t, show, driving, distance = null, wait = false) {
      surface.visible = show;
      if (show) for (const update of roadVisibility) update(distance !== null);
      updateLights?.(t, show && !driving);
      // Pose interpolation stops at the last sampled camera. Keep the final
      // observed vehicles with it until the next section of the recording.
      t = Math.min(t, lastPose);
      for (const { body, frames, photo } of vehicles) {
        body.visible = show && !driving && t >= frames[0].t && t <= frames.at(-1).t;
        if (!body.visible) continue;
        let lo = 1, hi = frames.length - 1;
        while (lo < hi) {
          const m = (lo + hi) >> 1;
          if (frames[m].t < t) lo = m + 1;
          else hi = m;
        }
        const a = frames[lo - 1], b = frames[lo], k = (t - a.t) / (b.t - a.t);
        body.position.lerpVectors(a.p, b.p, k);
        if (photo) {
          forward.subVectors(camera.position, body.position);
          const end = frames.at(-1).t;
          const fade = Math.min(1, frames[0].t === 0 ? 1 : (t - frames[0].t) * 5, end >= lastPose ? 1 : (end - t) * 5);
          body.userData.blend(a, b, k, fade);
        } else forward.lerpVectors(a.f, b.f, k).normalize();
        left.crossVectors(up, forward).normalize();
        forward.crossVectors(left, up).normalize();
        body.quaternion.setFromRotationMatrix(matrix.makeBasis(left, up, forward));
      }
      return backdrop?.(show && !driving ? distance : null, wait);
    },
  };
}

// A projected ribbon has no knowledge of the trees and buildings between
// the camera and a different street beyond a corner. Fade the far, crosswise
// rows into the original scene while keeping the pavement around the car.
function bendMask(T, geometry, { rows, cols, xyz }, M, up, camera) {
  const opacity = new T.Float32BufferAttribute(new Float32Array(rows * cols * 4).fill(1), 4);
  geometry.setAttribute("color", opacity);
  const centres = Array.from({length: rows}, (_, i) =>
    new T.Vector3().fromArray(xyz, 3 * (i * cols + Math.floor(cols / 2))));
  const tangent = centres.map((_, i) => new T.Vector3()
    .subVectors(centres[Math.min(i + 1, rows - 1)], centres[Math.max(0, i - 1)]).normalize());
  const forward = new T.Vector3();
  const smooth = T.MathUtils.smoothstep;
  return chase => {
    camera.getWorldDirection(forward).projectOnPlane(up).normalize();
    let dirty = false;
    for (let i = 0; i < rows; ++i) {
      const crosswise = 1 - smooth(forward.dot(tangent[i]), 0.53, 0.84);
      const alpha = chase ? 1 - crosswise * smooth(centres[i].distanceTo(camera.position) / M, 29, 55) : 1;
      if (Math.abs(opacity.array[4 * i * cols + 3] - alpha) < 1e-5) continue;
      for (let j = 0; j < cols; ++j) opacity.array[4 * (i * cols + j) + 3] = alpha;
      dirty = true;
    }
    if (dirty) opacity.needsUpdate = true;
  };
}

async function signals(T, data, scene, look, texture, up) {
  const lamps = await Promise.all(data.panels.map(async panel => {
    const states = await Promise.all(panel.states.map(async s => ({ at: s.at, map: await texture(s.map) })));
    // The background photographs are transparent depth meshes. Draw the
    // measured light in the same pass, after the photograph and before road
    // users. Retain normal depth testing for nearer foreground geometry.
    const material = new T.MeshBasicMaterial({ map: states[0].map, toneMapped: false, transparent: true });
    const mesh = new T.Mesh(new T.PlaneGeometry(...panel.size), material);
    mesh.renderOrder = -30;
    mesh.position.fromArray(panel.p);
    mesh.up.copy(up);
    mesh.lookAt(mesh.position.clone().add(new T.Vector3(...panel.f)));
    look.adoptOverlay(mesh);
    scene.add(mesh);
    return { mesh, states };
  }));
  return (time, show) => {
    const index = Math.floor(time * data.fps + 0.0001);
    for (const { mesh, states } of lamps) {
      mesh.visible = show;
      mesh.material.map = states.findLast(s => s.at <= index)?.map ?? states[0].map;
    }
  };
}

// Each incoming texture has a metric depth grid and a calibrated pinhole pose.
// Construct a surface in the scene's world coordinates, not a screen-aligned image.
function depthMesh(T, frame, map) {
  const [cols, rows] = frame.dims, [x0, y0, x1, y1] = frame.frustum;
  const r = frame.R, c = frame.c, z = atob(frame.depth);
  const xyz = [], uv = [], faces = [], colors = [];
  for (let i = 0; i < rows; ++i) for (let j = 0; j < cols; ++j) {
    const k = i * cols + j, u = j / (cols - 1), v = i / (rows - 1);
    const d = (z.charCodeAt(2 * k) + 256 * z.charCodeAt(2 * k + 1)) / 100;
    const x = x0 + u * (x1 - x0), y = y0 + v * (y1 - y0);
    for (let a = 0; a < 3; ++a) xyz.push(c[a] + d * (x * r[a] + y * r[3 + a] + r[6 + a]));
    uv.push(u, 1 - v);
    if (frame.underlay) {
      // Another point on the recorded trajectory sees past the narrow gaps
      // between the front camera and the pillars. Limit the extra view to the
      // edges of its frustum and avoid projecting close objects through the eye.
      const smooth = T.MathUtils.smoothstep;
      const edge = frame.offset < 0 ? smooth(Math.abs(u - 0.5), 0.16, 0.32) : 1;
      colors.push(1, 1, 1, edge * smooth(d, Math.abs(frame.offset) + 10, Math.abs(frame.offset) + 24));
    }
    if (i + 1 < rows && j + 1 < cols)
      faces.push(k, k + cols, k + 1, k + 1, k + cols, k + cols + 1);
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute("position", new T.Float32BufferAttribute(xyz, 3));
  geometry.setAttribute("uv", new T.Float32BufferAttribute(uv, 2));
  if (frame.underlay) geometry.setAttribute("color", new T.Float32BufferAttribute(colors, 4));
  geometry.setIndex(faces);
  geometry.computeVertexNormals();
  const material = new T.MeshBasicMaterial({ map, transparent: true, vertexColors: !!frame.underlay, depthWrite: false,
    toneMapped: false, side: T.DoubleSide });
  material.forceSinglePass = true;
  const mesh = new T.Mesh(geometry, material);
  mesh.visible = false;
  return mesh;
}

async function makeBackdrop(T, scene, look, texture, corrections) {
  const sources = Object.values(await fetch("backdrop.json").then(r => r.json())).filter(x => x.length);
  if (corrections) for (const frames of sources) for (const frame of frames) {
    if (corrections[frame.map]) frame.depth = corrections[frame.map];
  }
  for (const frames of sources.slice()) if (frames[0].fill) {
    sources.push(frames.map(f => ({ ...f, offset: f.fill, underlay: true })));
  }
  const loaded = new Map(), pending = new Map();
  let needed = new Set();
  function load(frame) {
    if (loaded.has(frame)) return;
    if (!pending.has(frame)) pending.set(frame, texture(frame.map).then(map => {
      if (!needed.has(frame)) { map.dispose(); return; }
      const mesh = depthMesh(T, frame, map);
      look.adoptOverlay(mesh);
      scene.add(mesh);
      loaded.set(frame, mesh);
    }).finally(() => pending.delete(frame)));
    return pending.get(frame);
  }
  return (distance, wait) => {
    const pairs = [];
    needed = new Set();
    if (distance !== null) for (const frames of sources) {
      const sample = Math.min(frames.at(-1).s, Math.max(frames[0].s, distance + (frames[0].offset || 0)));
      let a = 0, b = frames.length - 1;
      while (a + 1 < b) {
        const mid = (a + b) >> 1;
        if (frames[mid].s <= sample) a = mid;
        else b = mid;
      }
      const u = Math.min(1, Math.max(0, (sample - frames[a].s) / Math.max(1e-5, frames[b].s - frames[a].s)));
      // Suppress a view far outside the portion supported by image matches.
      const gap = Math.min(Math.abs(distance - frames[a].s), Math.abs(distance - frames[b].s));
      const alpha = (frames[0].underlay ? 0.73 : 0.97) * Math.max(0, Math.min(1, (20 - gap) / 10));
      pairs.push([frames[a], frames[b], u, alpha]);
      for (let k = Math.max(0, a - 1); k <= Math.min(frames.length - 1, b + 2); k++) needed.add(frames[k]);
    }
    for (const [frame, mesh] of loaded) {
      mesh.visible = false;
      if (needed.has(frame)) continue;
      loaded.delete(frame);
      scene.remove(mesh);
      mesh.material.map.dispose();
      mesh.material.dispose();
      mesh.geometry.dispose();
    }
    const draw = () => {
      for (const [a, b, u, alpha] of pairs) {
        const prev = loaded.get(a), next = loaded.get(b);
        const w = next && prev && prev !== next ? alpha * u : 0;
        if (prev) {
          prev.visible = true;
          prev.renderOrder = a.underlay ? -50 : -40;
          prev.material.opacity = (alpha - w) / (1 - w);
        }
        if (next && next !== prev) {
          next.visible = true;
          next.renderOrder = a.underlay ? -49 : -39;
          next.material.opacity = prev ? w : alpha;
        }
      }
    };
    const loading = Array.from(needed, load).filter(Boolean);
    if (wait && loading.length) return Promise.all(loading).then(draw);
    if (loading.length) Promise.all(loading).catch(e => console.warn("Camera texture unavailable", e));
    draw();
  };
}

function contact(T, root, width, length, z) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 128;
  const ctx = canvas.getContext("2d");
  const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  g.addColorStop(0, "rgba(0,0,0,.8)");
  g.addColorStop(0.58, "rgba(0,0,0,.47)");
  g.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const shadow = new T.Mesh(new T.PlaneGeometry(width * 1.65, length * 1.55),
    new T.MeshBasicMaterial({ map: new T.CanvasTexture(canvas), transparent: true, depthWrite: false, toneMapped: false }));
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.set(0, 0.02, z);
  shadow.renderOrder = -5;
  root.add(shadow);
  return shadow;
}

// Visible surfaces only. A view-dependent photograph is rooted on the fitted road,
// with an elliptical contact shadow. These are deliberately separate from the 3D truck.
function roadUser(T, sheets, pixels) {
  const root = new T.Group();
  const geometry = new T.PlaneGeometry(1, 1);
  geometry.translate(0, 0.5, 0);
  const material = new T.MeshBasicMaterial({ map: sheets[0], toneMapped: false,
    transparent: true, depthWrite: true, alphaTest: 0.2 });
  const image = new T.Mesh(geometry, material);
  image.renderOrder = 0;
  root.add(image);
  const shadow = contact(T, root, 1, 1, 0);
  let prev = null;
  root.userData.blend = (a, b, k, opacity) => {
    const rect = k < 0.5 ? a.rect : b.rect;
    if (rect !== prev) {
      const [sheet, x, y, w, h] = rect;
      const l = x / pixels, r = (x + w) / pixels, t = 1 - y / pixels, bot = 1 - (y + h) / pixels;
      material.map = sheets[sheet];
      geometry.attributes.uv.array.set([l,t, r,t, l,bot, r,bot]);
      geometry.attributes.uv.needsUpdate = true;
      prev = rect;
    }
    const width = a.size[0] + (b.size[0] - a.size[0]) * k;
    const height = a.size[1] + (b.size[1] - a.size[1]) * k;
    image.scale.set(width, height, 1);
    shadow.scale.set(width, Math.min(2.4, width * 0.65), 1);
    shadow.material.opacity = opacity * 0.82;
    material.opacity = opacity;
  };
  return root;
}

// A closed surface obtained from multiple silhouettes of a stopped road user.
// Each vertex carries a measured colour or a subdued fill for an unseen area.
function visualHull(T, track) {
  const [cols, rows] = track.dims, n = cols * rows;
  const bytes = Uint8Array.from(atob(track.buffer), c => c.charCodeAt(0));
  if (bytes.length !== 9 * n) throw new Error("Malformed vehicle surface");
  const data = new DataView(bytes.buffer);
  const xyz = new Float32Array(3 * n), rgb = new Float32Array(3 * n), faces = [];
  const linear = Float32Array.from({ length: 256 }, (_, i) =>
    i < 11 ? i / (255 * 12.92) : ((i / 255 + 0.055) / 1.055) ** 2.4);
  for (let k = 0; k < n; k++) {
    for (let a = 0; a < 3; a++) {
      xyz[3*k+a] = data.getInt16(9*k + a*2, true) / 1000;
      rgb[3*k+a] = linear[bytes[9*k+6+a]];
    }
    if (k + cols < n) {
      const j = (k + 1) % cols === 0 ? k - cols + 1 : k + 1;
      faces.push(k, j, k+cols, j, j+cols, k+cols);
    }
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute("position", new T.BufferAttribute(xyz, 3));
  geometry.setAttribute("color", new T.BufferAttribute(rgb, 3));
  geometry.setIndex(faces);
  geometry.computeVertexNormals();
  const root = new T.Group();
  const material = new T.MeshBasicMaterial({ vertexColors: true, toneMapped: false, side: T.DoubleSide });
  root.add(new T.Mesh(geometry, material));
  contact(T, root, track.size[0], track.size[2], 0);
  return root;
}

async function boxTruck(T, track, texture) {
  const { width: w, height: h, sill, boxLength: len, rearAxle } = track;
  const [rear, side] = await Promise.all(["rear","side"].map(x => texture("traffic/" + x + ".png")));
  const root = new T.Group();
  // The measured rear face is the local origin. Body axes are left, up, forward.
  const matte = color => new T.MeshBasicMaterial({ color, toneMapped: false });
  const paint = matte(0xa6b1a9), bright = matte(0xbcc4bd), metal = matte(0x687472);
  const rubber = matte(0x1b2223), dark = matte(0x313d3e), steel = matte(0x505c5c);
  const add = (geometry, material, x, y, z) => {
    const m = new T.Mesh(geometry, material);
    m.position.set(x, y, z);
    root.add(m);
    return m;
  };
  const block = (x, y, z, dx, dy, dz, mat) => add(new T.BoxGeometry(dx, dy, dz), mat, x, y, z);
  const face = (map, size, x, y, z, yaw) => {
    const m = add(new T.PlaneGeometry(size, h - sill),
      new T.MeshBasicMaterial({ map, toneMapped: false }), x, y, z);
    m.rotation.y = yaw;
  };
  const mid = (h + sill) / 2;
  block(0, mid, len / 2, w, h - sill, len, paint);
  face(rear, w, 0, mid, -0.005, Math.PI);
  face(side, len, w / 2 + 0.005, mid, len / 2, Math.PI / 2);
  face(side, len, -w / 2 - 0.005, mid, len / 2, -Math.PI / 2);
  block(0, h + 0.01, len / 2, w, 0.02, len, bright);
  for (let z = 0.17; z < len; z += 0.64) block(0, h + 0.022, z, w - 0.08, 0.006, 0.022, paint);
  block(0, sill - 0.09, len / 2 + 0.5, 1.65, 0.25, len + 1.2, dark);
  block(0, sill - 0.065, 0, w - 0.17, 0.14, 0.18, rubber);
  block(0, 0.41, -0.07, w, 0.09, 0.16, dark);
  block(0, 0.44, -0.16, w, 0.026, 0.035, metal);
  block(0, 0.35, rearAxle, 1.9, 0.1, 0.13, dark);
  block(0, 0.89, len + 1.03, 1.99, 0.85, 2.08, paint);
  block(0, 1.63, len + 0.64, 1.88, 0.77, 1.26, dark);
  block(0, 2.03, len + 0.61, 1.95, 0.12, 1.34, bright);
  block(0, 0.71, len + 2.1, 1.89, 0.25, 0.08, steel);
  block(0, 1.04, len + 2.09, 1.12, 0.34, 0.04, rubber);
  const wheels = new T.CylinderGeometry(0.37, 0.37, 0.32, 32);
  const hubs = new T.CylinderGeometry(0.213, 0.213, 0.333, 20);
  for (const sign of [-1, 1]) {
    block(sign * (w / 2 - 0.02), h, len / 2, 0.05, 0.077, len + 0.02, metal);
    block(sign * 0.73, 0.59, 0.025, 0.075, 0.34, 0.09, dark);
    block(sign * 0.93, 0.38, rearAxle - 0.52, 0.38, 0.39, 0.035, rubber);
    block(sign * 1.06, 1.58, len + 0.85, 0.2, 0.23, 0.1, dark);
    for (const z of [rearAxle, len + 1.46]) {
      const x = sign * (z === rearAxle ? 0.94 : 0.88);
      add(wheels, rubber, x, 0.37, z).rotation.z = Math.PI / 2;
      add(hubs, steel, x, 0.37, z).rotation.z = Math.PI / 2;
    }
  }
  contact(T, root, w, len + 1.9, (len + 1.9) / 2);
  return root;
}
