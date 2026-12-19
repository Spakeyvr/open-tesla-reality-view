"use strict";

const byId = id => document.getElementById(id);
const master = byId("master"), scrub = byId("scrub"), stage = byId("stage");
const source = byId("source"), ctx = source.getContext("2d", { alpha: false });
const cameraNames = {
  front: "Front", left_pillar: "Left pillar", right_pillar: "Right pillar",
  left_repeater: "Left repeater", right_repeater: "Right repeater", back: "Rear"
};
const videos = new Map();
const limit = (x, a, b) => Math.min(b, Math.max(a, x));
const stamp = t => Math.floor(t / 60) + ":" + String((Math.floor(t * 100 + 1e-5) % 6000 / 100).toFixed(2)).padStart(5, "0");
const setText = (node, text) => { if (node.textContent !== String(text)) node.textContent = text; };

function fail(message) {
  byId("error").hidden = false;
  byId("error").textContent = message;
  byId("start").hidden = true;
}

async function start() {
  const response = await fetch("drive.json");
  if (!response.ok) throw new Error("Missing drive metadata");
  const { fps, speed, sequence, chapters, gaps, credit } = await response.json();
  const last = speed.length - 1;
  let index = 0, selected = "front", mode = "replay", metric = true, playing = false;
  let chapter = -1, rate = 1, syncClock = -1, dragging = false, resume = false;
  let waiting = false, started = false, recentSeek = -1;
  const proportion = i => Math.max(0, Math.min(i / last, 1));
  const position = i => 100 * proportion(i) + "%";
  const speedLabel = i => Math.round(speed[i] * (metric ? 3.6 : 2.236936));
  const jumpSeconds = n => (n / fps).toFixed(2) + " s";
  const unit = () => metric ? "km/h" : "mph";
  const plot = byId("chart");
  const progress = byId("progress").firstElementChild;
  const graph = [];
  const top = Math.max(1, ...speed);
  const bins = Math.min(1200, speed.length);
  for (let b = 0; b < bins; b++) {
    const i = Math.round(last * b / (bins - 1));
    graph.push((b ? "L" : "M") + (1200 * proportion(i)).toFixed(2) + " " + (38 - 35 * speed[i] / top).toFixed(2));
  }
  for (const id of ["line","playedLine"]) byId(id).setAttribute("d", graph.join(" "));
  for (const id of ["area","playedArea"]) byId(id).setAttribute("d", graph.join(" ") + " L1200 40H0Z");
  const addTick = (i, gap) => {
    const line = document.createElement("i");
    line.style.left = position(i);
    if (gap) line.className = "skip";
    byId("marks").appendChild(line);
  };
  chapters.forEach((c, i) => {
    byId("chapter").add(new Option(c.title, String(i)));
    if (i) addTick(c.begin, false);
  });
  for (const g of gaps) {
    addTick(g.at, true);
    const link = document.createElement("button");
    link.textContent = stamp(g.at/fps) + " · +" + jumpSeconds(g.missing);
    link.addEventListener("click", () => { byId("about").close(); pause(); seek(g.at); });
    byId("gaps").append(link);
  }
  byId("stats").textContent = speed.length.toLocaleString("en-US") + " synchronized frames per camera at "
    + fps + " fps. " + chapters.length + " reconstructed sections and " + gaps.length + " gaps in the recording.";
  if (credit) {
    const p = byId("credits");
    p.hidden = false;
    p.textContent = credit;
  }
  byId("duration").textContent = stamp(speed.length / fps);
  scrub.max = last;
  byId("open3d").hidden = !chapters.some(c => c.scene);
  byId("open3d").addEventListener("click", () => pause());

  function update(i) {
    index = limit(Math.round(i), 0, last);
    if (!dragging) scrub.value = index;
    setText(byId("elapsed"), stamp(index/fps));
    setText(byId("sequence"), String(sequence[index]).padStart(5, "0"));
    setText(byId("speed"), speedLabel(index));
    setText(byId("unit"), unit());
    byId("cursor").style.left = position(index);
    progress.setAttribute("width", proportion(index)*1200);
    scrub.setAttribute("aria-valuetext", stamp(index/fps) + " at " + speedLabel(index) + " " + unit());
    if (chapter < 0 || index < chapters[chapter].begin || index >= chapters[chapter].end) {
      chapter = chapters.findIndex(c => c.begin <= index && index < c.end);
      byId("chapter").value = chapter;
    }
    const c = chapters[chapter], open = byId("open3d");
    open.hidden = !c.scene;
    if (c.scene) open.href = c.scene + "/?intro=0&paused=1&units=" + (metric ? "kmh" : "mph")
      + "#t=" + ((index-c.offset)/fps).toFixed(6) + "&cam=chase";
    const g = gaps.findLast(g => index >= g.at && index < g.at + fps*1.35);
    byId("jump").hidden = !g;
    if (g) setText(byId("jump"), "Recording gap  ·  +" + jumpSeconds(g.missing));
  }

  function paint() {
    if (mode === "replay") return;
    const v = videos.get(selected);
    if (v.readyState < 2 || !v.videoWidth) return;
    if (source.width !== v.videoWidth || source.height !== v.videoHeight) {
      source.width = v.videoWidth;
      source.height = v.videoHeight;
    }
    ctx.drawImage(v, 0, 0);
  }
  const tiles = {};
  for (const [cam, label] of Object.entries(cameraNames)) {
    const tile = document.createElement("button"), video = document.createElement("video");
    tile.setAttribute("title", "Compare " + label.toLowerCase() + " with the 3D replay");
    tile.setAttribute("aria-pressed", "false");
    tile.dataset.camera = cam;
    video.muted = true;
    video.playsInline = true;
    video.preload = "metadata";
    video.setAttribute("aria-hidden", "true");
    video.addEventListener("loadedmetadata", () => { video.currentTime = (index + 0.02) / fps; });
    video.addEventListener("seeked", () => { if (cam === selected) paint(); });
    video.addEventListener("loadeddata", () => { if (cam === selected) paint(); });
    video.addEventListener("error", () => fail(label + " video could not be opened."));
    video.src = "cams/" + cam + ".mp4";
    tile.append(video, Object.assign(document.createElement("span"), {textContent: label}));
    tile.addEventListener("click", () => {
      selected = cam;
      show(mode === "camera" ? "camera" : "split");
    });
    byId("feeds").append(tile);
    videos.set(cam,video);
    tiles[cam] = tile;
  }

  function show(next) {
    mode = next;
    stage.dataset.mode = mode;
    byId("fit").hidden = mode !== "split";
    byId("sourceName").textContent = cameraNames[selected];
    document.querySelectorAll("nav button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.mode === mode)));
    for (const [cam, tile] of Object.entries(tiles))
      tile.setAttribute("aria-pressed", String(cam === selected && mode !== "replay"));
    paint();
  }
  function controls() {
    const btn = byId("toggle");
    btn.setAttribute("aria-label", playing ? "Pause" : "Play");
    btn.querySelector("use").setAttribute("href", playing ? "#svg-pause" : "#svg-play");
    byId("start").hidden = started || playing;
  }
  function pause() {
    playing = false;
    waiting = false;
    master.pause();
    for (const v of videos.values()) v.pause();
    controls();
    if (!master.seeking && !dragging && master.readyState >= 2 && recentSeek < 0) {
      update(Math.floor(master.currentTime*fps + 1e-5));
      align(true);
    }
  }
  function resumeFeeds() {
    for (const v of videos.values()) {
      if (v.ended && index < last) v.currentTime = index/fps;
      v.playbackRate = rate;
      if (v.paused) v.play().catch(e => { if (e.name !== "AbortError") console.warn("Preview paused", e); });
    }
  }
  async function play() {
    if (index >= last) seek(0);
    started = true;
    playing = true;
    controls();
    master.playbackRate = rate;
    resumeFeeds();
    try { await master.play(); }
    catch (e) { if (e.name !== "AbortError") { pause(); fail("This browser could not start the replay."); } }
  }
  function align(force = false) {
    const t = force ? (index + 0.02)/fps : master.currentTime;
    for (const v of videos.values()) {
      if (!v.readyState) continue;
      const delta = t - v.currentTime;
      if (force || (Math.abs(delta) > 0.16 && !v.seeking)) {
        if (Math.abs(delta) > 0.25/fps || (force && Math.floor(v.currentTime * fps) !== index)) v.currentTime = t;
        v.playbackRate = rate;
      } else if (playing && !v.seeking) {
        const adjusted = rate * (1 + limit(delta * 1.15, -0.07, 0.07));
        v.playbackRate = Math.abs(delta) < 0.5/fps ? rate : adjusted;
      }
    }
  }
  function seek(i) {
    if (!started) { started = true; controls(); }
    update(i);
    recentSeek = index;
    // A small positive offset selects the desired frame at an exact MP4 boundary.
    master.currentTime = (index + 0.02)/fps;
    align(true);
    if (playing) resumeFeeds();
  }
  function step(n) { pause(); seek(index + n); }
  function toggle() { if (playing) pause(); else play(); }
  function tick(now) {
    if (playing && !master.paused && !master.seeking && !waiting && !dragging) {
      update(Math.floor(master.currentTime * fps + 1e-5));
      if (now - syncClock > 160) { align(); syncClock = now; }
      paint();
    }
    requestAnimationFrame(tick);
  }
  master.addEventListener("waiting", () => {
    if (!playing) return;
    waiting = true;
    for (const v of videos.values()) v.pause();
  });
  master.addEventListener("playing", () => { waiting = false; if (playing) resumeFeeds(); });
  master.addEventListener("seeked", () => {
    recentSeek = -1;
    if (!playing) { align(true); paint(); }
  });
  master.addEventListener("ended", () => { pause(); update(last); align(true); });
  master.addEventListener("error", () => fail("The 3D replay video could not be opened."));
  master.addEventListener("loadedmetadata", () => {
    if (Math.abs(master.duration * fps - speed.length) > 0.51)
      fail("The video length differs from the synchronized drive.");
    const params = new URLSearchParams(location.hash.slice(1));
    if (params.has("frame") && Number.isInteger(+params.get("frame"))) seek(+params.get("frame"));
  });
  master.src = "Drive.mp4";
  document.querySelectorAll("nav button").forEach(b => b.addEventListener("click", () => show(b.dataset.mode)));
  byId("toggle").onclick = toggle;
  byId("prev").onclick = () => step(-1);
  byId("next").onclick = () => step(1);
  byId("units").onclick = () => { metric = !metric; update(index); };
  byId("fit").onclick = e => {
    const fit = stage.dataset.fit !== "true";
    stage.dataset.fit = String(fit);
    e.currentTarget.setAttribute("aria-pressed", String(fit));
    e.currentTarget.textContent = fit ? "Fill" : "Fit both";
    e.currentTarget.title = fit ? "Zoom in on the centre of both frames" : "Show the full width of both frames";
  };
  stage.addEventListener("click", e => { if (!e.target.closest("#units,#fit")) toggle(); });
  stage.addEventListener("dblclick", e => { if (!e.target.closest("button")) fullscreen(); });
  byId("chapter").onchange = e => seek(chapters[+e.target.value].begin);
  byId("info").onclick = () => { pause(); byId("about").showModal(); };
  byId("close").onclick = () => byId("about").close();
  byId("rate").onchange = e => {
    rate = Number(e.target.value);
    master.playbackRate = rate;
    for (const v of videos.values()) v.playbackRate = rate;
  };
  scrub.onpointerdown = () => { dragging = true; resume = playing; pause(); };
  scrub.oninput = () => seek(Number(scrub.value));
  function finishDrag() {
    if (!dragging) return;
    dragging = false;
    seek(Number(scrub.value));
    if (resume) play();
  }
  window.addEventListener("pointerup", finishDrag);
  window.addEventListener("pointercancel", finishDrag);
  scrub.onpointermove = event => {
    const box = plot.getBoundingClientRect();
    const p = limit((event.clientX - box.left) / box.width, 0, 1);
    const i = Math.round(p*last), hover = byId("hover");
    hover.textContent = stamp(i/fps) + "  ·  " + speedLabel(i) + " " + unit();
    hover.hidden = false;
    hover.style.left = limit(p*box.width,78,box.width-78) + "px";
  };
  scrub.onpointerleave = () => { byId("hover").hidden = true; };

  async function fullscreen() {
    if (!document.fullscreenEnabled) return;
    if (document.fullscreenElement) await document.exitFullscreen();
    else await byId("deck").requestFullscreen();
  }
  byId("full").hidden = !document.fullscreenEnabled;
  byId("full").onclick = fullscreen;
  document.addEventListener("fullscreenchange", () =>
    byId("full").setAttribute("aria-label", document.fullscreenElement ? "Exit full screen" : "Full screen"));
  window.addEventListener("keydown", event => {
    if (byId("about").open || event.ctrlKey || event.altKey || event.metaKey || event.target.tagName === "SELECT") return;
    if (event.code === "Space" && event.target.tagName !== "BUTTON") toggle();
    else if (event.key === "ArrowRight" || event.key === "ArrowLeft")
      step((event.key === "ArrowRight" ? 1 : -1) * (event.shiftKey ? 5 * fps : 1));
    else if (event.code === "KeyF") fullscreen();
    else return;
    event.preventDefault();
  });
  update(0);
  controls();
  requestAnimationFrame(tick);
}

start().catch(e => { console.error(e); fail("Open this folder with the included replay launcher."); });
