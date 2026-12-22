const FLOOD = 4;        // inches that count as a flood
const FLAG_LASTS = 4;   // a flag covers the next hour (four 15-minute steps)
const get = (id) => document.getElementById(id);

const map = L.map("map", { preferCanvas: false, scrollWheelZoom: false }).setView([40.7, -73.93], 11);
map.attributionControl.addAttribution("Streets and shoreline: NYC Open Data");
L.geoJSON(CITY.land, { interactive: false, style: { color: "#9fb0b8", weight: 1, fillColor: "#ffffff", fillOpacity: 1 } }).addTo(map);
L.geoJSON(CITY.roads, { interactive: false, style: { color: "#c9d3d7", weight: 1.2 } }).addTo(map);

let storm, markers = [], chosen = null, timer = null;

function stateAt(corner, step) {
  const wet = corner.depth ? corner.depth[step] >= FLOOD : false;
  const flagged = corner.flags.some((flag) => step >= flag && step < flag + FLAG_LASTS);
  if (wet) return flagged ? "hit" : "missed";
  return flagged ? "flagged" : "dry";
}

const LOOKS = {
  dry: { radius: 3, color: "#7d8d95", fillColor: "#a9b7bd", weight: 0, fillOpacity: 0.8 },
  flagged: { radius: 7, color: "#f6c211", fillColor: "#f6c211", weight: 2, fillOpacity: 0.95 },
  hit: { radius: 9, color: "#f6c211", fillColor: "#1668a8", weight: 4, fillOpacity: 1 },
  missed: { radius: 9, color: "#1668a8", fillColor: "#1668a8", weight: 3, fillOpacity: 1 },
};

function drawRuler(inches) {
  const ground = 205, scale = 5.2;
  const height = Math.min(inches, 36) * scale;
  let marks = "";
  for (const mark of [4, 12, 24, 36]) {
    const y = ground - mark * scale;
    marks += `<line x1="34" x2="46" y1="${y}" y2="${y}" stroke="#1f2a30" stroke-width="2"/><text x="28" y="${y + 5}" text-anchor="end" font-size="14" fill="#1f2a30">${mark}</text>`;
  }
  get("ruler").innerHTML = `
    <g fill="#c3cdd2"><path d="M82 ${ground - 48} l30 -4 l26 -38 h58 l30 38 l26 6 v34 h-170 z"/></g>
    <g fill="#1f2a30"><circle cx="116" cy="${ground - 14}" r="14"/><circle cx="218" cy="${ground - 14}" r="14"/></g>
    <rect x="46" y="${ground - height}" width="226" height="${height}" fill="#1668a8" opacity="0.72"/>
    <line x1="46" x2="46" y1="14" y2="${ground}" stroke="#1f2a30" stroke-width="3"/>
    <rect x="0" y="${ground}" width="280" height="10" fill="#1f2a30"/>${marks}
    <text x="46" y="238" font-size="15" font-weight="600" fill="#1f2a30">${inches.toFixed(1)} inches of water now</text>`;
}

function describe(corner, step) {
  if (!corner) { drawRuler(0); return; }
  get("name").textContent = corner.name;
  let text = `${corner.borough}. Never reached 4 inches in this storm.`;
  if (corner.flags.length && !corner.rise) text = `${corner.borough}. A false flag: it never reached 4 inches.`;
  if (corner.rise) {
    text = `${corner.borough}. Water began rising at ${corner.rise} and reached ${corner.most} inches. `;
    if (corner.warning === null) text += "The model never flagged it.";
    else if (corner.warning > 0) text += `Flagged ${corner.warning} minutes before that.`;
    else text += `Flagged ${-corner.warning} minutes too late.`;
  }
  get("detail").textContent = text;
  drawRuler(corner.depth ? corner.depth[step] : 0);
}

function show(step) {
  const count = { flagged: 0, hit: 0, missed: 0, dry: 0 };
  storm.corners.forEach((corner, number) => {
    const state = stateAt(corner, step);
    count[state] += 1;
    if (markers[number].state !== state) {
      markers[number].setStyle(LOOKS[state]).setRadius(LOOKS[state].radius);
      if (state === "hit" || state === "missed") markers[number].bringToFront();
      markers[number].state = state;
    }
  });
  for (const name of ["flagged", "hit", "missed"]) get("n-" + name).textContent = count[name];
  get("time").value = step;
  get("clock").textContent = storm.times[step];
  get("time").setAttribute("aria-valuetext", storm.times[step]);
  describe(chosen, step);
}

function stop() { clearInterval(timer); timer = null; get("play").textContent = "Play"; }

function choose(number) {
  stop();
  storm = DATA.storms[number];
  markers.forEach((marker) => marker.remove());
  chosen = null;
  get("name").textContent = "Tap a corner";
  get("detail").textContent = "See how deep the water got there.";
  markers = storm.corners.map((corner) => L.circleMarker([corner.lat, corner.lon], LOOKS.dry).addTo(map)
    .bindTooltip(corner.name).on("click", () => { chosen = corner; describe(corner, Number(get("time").value)); }));
  get("time").max = storm.times.length - 1;
  const floods = storm.corners.filter((corner) => corner.rise);
  const early = floods.filter((corner) => corner.warning > 0).length;
  const late = floods.filter((corner) => corner.warning !== null && corner.warning <= 0).length;
  const wrong = storm.corners.filter((corner) => corner.flags.length && !corner.rise).length;
  get("verdict").textContent = `${floods.length} corners flooded in this storm. The model flagged ${early} before the water rose, ${late} too late, and missed ${floods.length - early - late}. It also flagged ${wrong} corners that never flooded.`;
  // Open on the moment with the most street water, so the map is never blank.
  let best = 0, most = -1;
  storm.times.forEach((_, step) => {
    const wet = storm.corners.filter((corner) => corner.depth && corner.depth[step] >= FLOOD).length;
    if (wet > most) { most = wet; best = step; }
  });
  show(best);
}

DATA.storms.forEach((item, number) => get("storm").add(new Option(item.label, number)));
get("storm").addEventListener("change", (event) => choose(Number(event.target.value)));
get("time").addEventListener("input", (event) => { stop(); show(Number(event.target.value)); });
get("play").addEventListener("click", () => {
  if (timer) { stop(); return; }
  let step = Number(get("time").value);
  if (step >= storm.times.length - 1) step = -1;
  get("play").textContent = "Pause";
  timer = setInterval(() => {
    step += 1;
    show(step);
    if (step >= storm.times.length - 1) stop();
  }, 350);
});
DATA.corners.forEach((corner) => {
  const row = get("list").insertRow();
  for (const text of [corner.name, corner.borough, corner.floods, corner.storms, corner.deepest + " in"]) row.insertCell().textContent = text;
});
choose(0);
