let data,
  params,
  day = "peak",
  busy = false;
const keys = {
  existing: "Before",
  new: "Newly wet",
  remaining: "Still wet",
  uncertain: "Sensitive ±1 dB",
  municipality: "Boundary",
};
const ha = (v) => (v == null ? "—" : num(v) + " ha");
function show() {
  const split = day === "split";
  $$("#dates button").forEach((b) =>
    b.setAttribute("aria-pressed", b.classList.toggle("selected", b.dataset.day === day)),
  );
  $("#split").hidden = $("#line").hidden = !split;
  const crop = "inset(0 0 0 " + $("#split input").value + "%)";
  $("#line").style.left = $("#split input").value + "%";
  $$("#atlas img").forEach((img) => {
    let k = img.id;
    img.hidden = keys[k] ? !$("#l-" + k).checked : split ? !["peak", "pre"].includes(k) : day !== k;
    img.style.clipPath = split && k !== "pre" ? crop : "none";
  });
  const dates = data?.is_muonio
    ? ["28 May 2020", "09 Jun 2020", "21 Jun 2020"]
    : ["Before", "Event", "Later"];
  $("#caption").textContent = split
    ? dates.slice(0, 2).join(" → ")
    : dates[["pre", "peak", "post"].indexOf(day)];
}
$("#split input").oninput = show;
$$("#dates button").forEach(
  (b) =>
    (b.onclick = () => {
      day = b.dataset.day;
      show();
    }),
);
function paint() {
  const { metrics: m, width, height, images, colors, threshold, change, transform: t } = data;
  $("#source").textContent = data.is_muonio ? "Sentinel-1B · VV · orbit 51" : "Local raster series";
  $("#area").textContent = data.is_muonio ? "Muonio River" : "Change map";
  $("#credits").hidden = !data.is_muonio;
  $("#stamp").textContent = threshold + " dB / Δ " + change + " dB";
  $("#coords").textContent =
    width + " × " + height + " · " + data.crs + " · " + num(m.excluded_pixels) + " excluded";
  const metres = Math.hypot(t[0], t[3]) * width;
  const verticalMetres = Math.hypot(t[1], t[4]) * height;
  $("#map").style.aspectRatio = metres + "/" + verticalMetres;
  let length = 10 ** Math.floor(Math.log10(metres / 4));
  $("#scale").style.width = (length / metres) * 100 + "%";
  $("#scale").textContent = length >= 1000 ? num(length / 1000) + " km" : num(length) + " m";
  $("#atlas").replaceChildren();
  for (let k of ["pre", "peak", "post", ...Object.keys(keys)])
    if (images[k]) {
      const img = new Image();
      img.id = k;
      img.src = images[k];
      img.alt = "";
      $("#atlas").append(img);
    }
  $("#legend").innerHTML = Object.entries(keys)
    .filter(([k]) => images[k])
    .map(
      ([k, label]) =>
        '<label><input id="l-' +
        k +
        '" type="checkbox" style="accent-color:' +
        colors[k] +
        '" ' +
        (["existing", "new", "municipality"].includes(k) ? "checked" : "") +
        ">" +
        label +
        "</label>",
    )
    .join("");
  $("#legend").onchange = show;
  show();
  $("#newha").textContent = ha(m.new_ha);
  $("#stats").innerHTML = [
    ["Water before", m.existing_ha],
    ["Still wet later", m.remaining_ha],
    ["Sensitive to threshold", m.uncertain_ha],
    ["Valid area", m.valid_ha],
    [data.is_muonio ? "Within Muonio · new" : "Within boundary", m.muonio_ha],
  ]
    .map(([k, v]) => '<div class="between"><span>' + k + "</span><b>" + ha(v) + "</b></div>")
    .join("");
  const top = Math.max(1, ...data.sensitivity.map((x) => x.new_ha));
  $("#bars").innerHTML =
    '<div class="label">Newly wet by threshold</div>' +
    data.sensitivity
      .map(
        (x) =>
          '<div class="row"><small>' +
          x.threshold +
          ' dB</small><div class="grow"><i style="width:' +
          (100 * x.new_ha) / top +
          '%"></i></div>' +
          ha(x.new_ha) +
          "</div>",
      )
      .join("");
  $("#agreement").innerHTML =
    m.reference_ha == null
      ? "No comparison mask supplied."
      : "Reference " +
        ha(m.reference_ha) +
        " · " +
        ["precision", "recall", "f1", "iou"]
          .map((k) => k.toUpperCase() + " " + (m[k] == null ? "—" : num(m[k], 3)))
          .join("  ·  ");
  $("#notes").textContent = data.warnings.join(" ");
}
async function refresh() {
  if (busy) return;
  busy = true;
  $("#go").disabled = $("#write").disabled = $("#save").disabled = true;
  try {
    const args = {
      threshold: $("#thr").valueAsNumber,
      change: $("#drop").valueAsNumber,
      path: $("#path").value.trim(),
    };
    if (!Number.isFinite(args.threshold) || !Number.isFinite(args.change) || args.change < 0)
      throw Error("Use finite thresholds and a non-negative drop.");
    data = await api({ ...args, op: "preview" }, !!data || !!args.path);
    params = args;
    paint();
    $("#output").textContent = "";
  } finally {
    busy = false;
    $("#go").disabled = false;
    $("#save").disabled = $("#write").disabled = !data;
  }
}
$("#save").onclick = () => {
  const { images, ...rest } = data;
  save("water-extent.json", rest);
};
$("#write").onclick = async () => {
  const output = prompt("New output folder for the displayed settings");
  if (!output?.trim()) return;
  const v = await api({ ...params, op: "analyze", output }, true);
  $("#output").textContent = "Exported · " + v.output;
};
$("#go").onclick = refresh;
refresh();
