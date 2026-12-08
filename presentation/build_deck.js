// CS 534 final presentation, first version.
// Numbers: results_v2 (follow-up study, 3 seeds, cap 200), tables/main_results.csv,
// conditional_metrics_*.csv, significance.csv, robustness.csv, graph_diagnostics.csv.
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");
const FIG = path.join(__dirname, "figs");
const { applyTheme } = require(process.env.SKILL + "/scripts/apply_theme.js");

const THEME = {
  name: "Freeway",
  headFontFace: "Arial",
  bodyFontFace: "Arial",
  colors: {
    dk1: "1C2530", lt1: "FFFFFF", dk2: "2E3B4A", lt2: "EEF1F4",
    accent1: "E08A00",   // signal amber  -> graph-based models
    accent2: "0F7C8C",   // teal          -> graph-free models
    accent3: "C8323C",   // brake red     -> congestion
    accent4: "3E8E5A",   // green         -> free flow
    accent5: "8A96A3",   // grey          -> baselines
    accent6: "5B4B8A",
    hlink: "0F7C8C", folHlink: "5B4B8A",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";               // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "When Do Graph Neural Networks Actually Help?";
pres.author = "Heng Sun, Yilin Xu";
const C = pres.SchemeColor;

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.9, w: 4.6, h: 2.1,
        fontSize: 32, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 },
      text: "Title" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.2, w: 4.6, h: 1.6,
        fontSize: 16, color: C.background2, valign: "top", align: "left", margin: 0 }, text: "Subtitle" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  margin: [0.4, 0.5, 0.45, 0.5],
  slideNumber: { x: 9.2, y: 5.22, w: 0.5, h: 0.3, fontSize: 10, color: HEX.accent5, align: "right" },
  objects: [
    { text: { text: "CS 534 · Sun & Xu", options: { x: 0.5, y: 5.22, w: 4, h: 0.3, fontSize: 10,
        color: HEX.accent5, margin: 0 } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.75,
        fontSize: 24, bold: true, color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "Title" } },
  ],
});

pres.defineSlideMaster({
  title: "CLOSING_DARK",
  background: { color: HEX.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.45, w: 8.8, h: 0.8,
        fontSize: 32, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 },
      text: "Title" } },
  ],
});

const SECTIONS = ["Motivation", "Method", "Results", "Conclusion"];
function content(section, title) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
function card(slide, name, x, y, w, h, fill) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.08, fill: { color: fill || C.background2 },
    line: { color: fill || C.background2 }, objectName: name,
  });
}
function txt(slide, text, opts) {
  slide.addText(text, Object.assign({ isTextBox: true, margin: 0, fontSize: 14, color: C.text1,
    valign: "top" }, opts));
}
function img(slide, name, x, y, w, h, alt) {   // keep the PNG's aspect ratio
  const f = path.join(FIG, name);
  const b = fs.readFileSync(f);
  const pw = b.readUInt32BE(16), ph = b.readUInt32BE(20);
  if (w && !h) h = w * ph / pw;
  if (h && !w) w = h * pw / ph;
  slide.addImage({ path: f, x, y, w, h, altText: alt, objectName: name });
  return { w, h };
}
const AX = {   // shared chart styling: same labels on every chart
  catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 11,
  valAxisLabelFontSize: 10, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", dataLabelFontSize: 10, dataLabelColor: HEX.dk1,
  titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: HEX.dk1, legendFontFace: "+mn-lt",
  legendFontSize: 11, legendColor: HEX.dk2,
  valAxisTitleColor: HEX.dk2, catAxisTitleColor: HEX.dk2, valAxisTitleFontFace: "+mn-lt",
  catAxisTitleFontFace: "+mn-lt", valAxisTitleFontSize: 10, catAxisTitleFontSize: 10,
  valGridLine: { color: "DDE2E7", size: 0.75 }, catGridLine: { style: "none" },
};
// One colour rule for every chart on slides 6-9 (and the report figures):
// amber shades = graph models, teal = graph-free, grey = no neighbours /
// baselines, purple = random graph, red = historical average.
const COL = {
  none: "5E6B78", identity: HEX.accent5, random: HEX.accent6,
  road: "A35F00", learned: "C9A227", both: HEX.accent1, graphfree: HEX.accent2,
};

// ================================================================ 1 title
pres.addSection({ title: SECTIONS[0] });
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: SECTIONS[0] });
  s.addText("When Do Graph Neural Networks Actually Help?", { placeholder: "title" });
  s.addText([
    { text: "A controlled error analysis of freeway traffic forecasting", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 10 } },
    { text: "Heng Sun · Yilin Xu", options: { bold: true, color: HEX.accent1, breakLine: true } },
    { text: "CS 534 Machine Learning · Emory University · Fall 2026", options: { fontSize: 13 } },
  ], { placeholder: "body" });
  img(s, "map_rush_dark.png", 5.45, 1.05, 4.2, null, "METR-LA sensor network at evening rush hour, sensors colored by speed");
  txt(s, "METR-LA road graph · 207 sensors · 17 May 2012, 5:40 pm · red = congested, green = free flow",
    { x: 5.45, y: 3.75, w: 4.2, h: 0.4, fontSize: 9, color: C.background2, align: "center" });
  s.addNotes("~20 s. Introduce the team. This is Los Angeles at evening rush hour: every dot is a speed sensor, red is slow. Graph neural networks use this road network to forecast traffic; we ask when the road graph is what actually helps.");
}

// ================================================================ 2 motivation
{
  const s = content(SECTIONS[0], "Graph models top the leaderboards. Is it the graph?");
  img(s, "map_rush.png", 0.5, 1.15, 4.4, null, "METR-LA sensors at 5:40 pm; slow sensors cluster along freeways");
  [["C8323C", "congested"], ["E08A00", "transition"], ["3E8E5A", "free flow"], [null, "no reading"]].forEach(([col, lab], i) => {
    s.addShape(pres.shapes.OVAL, { x: 0.6 + i * 1.1, y: 4.05, w: 0.16, h: 0.16,
      fill: col ? { color: col } : { type: "none" }, line: { color: col || HEX.accent5, width: 1 },
      objectName: `legend-dot-${i + 1}` });
    txt(s, lab, { x: 0.82 + i * 1.1, y: 4.0, w: 0.88, h: 0.26, fontSize: 10, color: C.text2, valign: "middle" });
  });
  txt(s, "Slowdowns cluster along connected roads", { x: 0.5, y: 4.27, w: 4.4, h: 0.28, fontSize: 11,
    italic: true, color: C.text2 });
  const qs = [
    ["Q1", "Graph vs no graph", "under one identical pipeline"],
    ["Q2", "Road graph vs any graph", "would a random or learned one do?"],
    ["Q3", "Where does the graph help?", "congestion · failed sensors"],
  ];
  qs.forEach(([q, h, sub], i) => {
    const y = 1.15 + i * 1.08;
    card(s, `question-${i + 1}`, 5.2, y, 4.3, 0.92);
    s.addShape(pres.shapes.OVAL, { x: 5.38, y: y + 0.2, w: 0.52, h: 0.52, fill: { color: C.accent1 },
      line: { color: C.accent1 }, objectName: `q-badge-${i + 1}` });
    txt(s, q, { x: 5.38, y: y + 0.2, w: 0.52, h: 0.52, align: "center", valign: "middle", bold: true,
      color: C.background1, fontSize: 14 });
    txt(s, h, { x: 6.1, y: y + 0.12, w: 3.3, h: 0.38, bold: true, fontSize: 16, valign: "middle" });
    txt(s, sub, { x: 6.1, y: y + 0.5, w: 3.3, h: 0.3, fontSize: 12, color: C.text2, valign: "middle" });
  });
  card(s, "contribution", 0.5, 4.62, 9.0, 0.5, C.text1);
  txt(s, [
    { text: "Contribution:  ", options: { bold: true, color: HEX.accent1 } },
    { text: "10 methods, one pipeline · matched random-graph control · errors by traffic state & sensor failure" },
  ], { x: 0.7, y: 4.62, w: 8.6, h: 0.5, fontSize: 11.5, color: C.background1, valign: "middle" });
  s.addNotes("~50 s. Speeds are spatially correlated: slowdowns sit along connected freeways, which is the argument for graph models such as DCRNN and Graph WaveNet. But a graph-free model (STID) reports similar accuracy, and published comparisons mix pipelines, budgets and seeds. So: is it the graph? Three questions structure the talk. Our contribution is a controlled comparison and error analysis, not a new model.");
}

// ================================================================ 3 data
pres.addSection({ title: SECTIONS[1] });
{
  const s = content(SECTIONS[1], "From sensor readings to a one-hour forecast");
  img(s, "window.png", 0.4, 1.1, 5.0, null, "One METR-LA sensor and a road neighbour on 4 June 2012; input and forecast windows shaded");
  txt(s, "Real test day: the neighbour slows first, our sensor follows",
    { x: 0.5, y: 3.32, w: 4.9, h: 0.26, fontSize: 10, italic: true, color: C.text2 });
  [["METR-LA", "207 sensors · 8.1% missing"], ["PEMS-BAY", "325 sensors · <0.01% missing"]].forEach(([n, t], i) => {
    const x = 0.5 + i * 2.5;
    card(s, `dataset-${n}`, x, 3.62, 2.4, 0.5);
    txt(s, [{ text: n, options: { bold: true, color: HEX.accent2, breakLine: true } }, { text: t }],
      { x: x + 0.12, y: 3.62, w: 2.2, h: 0.5, fontSize: 10, valign: "middle" });
  });
  // input -> model -> output
  const X = 5.75, W = 3.75;
  card(s, "input-card", X, 1.1, W, 1.55);
  txt(s, [{ text: "Input  ", options: { bold: true } }, { text: "12 steps × N sensors", options: { color: HEX.dk2 } }],
    { x: X + 0.15, y: 1.17, w: W - 0.3, h: 0.32, fontSize: 13, valign: "middle" });
  [["speed", C.accent2], ["observed?", C.accent5], ["time of day", C.accent6], ["day of week", C.accent6]].forEach(([f, col], i) => {
    const cx = X + 0.15 + (i % 2) * 1.75, cy = 1.55 + Math.floor(i / 2) * 0.42;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: cx, y: cy, w: 1.62, h: 0.34, rectRadius: 0.06,
      fill: { color: col }, line: { color: col }, objectName: `feature-${i + 1}` });
    txt(s, f, { x: cx, y: cy, w: 1.62, h: 0.34, fontSize: 11, bold: true, color: C.background1, align: "center", valign: "middle" });
  });
  txt(s, "missing reading → training mean, flagged; never scored", { x: X + 0.15, y: 2.38, w: W - 0.3, h: 0.24,
    fontSize: 9.5, italic: true, color: C.text2 });
  const arrow = (y) => s.addShape(pres.shapes.LINE, { x: X + W / 2, y, w: 0, h: 0.26,
    line: { color: HEX.dk2, width: 1.75, endArrowType: "triangle" } });
  arrow(2.68);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X + 0.9, y: 2.97, w: W - 1.8, h: 0.42, rectRadius: 0.08,
    fill: { color: C.text1 }, line: { color: C.text1 }, objectName: "model-box" });
  txt(s, "model", { x: X + 0.9, y: 2.97, w: W - 1.8, h: 0.42, fontSize: 13, bold: true, color: C.background1,
    align: "center", valign: "middle" });
  arrow(3.41);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X, y: 3.7, w: W, h: 0.5, rectRadius: 0.08,
    fill: { color: "FBEBD0" }, line: { color: "FBEBD0" }, objectName: "output-card" });
  txt(s, [{ text: "Output  ", options: { bold: true } }, { text: "next 12 steps × N sensors", options: { color: HEX.dk2 } }],
    { x: X + 0.15, y: 3.7, w: W - 0.3, h: 0.5, fontSize: 13, valign: "middle" });
  // chronological split
  const segs = [["train 70%", 6.3, C.accent2], ["val", 0.9, C.accent5], ["test 20%", 1.8, C.accent1]];
  let sx = 0.5;
  segs.forEach(([lab, w, col], i) => {
    s.addShape(pres.shapes.RECTANGLE, { x: sx, y: 4.42, w, h: 0.3, fill: { color: col }, line: { color: HEX.lt1, width: 1 },
      objectName: `split-${i + 1}` });
    txt(s, lab, { x: sx, y: 4.42, w, h: 0.3, fontSize: 10.5, bold: true, color: C.background1, align: "center", valign: "middle" });
    sx += w;
  });
  [["1 Mar", 0.5, "left"], ["23 May", 6.8, "center"], ["4 Jun", 7.7, "center"], ["27 Jun 2012", 9.5, "right"]].forEach(([t, x, al]) => {
    const w = 1.2, bx = al === "left" ? x : al === "right" ? x - w : x - w / 2;
    txt(s, t, { x: bx, y: 4.75, w, h: 0.22, fontSize: 9, color: C.text2, align: al });
  });
  txt(s, "Chronological split (METR-LA dates) · scaling fit on training data only",
    { x: 0.5, y: 4.17, w: 6, h: 0.24, fontSize: 10, bold: true, color: C.text2 });
  s.addNotes("~50 s. Each sample is one hour of 5-minute speeds from every sensor; the target is the next hour at every sensor. Inputs: speed, a flag for whether the reading exists, time of day and day of week. In this real test-day example the neighbouring sensor slows down first and ours follows: exactly the signal a graph model can exploit. METR-LA has 8% missing readings, PEMS-BAY almost none. The split is chronological, so the test set is the last 20% of days.");
}

// ================================================================ 4 models
{
  const s = content(SECTIONS[1], "Q1 setup: what each model gets to see");
  [["Graph-free", "LSTM · DLinear · STID", C.accent2, 0.5], ["Graph-based", "STGCN · DCRNN · Graph WaveNet", C.accent1, 5.1]].forEach(([h, m, col, x], i) => {
    s.addShape(pres.shapes.OVAL, { x, y: 1.2, w: 0.26, h: 0.26, fill: { color: col }, line: { color: col },
      objectName: `family-dot-${i + 1}` });
    txt(s, [{ text: h + "   ", options: { bold: true } }, { text: m, options: { color: HEX.dk2 } }],
      { x: x + 0.36, y: 1.13, w: 4.1, h: 0.4, fontSize: 12, valign: "middle" });
  });
  img(s, "what_models_see.png", 1.7, 1.5, 6.6, null, "Left: a graph-free model sees only the target sensor. Right: a graph model also reads neighbouring sensors along the road graph");
  txt(s, [{ text: "own history (STID adds sensor ID + clock)", options: { bold: true, breakLine: true } },
          { text: "STID: MLP + sensor, time-of-day, day-of-week embeddings", options: { color: HEX.dk2 } }],
    { x: 0.5, y: 3.62, w: 4.4, h: 0.5, fontSize: 11 });
  txt(s, [{ text: "+ neighbours' recent speeds, via the graph", options: { bold: true, breakLine: true } },
          { text: "Graph WaveNet: road graph, learned graph, or both (Q2)", options: { color: HEX.dk2 } }],
    { x: 5.1, y: 3.62, w: 4.4, h: 0.5, fontSize: 11 });
  const rows = [
    ["Baselines", ["last value", "historical average", "LightGBM", "LightGBM + neighbour speeds"], C.text2],
    ["All deep models", ["split & features", "masked L1 · Adam", "≤200 epochs, early stop", "3 seeds", "paired day-level bootstrap"], C.text2],
  ];
  rows.forEach(([lab, chips, col], r) => {
    const y = 4.2 + r * 0.42;
    txt(s, lab, { x: 0.5, y, w: 1.2, h: 0.32, fontSize: 11, bold: true, valign: "middle" });
    let cx = 1.7;
    chips.forEach((c, j) => {
      const w = 0.2 + c.length * 0.068;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: cx, y, w, h: 0.32, rectRadius: 0.06, fill: { color: C.background2 },
        line: { color: C.background2 }, objectName: `chip-${r + 1}-${j + 1}` });
      txt(s, c, { x: cx, y, w, h: 0.32, fontSize: 10, align: "center", valign: "middle", color: col });
      cx += w + 0.1;
    });
  });
  s.addNotes("~50 s. Q1 compares two families under one pipeline. A graph-free model forecasts each sensor from its own history; STID adds learned embeddings that say which sensor and what time it is. A graph model can also read the recent speeds of neighbouring sensors along the graph. Graph WaveNet lets us swap that graph, which is what Q2 uses. Baselines anchor the scale; LightGBM with neighbour speeds tests hand-built spatial features. Every deep model gets the same split, features, loss, optimizer, early stopping and 3 seeds. Differences are tested with a paired bootstrap over whole test days (24 on METR-LA, 37 on PEMS-BAY).");
}

// ================================================================ 5 design
{
  const s = content(SECTIONS[1], "Q2 and Q3: change one thing at a time");
  const badge = (q, x, y) => {
    s.addShape(pres.shapes.OVAL, { x, y, w: 0.4, h: 0.4, fill: { color: C.accent1 }, line: { color: C.accent1 },
      objectName: `badge-${q}-${x}` });
    txt(s, q, { x, y, w: 0.4, h: 0.4, align: "center", valign: "middle", bold: true, color: C.background1, fontSize: 11 });
  };
  badge("Q2", 0.5, 1.1);
  txt(s, "Same Graph WaveNet, only the graph changes", { x: 1.0, y: 1.1, w: 8, h: 0.4, bold: true, fontSize: 14, valign: "middle" });
  const gw = 7.6, gx = 1.2;
  img(s, "graph_swap.png", gx, 1.52, gw, null, "Five graphs: none, matched random, road, learned, road plus learned");
  [["none", HEX.accent5], ["random*", HEX.accent6], ["road", HEX.accent1], ["learned", HEX.accent2], ["road + learned", HEX.dk2]].forEach(([n, col], i) => {
    txt(s, n, { x: gx + i * gw / 5, y: 2.5, w: gw / 5, h: 0.26, fontSize: 12, bold: true, color: col, align: "center" });
  });
  txt(s, "* same number of edges and the same weights as the road graph, placed at random → isolates the road layout",
    { x: 0.5, y: 2.78, w: 9.0, h: 0.24, fontSize: 10, italic: true, color: C.text2, align: "center" });
  s.addShape(pres.shapes.LINE, { x: 0.5, y: 3.1, w: 9.0, h: 0, line: { color: "DDE2E7", width: 1 } });
  badge("Q3", 0.5, 3.2);
  txt(s, "Error by traffic state", { x: 1.0, y: 3.2, w: 3.6, h: 0.4, bold: true, fontSize: 13, valign: "middle" });
  img(s, "traffic_states.png", 0.5, 3.62, null, 1.55, "One sensor's speeds over a day, split into free flow, transition and congested");
  badge("Q3", 5.1, 3.2);
  txt(s, "Sensors go missing at test time", { x: 5.6, y: 3.2, w: 3.9, h: 0.4, bold: true, fontSize: 13, valign: "middle" });
  img(s, "missing_patterns.png", 5.1, 3.62, null, 1.55, "Missing-input patterns: all observed, random readings missing, whole sensors silent");
  txt(s, [{ text: "drop 10–50%", options: { bold: true, breakLine: true } }, { text: "then retrain with simulated gaps", options: { color: HEX.dk2, breakLine: true } }, { text: "teal = observed", options: { color: HEX.accent2, fontSize: 9.5 } }],
    { x: 8.15, y: 3.95, w: 1.4, h: 0.9, fontSize: 11, valign: "middle" });
  s.addNotes("~1 min. Q2: we keep Graph WaveNet fixed and change only the graph it uses. The key control is the random graph: same number of edges and same weights as the road graph, only the positions are shuffled, so any gap between road and random is due to the road layout itself. Q3: we split test errors by traffic state using each sensor's own free-flow speed (85th percentile of training speeds): congested below 0.6 of it, free flow above 0.8. And we silence 10 to 50% of inputs, either random readings or whole sensors, then retrain models with simulated gaps.");
}

// ================================================================ 6 main results
pres.addSection({ title: SECTIONS[2] });
{
  const s = content(SECTIONS[2], "Graph WaveNet wins; a graph-free MLP is close behind");
  const labels = ["LSTM", "LightGBM + nbrs", "STGCN", "DCRNN", "STID", "GWN (road + learned)"];
  const mla = [3.55, 3.37, 3.31, 3.14, 3.11, 3.02];
  const pbay = [1.77, 1.75, 1.66, 1.66, 1.56, 1.55];
  const colors = [HEX.accent2, HEX.accent5, HEX.accent1, HEX.accent1, HEX.accent2, HEX.accent1];
  [["METR-LA", mla, 0.5, 2.8, "0.0"], ["PEMS-BAY", pbay, 5.0, 1.4, "0.00"]].forEach(([name, vals, x, min, fmt]) => {
    s.addChart(pres.charts.BAR, [{ name, labels, values: vals }], Object.assign({}, AX, {
      x, y: 1.32, w: 4.5, h: 3.05, barDir: "bar", chartColors: colors.slice(),
      showTitle: true, title: `${name} (lower is better)`, showLegend: false,
      showValAxisTitle: true, valAxisTitle: "test MAE (mph)",
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
      valAxisMinVal: min, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: fmt, valGridLine: { color: "DDE2E7", size: 0.75 },
      catGridLine: { style: "none" }, objectName: `main-results-${name}`,
    }));
  });
  // colour legend for the bars
  [["Graph model", COL.both], ["Graph-free deep model", COL.graphfree],
   ["Non-deep baseline", COL.identity]].forEach(([lab, col], i) => {
    const x = [2.0, 3.85, 6.15][i];
    s.addShape(pres.shapes.RECTANGLE, { x, y: 1.1, w: 0.22, h: 0.18, fill: { color: col },
      line: { color: col }, objectName: `legend-swatch-${i + 1}` });
    txt(s, lab, { x: x + 0.28, y: 1.04, w: 2.0, h: 0.3, fontSize: 11, color: C.text2, margin: 0, valign: "middle" });
  });
  card(s, "takeaway-main", 0.5, 4.45, 9.0, 0.65);
  txt(s, [
    { text: "GWN (road + learned) vs STID: ", options: { bold: true } },
    { text: "2.9% lower MAE on METR-LA (significant), 0.6% on PEMS-BAY (not significant).", options: { breakLine: true } },
    { text: "Partly why: ", options: { bold: true } },
    { text: "METR-LA has twice the congestion (11% vs 5%), where the graph helps most." },
  ], { x: 0.7, y: 4.48, w: 8.6, h: 0.59, fontSize: 12, valign: "middle" });
  s.addNotes("Speaker: Yilin. ~55 s.\n\nThanks, Heng. Let's start with Q1: does a graph model beat a graph-free one? The bars show test error in miles per hour, so shorter is better. Amber bars are graph models, teal bars are graph-free. Graph WaveNet, using the road graph plus a learned one, is best on both datasets. But look at second place: STID, which uses no graph at all. On average error, it edges out DCRNN and clearly beats STGCN. Graph WaveNet's lead over it is 2.9 percent on METR-LA, which is significant, and only 0.6 percent on PEMS-BAY, which is not. Why is the gap bigger in Los Angeles? Partly because it has twice the congestion: 11 percent of test targets against 5. And congestion is where the graph helps.\n\n[If asked: axes don't start at zero. Left off the chart: historical average (4.19 / 2.63), last value, LightGBM without neighbours, DLinear. DCRNN beats STID on METR-LA at 15 minutes, on RMSE, and in congestion (6.1%); STID wins on overall MAE (3.11 vs 3.14). 3 seeds each; seed s.d. below 0.04 mph.]");
}

// ================================================================ 7 graph ablation
{
  const s = content(SECTIONS[2], "Even a random graph gives most of the gain");
  const labels = ["None", "Identity", "Random", "Road", "Learned", "Both"];
  const colors = [COL.none, COL.identity, COL.random, COL.road, COL.learned, COL.both];
  [["METR-LA", [3.54, 3.53, 3.15, 3.08, 3.05, 3.02], 0.4, 2.8],
   ["PEMS-BAY", [1.77, 1.77, 1.59, 1.59, 1.57, 1.55], 3.5, 1.4]].forEach(([name, vals, x, min]) => {
    s.addChart(pres.charts.BAR, [{ name, labels, values: vals }], Object.assign({}, AX, {
      x, y: 1.15, w: 3.1, h: 3.35, barDir: "col", chartColors: colors.slice(), showTitle: true,
      title: `${name} · test MAE (mph)`, showLegend: false, showValue: true,
      dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 9, valAxisMinVal: min, valAxisMajorUnit: 0.1,
      valAxisLabelFormatCode: "0.0", catAxisLabelFontSize: 8.5, catAxisLabelRotate: 0,
      objectName: `ablation-${name}`,
    }));
  });
  const pts = [
    ["Not model size", "identity (road's size, no neighbours) ≈ none"],
    ["Random graph", "gets 85% (METR-LA) and 100% (PEMS-BAY) of road's gain"],
    ["Learned", "1% better than road; only 7–10% of its top links are roads (chance 2–4%)"],
  ];
  pts.forEach(([h, t], i) => {
    const y = 1.15 + i * 1.17;
    card(s, `ablation-point-${i + 1}`, 6.75, y, 2.8, 1.07);
    txt(s, [{ text: h, options: { bold: true, breakLine: true } }, { text: t }],
      { x: 6.87, y: y + 0.05, w: 2.58, h: 0.97, fontSize: 12.5, valign: "middle" });
  });
  txt(s, [
    { text: "All bars: Graph WaveNet. " },
    { text: "Grey", options: { bold: true, color: COL.none } }, { text: " = no neighbours (identity: road's parameter count) · " },
    { text: "purple", options: { bold: true, color: COL.random } }, { text: " = random graph (road's edge count and weights, random positions) · " },
    { text: "amber", options: { bold: true, color: COL.road } }, { text: " = real graphs; Both = road + learned" },
  ], { x: 0.4, y: 4.55, w: 6.2, h: 0.5, fontSize: 9.5, italic: true, color: C.text2 });
  s.addNotes("Speaker: Yilin. ~70 s.\n\nQ2: where does that gain come from? We kept Graph WaveNet fixed and swapped only the graph it reads. \"None\" switches the graph off, so each sensor is forecast from its own past only. \"Identity\" keeps all the graph layers, so the model is as big as the road model, but every sensor is linked only to itself. They score the same, so a bigger model alone does not help. The gain comes from reading other sensors. \"Random\" spreads as many links as the road graph, with the same weights, between random pairs of sensors. \"Road\" uses the real freeway connections, and \"Learned\" lets the model find its own links. Random already gets 85 percent of the road graph's gain on METR-LA, and all of it on PEMS-BAY. So the real road layout adds about 2 percent on METR-LA, and nothing on PEMS-BAY. The learned graph does slightly better than road, and road plus learned is best.\n\n[If asked: \"None\" has 69K parameters, identity and road 110K. Road beats random by 6.4% in METR-LA congestion; in PEMS-BAY congestion random is 1.1% better (bootstrap CI excludes zero, Wilcoxon p = 0.67). Learned is 1.9% worse than road in METR-LA congestion. Only 10% / 7% of the learned graph's strongest links are road edges (chance 4% / 2%); on METR-LA this varies a lot by seed (1–14%). The learned graph's node vectors also tell GWN which sensor it is, which may explain part of its lead. Identity is 0.2–0.3% better than none, hence \"≈\".]");
}

// ================================================================ 8 traffic state
{
  const s = content(SECTIONS[2], "The graph pays off in congestion, not in free flow");
  const labels = ["Free flow", "Transition", "Congested"];
  [["METR-LA", [3.4, 0.9, -13.6], 0.4, 2.95], ["PEMS-BAY", [0.3, 1.3, -4.5], 3.35, 2.6]].forEach(([name, vals, x, w], i) => {
    s.addChart(pres.charts.BAR, [{ name, labels, values: vals }], Object.assign({}, AX, {
      x, y: 1.15, w, h: 3.45, barDir: "col",
      chartColors: vals.map((v) => (v < 0 ? COL.both : COL.graphfree)), showTitle: true, title: name,
      showLegend: false, showValAxisTitle: i === 0, valAxisTitle: "MAE change vs STID (%)",
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.0;-0.0",
      catAxisLabelFontSize: 10, valAxisLabelFormatCode: "0", valAxisMinVal: -20, valAxisMaxVal: 5,
      valAxisMajorUnit: 5, objectName: `state-chart-${name}`,
    }));
  });
  txt(s, [
    { text: "Graph WaveNet (road + learned) vs STID, by traffic state of the target. " },
    { text: "Amber", options: { bold: true, color: COL.both } }, { text: " = graph model better, " },
    { text: "teal", options: { bold: true, color: COL.graphfree } }, { text: " = STID better." },
  ], { x: 0.4, y: 4.62, w: 5.6, h: 0.45, fontSize: 10, italic: true, color: C.text2 });
  const stats = [
    ["−13.6%", "congested MAE on METR-LA", C.accent1],
    ["−4.5%", "congested MAE on PEMS-BAY", C.accent1],
    ["+3.4%", "free flow on METR-LA: STID is better", C.accent2],
  ];
  stats.forEach(([big, small, col], i) => {
    const y = 1.25 + i * 1.2;
    txt(s, big, { x: 6.3, y, w: 3.2, h: 0.6, bold: true, fontSize: 30, color: col });
    txt(s, small, { x: 6.3, y: y + 0.6, w: 3.2, h: 0.4, fontSize: 13, color: C.text2 });
  });
  s.addNotes("Speaker: Yilin. ~40 s.\n\nQ3: when does the graph pay off? Here we split the errors by traffic state. Congested means below 60 percent of a sensor's usual free-flow speed. Amber bars, below zero, mean Graph WaveNet beats STID; teal bars mean STID is better. In congestion it is much better: 13.6 percent lower error on METR-LA, and 4.5 percent on PEMS-BAY. In free flow, STID is as good or slightly better. Congestion is rare, so overall the two trade off, and the gap is small.\n\n[If asked: free flow = above 80% of free-flow speed, which is the 85th percentile of the sensor's training speeds. All congested differences are significant (day-level bootstrap). The report writes the free-flow gap as \"STID 3.3% lower\"; +3.4% here is the same gap measured relative to STID.]");
}

// ================================================================ 9 robustness
{
  const s = content(SECTIONS[2], "Mask training rescues outages; neighbours help most");
  const labels = ["0%", "10%", "20%", "30%", "40%", "50%"];
  s.addChart(pres.charts.LINE, [
    { name: "GWN (road + learned), trained clean", labels, values: [1.553, 1.910, 2.280, 2.659, 3.031, 3.393] },
    { name: "GWN (road + learned), mask-trained", labels, values: [1.550, 1.617, 1.685, 1.756, 1.829, 1.910] },
    { name: "STID, mask-trained", labels, values: [1.578, 1.674, 1.771, 1.868, 1.962, 2.060] },
    { name: "GWN identity, mask-trained", labels, values: [1.770, 2.050, 2.328, 2.608, 2.887, 3.170] },
    { name: "Historical average", labels, values: [2.631, 2.631, 2.631, 2.631, 2.631, 2.631] },
  ], Object.assign({}, AX, {
    x: 0.3, y: 1.15, w: 4.5, h: 3.9,
    chartColors: [COL.both, COL.both, COL.graphfree, COL.identity, HEX.accent3],
    lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 5, showTitle: true,
    title: "PEMS-BAY: sensors off at test time", showLegend: true, legendPos: "b",
    showValAxisTitle: true, valAxisTitle: "test MAE (mph)",
    showCatAxisTitle: true, catAxisTitle: "% of sensors silenced",
    legendFontSize: 9, valAxisMinVal: 1.5, valAxisMaxVal: 3.5, valAxisMajorUnit: 0.5, valAxisLabelFormatCode: "0.0",
    objectName: "robustness-chart",
  }));
  // One wide chart (Google Slides wraps data labels in narrow charts): 10 bars,
  // METR-LA block on top, PEMS-BAY below, colour = model as on slides 6-7.
  const models = ["Identity", "STID", "Random", "Road", "Road + learned"];
  const modelColors = [COL.identity, COL.graphfree, COL.random, COL.road, COL.both];
  const la = [5.84, 3.54, 3.44, 3.27, 3.19], bay = [3.17, 2.06, 2.02, 2.06, 1.91];
  // horizontal bars are drawn bottom-up, so list PEMS-BAY first
  const cats = [...models.map((m) => `BAY · ${m}`), ...models.map((m) => `LA · ${m}`)];
  s.addChart(pres.charts.BAR, [{ name: "MAE", labels: cats, values: [...bay, ...la] }], Object.assign({}, AX, {
    x: 4.9, y: 1.15, w: 4.7, h: 2.9, barDir: "bar", chartColors: [...modelColors, ...modelColors],
    showTitle: true, title: "Mask-trained, 50% of sensors off · MAE (mph)", showLegend: false,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 9,
    catAxisLabelFontSize: 9, valAxisMinVal: 0, valAxisMaxVal: 7, valAxisMajorUnit: 1,
    valAxisLabelFormatCode: "0", barGapWidthPct: 40, objectName: "robustness-controls",
  }));
  card(s, "robustness-takeaway", 4.9, 4.1, 4.7, 0.95);
  txt(s, [
    { text: "PEMS-BAY 3.39 → 1.91 mph", options: { bold: true, color: HEX.accent1 } },
    { text: " at 50% outage, no cost on clean data.", options: { breakLine: true } },
    { text: "Even a random graph works; identity (no neighbours, no sensor ID) ends above the historical average.", options: { color: HEX.dk2 } },
  ], { x: 5.02, y: 4.13, w: 4.46, h: 0.89, fontSize: 10.5, valign: "middle" });
  s.addNotes("Speaker: Yilin. ~50 s.\n\nThe second part of Q3 is sensor failure. On the left, we switch off a share of PEMS-BAY sensors for the whole input hour. Graph WaveNet trained on clean data climbs steeply: with half the sensors off, it is worse than the historical average, the dotted red line. We retrain it with simulated outages, which we call mask training. Now the error at 50 percent drops from 3.39 to 1.91, with no cost on clean data. The chart on the right shows what the model needs to fall back on, on both datasets. Every graph, even a random one, recovers well, and so does STID, which knows which sensor it is. The identity model has neither, and it ends above the historical average.\n\n[If asked: PEMS-BAY training data is only 0.003% missing, so clean-trained models never learned to handle gaps. On METR-LA (8% missing), clean-trained GWN stays just below the historical average (4.05 vs 4.19). \"No cost on clean data\" is for GWN road + learned (1.553 → 1.550); mask-trained STID gets 0.9% worse on PEMS-BAY. Identity is below the historical average at low outage rates. On METR-LA, road beats random (3.27 vs 3.44); on PEMS-BAY random 2.02 vs road 2.06; road + learned is best on both. Masks were drawn at rates up to 50% during training. Mask training also pulls the learned graph toward the road graph (top-edge overlap 10% → 21% on METR-LA, 7% → 16% on PEMS-BAY).]");
}

// ================================================================ 10 takeaways
pres.addSection({ title: SECTIONS[3] });
{
  const s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: SECTIONS[3] });
  s.addText("Takeaways", { placeholder: "title" });
  const pts = [
    ["Q1", "Graph WaveNet (road + learned graph) wins narrowly: 2.9% (METR-LA) and 0.6% (PEMS-BAY, n.s.) over graph-free STID; DCRNN and STGCN do not beat STID."],
    ["Q2", "The gain comes from reading other sensors, not model size; even a random graph recovers most of it, and the road layout adds 2.1% on METR-LA, nothing on PEMS-BAY."],
    ["Q3", "The gain lives in congestion (−13.6% / −4.5%); in free flow a graph-free model is as good or better."],
    ["Q3", "Mask training makes Graph WaveNet robust (PEMS-BAY, 50% silent: 3.39 → 1.91 mph); with neither neighbours nor sensor ID, a model ends above the historical average."],
  ];
  pts.forEach(([q, t], i) => {
    const y = 1.5 + i * 0.75;
    s.addShape(pres.shapes.OVAL, { x: 0.6, y: y + 0.04, w: 0.38, h: 0.38, fill: { color: C.accent1 },
      line: { color: C.accent1 }, objectName: `takeaway-badge-${i + 1}` });
    txt(s, q, { x: 0.6, y: y + 0.04, w: 0.38, h: 0.38, align: "center", valign: "middle", bold: true,
      fontSize: 11, color: C.text1 });
    txt(s, t, { x: 1.15, y: y - 0.08, w: 8.3, h: 0.62, fontSize: 15, color: C.background1, valign: "middle" });
  });
  txt(s, "Limitations: 3 seeds and no tuning · two Californian freeway speed datasets · traffic states are labelled from the true future speed",
    { x: 0.6, y: 4.5, w: 6.6, h: 0.55, fontSize: 11, color: C.background2, italic: true, valign: "middle" });
  txt(s, "Questions?", { x: 7.4, y: 4.5, w: 2.0, h: 0.55, fontSize: 24, bold: true, color: C.accent1,
    align: "right", valign: "middle" });
  s.addNotes("Speaker: Yilin. ~25 s.\n\nTo sum up: Graph WaveNet wins, but narrowly. Its gain comes from reading other sensors, not from the exact road layout. And it pays off in congestion and under outages; on roads that rarely congest, a graph-free model is enough. Thank you, we're happy to take questions.\n\n[If asked: In our runs STID trained about 7–12 times faster than Graph WaveNet (early stopping included) and needs no road graph; parameter counts are similar (119K vs 131K on METR-LA).]");
}

// pptxgenjs sets one dash style per chart; give single line series their own
// (clean-trained = dashed, historical average = dotted, as in report Fig. 3).
async function fixCharts(file) {
  const JSZip = require("jszip");
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  const styles = { "trained clean": "dash", "Historical average": "sysDot" };
  let hits = 0;
  for (const name of Object.keys(zip.files).filter((n) => /^ppt\/charts\/chart\d+\.xml$/.test(n))) {
    const xml = await zip.file(name).async("string");
    const out = xml.replace(/<c:ser>[\s\S]*?<\/c:ser>/g, (ser) => {
      const hit = Object.keys(styles).find((k) => ser.includes(k));
      if (!hit) return ser;
      let styled = ser.replace(/<a:prstDash val="solid"\/>/, `<a:prstDash val="${styles[hit]}"/>`);
      if (hit === "trained clean") {
        styled = styled.replace(/<c:marker>([\s\S]*?)<\/c:marker>/, (_m, mk) => "<c:marker>" + mk
          .replace('<c:symbol val="circle"/>', '<c:symbol val="diamond"/>')
          .replace(/<a:solidFill><a:srgbClr val="[0-9A-F]{6}"\/><\/a:solidFill>/, '<a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill>')
          + "</c:marker>");
        if (!styled.includes('<c:symbol val="diamond"/>')) throw new Error("fixCharts: clean-trained marker not restyled");
      }
      if (styled !== ser) hits++;
      return styled;
    });
    if (out !== xml) zip.file(name, out);
  }
  if (hits !== 2) throw new Error(`fixCharts: expected 2 dashed series, styled ${hits}`);
  // pptxgenjs writes category names as a one-level <c:multiLvlStrRef>; Google
  // Slides cannot read that and numbers the categories 1, 2, 3 instead.
  // Rewrite each as a plain <c:strRef>, which every app reads.
  let cats = 0;
  for (const name of Object.keys(zip.files).filter((n) => /^ppt\/charts\/chart\d+\.xml$/.test(n))) {
    const xml = await zip.file(name).async("string");
    const out = xml.replace(
      /<c:multiLvlStrRef>\s*(<c:f>[^<]*<\/c:f>)\s*<c:multiLvlStrCache>\s*(<c:ptCount val="\d+"\/>)\s*<c:lvl>([\s\S]*?)<\/c:lvl>\s*<\/c:multiLvlStrCache>\s*<\/c:multiLvlStrRef>/g,
      (_m, f, cnt, pts) => {
        if (pts.includes("c:lvl")) throw new Error(`fixCharts: multi-level categories in ${name}`);
        cats++;
        return `<c:strRef>${f}<c:strCache>${cnt}${pts}</c:strCache></c:strRef>`;
      });
    if (out.includes("multiLvlStrRef")) throw new Error(`fixCharts: unconverted category ref in ${name}`);
    if (out !== xml) zip.file(name, out);
  }
  if (cats === 0) throw new Error("fixCharts: no category refs converted");
  fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

(async () => {
  const out = process.env.OUT || "deck.pptx";
  await pres.writeFile({ fileName: out });
  await fixCharts(out);            // before applyTheme, which strips zip folder entries
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
