// Thought2Text course talk — 9 main slides + 2 backup, 16:9, structured deck
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("./apply_theme.js");
const NOTES = require("./notes.js");
// Repository shown on the closing slides; set T2T_REPO_URL to the public address of this repository.
const REPO_URL = process.env.T2T_REPO_URL || "github.com/GITHUB_USER/thought2text-eeg-captions";

const THEME = {
  name: "Thought2Text Talk",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "14263A", lt1: "FFFFFF", dk2: "4A5A66", lt2: "EEF2F5",
    accent1: "1F5A8A", // continuous EEG vector z
    accent2: "C2540A", // class label (text)
    accent3: "8A2D7C", // language supervision (token targets)
    accent4: "1E7A5A", // sketch / image feature
    accent5: "8A97A1", accent6: "B3261E",
    hlink: "1F5A8A", folHlink: "8A2D7C",
  },
};
const HEX = THEME.colors;
const RULE = "D5DCE2";       // light rule colour for hex-only options
const MUG_BLUE = "2D6CDF";   // illustration colour of the striped mug (not a semantic colour)

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Can EEG Captions Distinguish Images Within the Same Category?";
pres.author = "Qiheng Li and Juquan Li";
pres.subject = "ECE-GY 6123: Image and Video Processing, New York University";
const C = pres.SchemeColor;
const BLUE = C.accent1, ORANGE = C.accent2, MAGENTA = C.accent3, GREEN = C.accent4, GREY = C.accent5;
const INK = C.text1, SLATE = C.text2, WHITE = C.background1, PANEL = C.background2;
const S = pres.ShapeType;

// ---------- layouts ----------
const legendItems = [
  [ORANGE, "Class label (text)", 1.45],
  [BLUE, "EEG vector z", 1.1],
  [MAGENTA, "Language supervision", 1.7],
  [GREEN, "Sketch / image feature", 1.8],
];
function legendObjects() {
  const objs = [];
  let x = 0.5;
  for (const [col, label, w] of legendItems) {
    objs.push({ rect: { x, y: 7.0, w: 0.16, h: 0.16, fill: { color: col }, line: { color: col, width: 0.5 } } });
    objs.push({ text: { text: label, options: { x: x + 0.22, y: 6.93, w, h: 0.3, fontSize: 11, color: SLATE, margin: 0, valign: "middle" } } });
    x += 0.22 + w + 0.12;
  }
  return objs;
}
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.35, w: 6.6, h: 2.15, fontSize: 36, bold: true, color: INK, align: "left", valign: "top", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.7, w: 6.6, h: 0.9, fontSize: 20, color: SLATE, align: "left", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.35, w: 12.33, h: 1.0, fontSize: 30, bold: true, color: INK, align: "left", valign: "top", margin: 0 }, text: "" } },
    ...legendObjects(),
  ],
  slideNumber: { x: 12.23, y: 6.93, w: 0.6, h: 0.3, fontSize: 11, color: SLATE, align: "right" },
});
pres.defineSlideMaster({
  title: "BACKUP",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.35, w: 12.33, h: 1.0, fontSize: 30, bold: true, color: INK, align: "left", valign: "top", margin: 0 }, text: "" } },
    { text: { text: "BACKUP", options: { x: 0.5, y: 6.93, w: 2, h: 0.3, fontSize: 11, bold: true, color: SLATE, margin: 0, valign: "middle", charSpacing: 2 } } },
  ],
  slideNumber: { x: 12.23, y: 6.93, w: 0.6, h: 0.3, fontSize: 11, color: SLATE, align: "right" },
});

// ---------- helpers ----------
let counter = 0;
const nm = (p) => `${p} ${++counter}`;
function txt(s, text, x, y, w, h, o = {}) {
  const { name, ...rest } = o;
  s.addText(text, { x, y, w, h, isTextBox: true, margin: 0, fontSize: 14, color: INK, valign: "top", align: "left", objectName: nm(name || "Text"), ...rest });
}
function panel(s, x, y, w, h, o = {}) {
  s.addShape(S.roundRect, { x, y, w, h, rectRadius: o.radius ?? 0.08, fill: o.fill || { color: PANEL }, line: o.line || { color: PANEL, width: 0.5 }, objectName: nm(o.name || "Panel") });
}
// kind: solid (filled, white text) | tint (pale fill, dark text) | outline (white fill)
function node(s, text, x, y, w, h, o = {}) {
  const kind = o.kind || "outline", col = o.col || SLATE;
  const base = { x, y, w, h, shape: S.roundRect, rectRadius: 0.06, isTextBox: true, align: o.align || "center", valign: "middle", margin: o.margin ?? 4, fontSize: o.fontSize || 14, bold: o.bold ?? false, objectName: nm(o.name || "Node") };
  if (kind === "solid") Object.assign(base, { fill: { color: col }, color: WHITE, line: { color: col, width: 1 } });
  else if (kind === "tint") Object.assign(base, { fill: { color: col, transparency: 86 }, color: INK, line: { color: col, width: 1.25 } });
  else Object.assign(base, { fill: { color: WHITE }, color: INK, line: { color: col, width: 1.5 } });
  s.addText(text, base);
}
function arrow(s, x1, y1, x2, y2, col, o = {}) {
  const line = { color: col || SLATE, width: o.width || 1.75 };
  if (!o.noHead) line.endArrowType = "triangle";
  if (o.bothHeads) line.beginArrowType = "triangle";
  if (o.dash) line.dashType = o.dash;
  s.addShape(S.line, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipH: x2 < x1, flipV: y2 < y1, line, objectName: nm(o.name || "Arrow") });
}
// Illustrative mug from native shapes. x,y = top-left of the body.
function mug(s, x, y, w, h, variant) {
  s.addShape(S.donut, { x: x + w * 0.72, y: y + h * 0.3, w: w * 0.6, h: h * 0.48, fill: { color: "FFFFFF" }, line: { color: INK, width: 2 }, objectName: nm("Mug handle") });
  s.addShape(S.can, { x, y, w, h, fill: { color: "FFFFFF" }, line: { color: INK, width: 2 }, objectName: nm("Mug body") });
  if (variant === "striped") {
    for (const f of [0.42, 0.62]) {
      s.addShape(S.rect, { x: x + 0.02, y: y + h * f, w: w - 0.04, h: h * 0.1, fill: { color: MUG_BLUE }, line: { color: MUG_BLUE, width: 0.5 }, objectName: nm("Mug stripe") });
    }
  }
}
function bars(s, x, yBase, heights, o = {}) {
  const bw = o.bw || 0.4, gap = o.gap ?? 0.1;
  heights.forEach((hgt, i) => {
    s.addShape(S.rect, { x: x + i * (bw + gap), y: yBase - hgt, w: bw, h: hgt, fill: { color: o.col || MAGENTA }, line: { color: o.col || MAGENTA, width: 0.5 }, objectName: nm("Schematic bar") });
    if (o.labels) txt(s, o.labels[i], x + i * (bw + gap) - 0.1, yBase + 0.04, bw + 0.2, 0.24, { fontSize: 12, align: "center", color: INK });
  });
  s.addShape(S.line, { x: x - 0.05, y: yBase, w: heights.length * (bw + gap) - gap + 0.1, h: 0, line: { color: SLATE, width: 1 }, objectName: nm("Schematic axis") });
}
function letterDot(s, letter, x, y, d = 0.46, col = INK) {
  s.addText(letter, { x, y, w: d, h: d, shape: S.ellipse, isTextBox: true, fill: { color: col }, line: { color: col, width: 0.5 }, color: WHITE, bold: true, fontSize: 16, align: "center", valign: "middle", margin: 0, objectName: nm("Group " + letter) });
}
const captionRuns = (size) => [
  { text: "“A ", options: { fontSize: size } },
  { text: "mug", options: { fontSize: size, bold: true, color: ORANGE } },
  { text: " sits on a table.”", options: { fontSize: size } },
];

// =====================================================================
// ---------- material slots (photos / notebook figures) ----------
// Files come from the notebook's talk_materials/ folder. A slot shows the file when it exists and a dashed,
// labelled frame when it does not, so nothing on a slide is invented.
const fs = require("fs");
const path = require("path");
const MAT_DIR = path.resolve(process.env.T2T_MATERIALS || path.join(__dirname, "..", "materials"));
const MAT_SIZES = fs.existsSync(path.join(__dirname, "material_sizes.json")) ? JSON.parse(fs.readFileSync(path.join(__dirname, "material_sizes.json"), "utf8")) : {};
const MAT = (rel) => (MAT_SIZES[rel] ? path.join(MAT_DIR, rel) : null);
function slot(s, rel, x, y, w, h, label, o = {}) {
  const file = MAT(rel);
  if (file) {
    const [pw, ph] = MAT_SIZES[rel];
    const k = Math.min(w / pw, h / ph), iw = pw * k, ih = ph * k;
    s.addImage({ path: file, x: x + (w - iw) / 2, y: y + (h - ih) / 2, w: iw, h: ih, altText: o.alt || label, objectName: nm("Material " + rel) });
    return true;
  }
  s.addText([
    { text: label, options: { fontSize: 14, bold: true, color: SLATE, breakLine: true } },
    { text: "talk_materials/" + rel, options: { fontSize: 12, color: SLATE, breakLine: true } },
    { text: "produced by the notebook on HPC", options: { fontSize: 12, color: SLATE } },
  ], { x, y, w, h, shape: S.rect, isTextBox: true, align: "center", valign: "middle", margin: 6, fill: { color: WHITE }, line: { color: GREY, width: 1.25, dashType: "dash" }, objectName: nm("Slot " + rel) });
  return false;
}
const two = (a, b, o = {}) => [{ text: a, options: { bold: true, breakLine: true } }, { text: b, options: { fontSize: o.small || 12 } }];
function factCard(s, x, y, w, h, head, lines, o = {}) {
  panel(s, x, y, w, h);
  txt(s, head, x + 0.2, y + 0.12, w - 0.4, 0.3, { fontSize: 14, bold: true, color: o.col || SLATE });
  txt(s, lines, x + 0.2, y + 0.47, w - 0.4, h - 0.57, { fontSize: 14 });
}
const q = (t) => "“" + t + "”";

pres.addSection({ title: "Main talk" });
const MAIN = { masterName: "CONTENT", sectionTitle: "Main talk" };

// ---------- 1. Title ----------
{
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Main talk" });
  txt(s, "ECE-GY 6123: Image and Video Processing  ·  New York University", 0.6, 0.7, 6.6, 0.35, { fontSize: 14, color: SLATE, bold: true });
  s.addText("Can EEG Captions Distinguish Images Within the Same Category?", { placeholder: "title" });
  s.addText("Reproducing Thought2Text and Comparing Five Encoder Objectives", { placeholder: "body" });
  txt(s, "Qiheng Li and Juquan Li", 0.6, 5.2, 6.6, 0.4, { fontSize: 20, bold: true });
  txt(s, "Project mentor: Chenqian Le", 0.6, 5.68, 6.6, 0.35, { fontSize: 16, color: SLATE });

  panel(s, 7.7, 0.6, 5.13, 6.3);
  txt(s, "ILLUSTRATIVE EXAMPLE", 8.0, 0.82, 4.5, 0.28, { fontSize: 12, bold: true, color: SLATE, charSpacing: 2 });
  mug(s, 8.45, 1.85, 1.35, 1.55, "plain");
  mug(s, 10.75, 1.6, 1.2, 1.8, "striped");
  node(s, captionRuns(20), 8.0, 3.95, 4.53, 0.75, { kind: "outline", col: INK, fontSize: 20, name: "Caption" });
  txt(s, "Which mug did the participant see?", 8.0, 4.95, 4.53, 0.9, { fontSize: 24, bold: true, align: "center", valign: "middle" });
  txt(s, "Mugs and sentence are drawn for illustration; they are not model output.", 8.0, 6.05, 4.53, 0.55, { fontSize: 12, color: SLATE, align: "center" });
  s.addNotes(NOTES.title);
}

// ---------- S1. Stage 1 ----------
{
  const s = pres.addSlide(MAIN);
  s.addText("Stage 1: ChannelNet turns one EEG trial into a class label and a 512-D vector", { placeholder: "title" });
  // input
  node(s, [{ text: "EEG trial", options: { bold: true, breakLine: true } }, { text: "128 channels × 440 samples", options: { fontSize: 12, breakLine: true } }, { text: "1 kHz, 55–95 Hz band", options: { fontSize: 12 } }], 0.5, 2.45, 1.6, 1.2, { col: BLUE, margin: 3 });
  arrow(s, 2.1, 3.05, 2.4, 3.05, SLATE);
  // encoder container
  panel(s, 2.4, 1.5, 6.2, 3.1);
  txt(s, [{ text: "ChannelNet encoder", options: { bold: true } }, { text: "   trainable, 5.2 M parameters", options: { color: SLATE } }], 2.6, 1.6, 5.8, 0.3, { fontSize: 15 });
  const blocks = [
    ["Temporal block", "4 parallel 1×33 convolutions along time, dilation 1, 2, 4, 8"],
    ["Spatial block", "4 parallel convolutions across electrodes, heights 128, 64, 42, 32"],
    ["Residual blocks", "4 × (3×3 residual block, then a stride-2 convolution)"],
    ["Linear readout", "3×3 convolution, flatten, then one linear layer to 512-D"],
  ];
  blocks.forEach(([h, d], i) => {
    const x = 2.55 + i * 1.5;
    node(s, [{ text: h, options: { bold: true, breakLine: true } }, { text: d, options: { fontSize: 12 } }], x, 2.05, 1.38, 2.0, { col: SLATE, margin: 4 });
    if (i < 3) arrow(s, x + 1.38, 3.05, x + 1.5, 3.05, SLATE);
  });
  txt(s, "1 × 128 × 440  →  40 maps  →  200 maps  →  downsampled  →  512 numbers", 2.6, 4.17, 5.8, 0.3, { fontSize: 12, color: SLATE });
  // outputs
  arrow(s, 8.6, 3.05, 8.95, 3.05, BLUE);
  node(s, two("EEG vector z", "512-D"), 8.95, 2.72, 1.55, 0.66, { kind: "solid", col: BLUE, margin: 2 });
  arrow(s, 10.5, 3.05, 11.2, 3.05, GREEN, { bothHeads: true });
  txt(s, "MSE", 10.5, 2.72, 0.7, 0.26, { fontSize: 12, bold: true, color: GREEN, align: "center" });
  node(s, "Paired sketch", 11.2, 1.5, 1.63, 0.45, { col: GREEN, bold: true });
  arrow(s, 12.015, 1.95, 12.015, 2.1, GREEN);
  node(s, two("CLIP ViT-B/32", "frozen"), 11.2, 2.1, 1.63, 0.5, { kind: "tint", col: GREEN, margin: 2 });
  arrow(s, 12.015, 2.6, 12.015, 2.72, GREEN);
  node(s, two("Sketch feature v", "512-D target"), 11.2, 2.72, 1.63, 0.66, { kind: "solid", col: GREEN, margin: 2 });
  arrow(s, 9.725, 3.38, 9.725, 3.75, ORANGE);
  node(s, two("Linear 512 → 40", "class scores"), 8.95, 3.75, 1.55, 0.6, { col: ORANGE, margin: 2 });
  arrow(s, 10.5, 4.05, 11.2, 4.05, ORANGE);
  node(s, two("Predicted label", "highest of 40 classes"), 11.2, 3.75, 1.63, 0.6, { kind: "solid", col: ORANGE, margin: 2 });
  txt(s, "cross-entropy with the true class", 8.95, 4.4, 3.88, 0.25, { fontSize: 12, color: ORANGE, bold: true, align: "center" });

  factCard(s, 0.5, 4.85, 4.4, 1.85, "TRAINING IN OUR AUTHOR-PROTOCOL RUN", [
    { text: "7,959 training trials from 6 participants", options: { bullet: true, breakLine: true } },
    { text: "Loss = class cross-entropy + MSE(z, v)", options: { bullet: true, breakLine: true } },
    { text: "100 epochs; checkpoint with the best validation accuracy", options: { bullet: true } },
  ]);
  panel(s, 5.1, 4.85, 3.5, 1.85);
  txt(s, "ON THE 1,987 TEST TRIALS", 5.3, 4.97, 3.1, 0.3, { fontSize: 14, bold: true, color: SLATE });
  txt(s, "57.8%", 5.3, 5.32, 1.5, 0.6, { fontSize: 30, bold: true, color: ORANGE, valign: "middle" });
  txt(s, "40-way accuracy (chance 2.5%)", 5.3, 5.95, 1.5, 0.6, { fontSize: 12 });
  txt(s, "0.52", 6.95, 5.32, 1.5, 0.6, { fontSize: 30, bold: true, color: BLUE, valign: "middle" });
  txt(s, "mean cosine between z and v", 6.95, 5.95, 1.5, 0.6, { fontSize: 12 });
  factCard(s, 8.8, 4.85, 4.03, 1.85, "WHAT THE LATER STAGES USE", [
    { text: "The predicted label, written into the prompt as a word", options: { bullet: true, breakLine: true } },
    { text: "The vector z, turned into one input token for the language model", options: { bullet: true } },
  ]);
  s.addNotes(NOTES.stage1);
}

// ---------- S2. Stage 2 ----------
{
  const s = pres.addSlide(MAIN);
  s.addText("Stage 2: a one-token projector learns to caption from sketch features, with no EEG", { placeholder: "title" });
  // row 1: image side
  node(s, two("Sketch", "of a training image"), 0.5, 1.6, 1.55, 0.8, { col: GREEN, margin: 2 });
  arrow(s, 2.05, 2.0, 2.4, 2.0, GREEN);
  node(s, two("CLIP ViT-B/32", "frozen"), 2.4, 1.6, 1.55, 0.8, { kind: "tint", col: GREEN, margin: 2 });
  arrow(s, 3.95, 2.0, 4.3, 2.0, GREEN);
  node(s, two("Sketch feature v", "512-D"), 4.3, 1.6, 1.6, 0.8, { kind: "solid", col: GREEN, margin: 2 });
  arrow(s, 5.9, 2.0, 6.25, 2.0, GREEN);
  s.addText([{ text: "Projector P", options: { bold: true, fontSize: 16, breakLine: true } }, { text: "one linear layer, 512 → 4,096", options: { fontSize: 12, breakLine: true } }, { text: "the only trainable part: 2.1 M parameters", options: { fontSize: 12, bold: true, color: GREEN } }],
    { x: 6.25, y: 1.5, w: 2.75, h: 1.0, shape: S.roundRect, rectRadius: 0.06, isTextBox: true, align: "center", valign: "middle", margin: 3, fill: { color: WHITE }, line: { color: GREEN, width: 3 }, color: INK, objectName: "Projector P" });
  // elbow from P down to the token chip
  arrow(s, 7.625, 2.5, 7.625, 2.78, GREEN, { noHead: true });
  arrow(s, 7.625, 2.78, 4.3, 2.78, GREEN, { noHead: true });
  arrow(s, 4.3, 2.78, 4.3, 3.1, GREEN);
  txt(s, "1 token (4,096 numbers)", 4.45, 2.82, 2.6, 0.24, { fontSize: 12, color: GREEN, bold: true });
  // row 2: LLM input sequence
  txt(s, "INPUT SEQUENCE OF THE LANGUAGE MODEL", 0.5, 2.82, 3.4, 0.24, { fontSize: 12, bold: true, color: SLATE });
  node(s, [{ text: "system: ", options: { color: SLATE, fontSize: 12 } }, { text: "You are a helpful assistant." }], 0.5, 3.1, 3.0, 0.62, { kind: "tint", col: GREY, margin: 3 });
  node(s, "token from P", 3.6, 3.1, 1.4, 0.62, { kind: "solid", col: GREEN, bold: true, margin: 2 });
  node(s, "elephant", 5.1, 3.1, 1.1, 0.62, { kind: "solid", col: ORANGE, bold: true, margin: 2 });
  node(s, "Describe this image in one sentence:", 6.3, 3.1, 2.7, 0.62, { kind: "tint", col: GREY, margin: 3 });
  txt(s, "object name of the image", 4.7, 3.76, 1.9, 0.24, { fontSize: 12, color: ORANGE, bold: true, align: "center" });
  arrow(s, 9.0, 3.41, 9.35, 3.41, SLATE);
  node(s, two("LLM", "frozen, Mistral-7B or Qwen2.5-7B"), 9.35, 2.9, 1.55, 1.02, { kind: "tint", col: GREY, margin: 3 });
  arrow(s, 10.9, 3.41, 11.2, 3.41, MAGENTA);
  node(s, two("Next-word loss", "against the reference caption"), 11.2, 2.9, 1.63, 1.02, { kind: "solid", col: MAGENTA, margin: 3 });
  // gradient path
  arrow(s, 12.015, 2.9, 12.015, 2.0, MAGENTA, { noHead: true, dash: "dash" });
  arrow(s, 12.015, 2.0, 9.0, 2.0, MAGENTA, { dash: "dash" });
  txt(s, "gradient passes through the frozen LLM and updates only P", 9.15, 1.5, 3.68, 0.45, { fontSize: 12, bold: true, color: MAGENTA });
  txt(s, "Example of one training item: the sketch of an elephant photo, the word “elephant”, and that photo’s reference caption.", 0.5, 4.15, 12.33, 0.3, { fontSize: 14, color: SLATE });

  factCard(s, 0.5, 4.85, 4.4, 1.85, "TRAINING IN OUR RUN (MISTRAL)", [
    { text: "7,959 examples: sketch feature, object name, caption", options: { bullet: true, breakLine: true } },
    { text: "5 epochs", options: { bullet: true, breakLine: true } },
    { text: "The 7B-parameter language model is never updated", options: { bullet: true } },
  ]);
  panel(s, 5.1, 4.85, 3.5, 1.85);
  txt(s, "VALIDATION LOSS OF THE PROJECTOR", 5.3, 4.97, 3.1, 0.3, { fontSize: 14, bold: true, color: SLATE });
  txt(s, "5.44 → 2.72", 5.3, 5.32, 3.1, 0.6, { fontSize: 30, bold: true, color: MAGENTA, valign: "middle" });
  txt(s, "before training → after 5 epochs", 5.3, 5.95, 3.1, 0.3, { fontSize: 12 });
  factCard(s, 8.8, 4.85, 4.03, 1.85, "WHY THIS STAGE EXISTS", [
    { text: "The language model has never seen a 512-D feature. Clean image features teach it to read one projected token as “the image” before any EEG is involved." },
  ]);
  s.addNotes(NOTES.stage2);
}

// ---------- S3. Stage 3 ----------
{
  const s = pres.addSlide(MAIN);
  s.addText("Stage 3: the same projector is adapted to EEG vectors, and generation needs no image", { placeholder: "title" });
  txt(s, "TRAINING", 0.5, 1.5, 2, 0.26, { fontSize: 12, bold: true, color: SLATE, charSpacing: 2 });
  node(s, two("EEG trial", "128 × 440"), 0.5, 1.85, 1.35, 0.8, { col: BLUE, margin: 2 });
  arrow(s, 1.85, 2.25, 2.15, 2.25, SLATE);
  node(s, two("ChannelNet", "from Stage 1, frozen"), 2.15, 1.85, 1.65, 0.8, { kind: "tint", col: GREY, margin: 2 });
  arrow(s, 3.8, 2.25, 4.1, 2.25, BLUE);
  node(s, two("EEG vector z", "512-D"), 4.1, 1.85, 1.45, 0.8, { kind: "solid", col: BLUE, margin: 2 });
  arrow(s, 5.55, 2.25, 5.85, 2.25, BLUE);
  s.addText([{ text: "EEG projector", options: { bold: true, fontSize: 16, breakLine: true } }, { text: "same linear layer, 512 → 4,096", options: { fontSize: 12, breakLine: true } }, { text: "trainable", options: { fontSize: 12, bold: true, color: BLUE } }],
    { x: 5.85, y: 1.75, w: 2.45, h: 1.0, shape: S.roundRect, rectRadius: 0.06, isTextBox: true, align: "center", valign: "middle", margin: 3, fill: { color: WHITE }, line: { color: BLUE, width: 3 }, color: INK, objectName: "EEG projector" });
  // init options above/right
  node(s, two("Start = copy of P", "from Stage 2 (condition ALL)"), 8.75, 1.5, 2.55, 0.62, { kind: "solid", col: GREEN, margin: 2 });
  arrow(s, 8.75, 1.95, 8.3, 2.1, GREEN, { width: 2.25 });
  node(s, two("Start = random weights", "no Stage 2 (condition NO STAGE2)"), 8.75, 2.28, 2.55, 0.62, { col: GREY, margin: 2 });
  arrow(s, 8.75, 2.59, 8.3, 2.45, GREY, { dash: "dash" });
  // sequence
  arrow(s, 7.075, 2.75, 7.075, 3.0, BLUE, { noHead: true });
  arrow(s, 7.075, 3.0, 1.2, 3.0, BLUE, { noHead: true });
  arrow(s, 1.2, 3.0, 1.2, 3.25, BLUE);
  node(s, "token from z", 0.5, 3.25, 1.4, 0.6, { kind: "solid", col: BLUE, bold: true, margin: 2 });
  node(s, "class name", 2.0, 3.25, 1.3, 0.6, { kind: "solid", col: ORANGE, bold: true, margin: 2 });
  node(s, "Describe this image in one sentence:", 3.4, 3.25, 2.9, 0.6, { kind: "tint", col: GREY, margin: 3 });
  arrow(s, 6.3, 3.55, 6.65, 3.55, SLATE);
  node(s, two("LLM", "frozen"), 6.65, 3.2, 1.2, 0.7, { kind: "tint", col: GREY, margin: 2 });
  arrow(s, 7.85, 3.55, 8.2, 3.55, MAGENTA);
  node(s, two("Next-word loss", "against the reference caption"), 8.2, 3.2, 2.2, 0.7, { kind: "solid", col: MAGENTA, margin: 2 });
  txt(s, [{ text: "Author protocol: ", options: { bold: true } }, { text: "5 epochs on the 6,769 of 7,959 training trials that Stage 1 classified correctly. Only the projector is updated." }], 10.6, 3.05, 2.23, 1.1, { fontSize: 12 });

  // generation strip
  panel(s, 0.5, 4.35, 12.33, 2.35, { fill: { color: WHITE }, line: { color: INK, width: 1.5 } });
  txt(s, [{ text: "AT TEST TIME   ", options: { bold: true, color: SLATE } }, { text: "No image and no true label: two inputs reach the frozen LLM", options: { bold: true } }], 0.7, 4.45, 11.9, 0.3, { fontSize: 15 });
  node(s, "EEG trial", 0.7, 5.17, 1.25, 0.6, { col: BLUE, bold: true });
  arrow(s, 1.95, 5.47, 2.25, 5.47, SLATE);
  node(s, "Stage 1 encoder", 2.25, 5.17, 1.5, 0.6, { col: SLATE, bold: true });
  arrow(s, 3.75, 5.35, 4.05, 5.13, ORANGE);
  arrow(s, 3.75, 5.59, 4.05, 5.8, BLUE);
  node(s, "Predicted label, e.g. “elephant”", 4.05, 4.86, 2.85, 0.54, { kind: "solid", col: ORANGE, bold: true, margin: 2 });
  node(s, "EEG vector z (512-D)", 4.05, 5.53, 2.85, 0.54, { kind: "solid", col: BLUE, bold: true, margin: 2 });
  arrow(s, 6.9, 5.13, 7.2, 5.13, ORANGE);
  arrow(s, 6.9, 5.8, 7.2, 5.8, BLUE);
  node(s, "Text in the prompt", 7.2, 4.86, 2.3, 0.54, { kind: "tint", col: ORANGE });
  node(s, "EEG projector → 1 token", 7.2, 5.53, 2.3, 0.54, { kind: "tint", col: BLUE });
  arrow(s, 9.5, 5.13, 9.85, 5.3, ORANGE);
  arrow(s, 9.5, 5.8, 9.85, 5.63, BLUE);
  node(s, two("LLM", "frozen"), 9.85, 5.0, 1.35, 0.94, { kind: "tint", col: GREY });
  arrow(s, 11.2, 5.47, 11.5, 5.47, SLATE);
  node(s, "Caption", 11.5, 5.17, 1.13, 0.6, { col: SLATE, bold: true });
  txt(s, "In our reproduction the predicted label was correct in 1,150 of the 1,987 test prompts. Decoding is greedy, up to 100 new tokens.", 0.7, 6.22, 11.9, 0.3, { fontSize: 12, color: SLATE });
  s.addNotes(NOTES.stage3);
}

// Real captions and numbers below are read from the notebook's exports (talk_materials/*.csv, *.json), not typed in.
const TRACE = JSON.parse(fs.readFileSync(path.join(MAT_DIR, "sample476_meta.json"), "utf8"));
const CAPS = {};
fs.readFileSync(path.join(MAT_DIR, "sample476_captions.json"), "utf8").trim().split("\n").map((l) => JSON.parse(l)).forEach((r) => { CAPS[r.llm.split("-")[0] + "|" + r.variant] = r; });
const T1ROWS = {};
JSON.parse(fs.readFileSync(path.join(MAT_DIR, "table1_recomputed.json"), "utf8")).forEach((r) => { T1ROWS[r.llm.split("-")[0] + "|" + r.variant] = r; });
const cap = (llm, v) => CAPS[llm + "|" + v].prediction.replace(/\s+/g, " ").trim();
const r1 = (llm, v) => CAPS[llm + "|" + v].rouge1.toFixed(1);
const STAGE1_STATS = fs.existsSync(path.join(MAT_DIR, "sample476_stage1_stats.json")) ? JSON.parse(fs.readFileSync(path.join(MAT_DIR, "sample476_stage1_stats.json"), "utf8")) : null;

// ---------- T1. One trial through Stage 1 ----------
{
  const s = pres.addSlide(MAIN);
  s.addText(`One test trial through Stage 1: the encoder names the ${TRACE.true_label}`, { placeholder: "title" });
  slot(s, `images/${TRACE.image_id}.JPEG`, 0.5, 1.5, 2.8, 2.15, "Stimulus photo");
  slot(s, `images/${TRACE.image_id}_sketch.JPEG`, 3.5, 1.5, 2.25, 2.15, "Sketch (Stage 1 target)");
  slot(s, "slide_eeg.png", 5.95, 1.5, 4.3, 2.15, "EEG trial, 128 × 440", { alt: "Heat map of the EEG trial: 128 channels by 440 time samples" });
  panel(s, 10.45, 1.5, 2.38, 2.15);
  txt(s, "STAGE 1 PREDICTS", 10.6, 1.6, 2.1, 0.26, { fontSize: 12, bold: true, color: SLATE });
  node(s, q(TRACE.pred_label), 10.6, 1.95, 2.08, 0.6, { kind: "solid", col: ORANGE, bold: true, fontSize: 20 });
  const probLine = STAGE1_STATS ? `Probability ${(100 * STAGE1_STATS.pred_prob).toFixed(0)}%; next is ${STAGE1_STATS.top5[1][0]} at ${(100 * STAGE1_STATS.top5[1][1]).toFixed(0)}%. ` : "";
  txt(s, [{ text: TRACE.cls_correct ? "Matches the true class" : "Differs from the true class", options: { bold: true, breakLine: true } }, { text: probLine + "This word goes into the prompt." }], 10.6, 2.65, 2.08, 0.95, { fontSize: 12 });
  txt(s, [{ text: `Test trial ${TRACE.sample_id}, participant ${TRACE.subject_id}, picture ${TRACE.image_id}.  Reference caption: ` }, { text: q(TRACE.reference), options: { bold: true } }], 0.5, 3.75, 12.33, 0.3, { fontSize: 12 });

  slot(s, "slide_z_vs_v.png", 0.5, 4.15, 9.1, 2.55, "EEG vector z against sketch feature v for this trial", { alt: "Three panels: z and v as colour strips sorted by v, a per-dimension scatter of z against v, and a histogram of the cosine between z and the sketch feature of each test picture with the trial’s own sketch marked" });
  panel(s, 9.8, 4.15, 3.03, 2.55);
  txt(s, "HOW CLOSE IS z TO v?", 10.0, 4.25, 2.65, 0.26, { fontSize: 12, bold: true, color: SLATE });
  if (STAGE1_STATS) {
    txt(s, STAGE1_STATS.cos_z_v.toFixed(2), 10.0, 4.55, 1.3, 0.55, { fontSize: 28, bold: true, color: BLUE, valign: "middle" });
    txt(s, "cosine for this trial", 11.3, 4.55, 1.4, 0.55, { fontSize: 12, valign: "middle" });
    txt(s, `Its own sketch ranks ${STAGE1_STATS.own_sketch_rank} of ${STAGE1_STATS.n_test_pictures} test pictures by cosine (right panel).`, 10.0, 5.15, 2.65, 0.5, { fontSize: 12 });
  } else {
    txt(s, "The per-trial cosine and rank come with the figure on the left.", 10.0, 4.6, 2.65, 0.95, { fontSize: 12, color: SLATE });
  }
  txt(s, [{ text: "All 1,987 test trials: ", options: { bold: true } }, { text: "mean cosine 0.52, MSE 0.30. z is trained toward v but does not reproduce it." }], 10.0, 5.72, 2.65, 0.9, { fontSize: 12 });
  s.addNotes(NOTES.trace1);
}

// ---------- T2. With vs without Stage 2 ----------
{
  const s = pres.addSlide(MAIN);
  s.addText("Same EEG vector and label, two projectors: Stage 2 pretraining changes the sentence", { placeholder: "title" });
  // shared input
  node(s, two("EEG vector z", `test trial ${TRACE.sample_id}`), 0.5, 1.6, 1.75, 0.75, { kind: "solid", col: BLUE, margin: 2 });
  txt(s, "+", 2.25, 1.6, 0.3, 0.75, { fontSize: 20, bold: true, align: "center", valign: "middle" });
  node(s, two("Label " + q(TRACE.pred_label), "predicted by Stage 1"), 2.55, 1.6, 1.95, 0.75, { kind: "solid", col: ORANGE, margin: 2 });
  const colX = [4.95, 9.0], colW = 3.83;
  node(s, two("With Stage 2 (ALL)", "projector pretrained on sketches, then adapted to EEG"), colX[0], 1.5, colW, 0.95, { kind: "tint", col: GREEN, margin: 3, fontSize: 16 });
  node(s, two("Without Stage 2 (NO STAGE2)", "projector trained on EEG only, from random weights"), colX[1], 1.5, colW, 0.95, { kind: "tint", col: GREY, margin: 3, fontSize: 16 });
  [["Mistral", "Mistral-7B"], ["Qwen2.5", "Qwen2.5-7B"]].forEach(([key, name], i) => {
    const y = 2.6 + i * 1.5;
    txt(s, name, 0.5, y, 4.0, 1.4, { fontSize: 18, bold: true, valign: "middle", align: "right" });
    ["ALL", "NO_STAGE2"].forEach((v, j) => {
      const refuse = CAPS[key + "|" + v].refuse === 1;
      s.addText([{ text: q(cap(key, v)), options: { fontSize: 15, breakLine: true } }, { text: `ROUGE-1 with the reference: ${r1(key, v)}` + (refuse ? "  ·  a refusal" : ""), options: { fontSize: 12, color: SLATE } }],
        { x: colX[j], y, w: colW, h: 1.4, shape: S.roundRect, rectRadius: 0.06, isTextBox: true, align: "left", valign: "middle", margin: 8, fill: { color: WHITE }, line: { color: refuse ? C.accent6 : INK, width: 1.5 }, color: INK, objectName: nm("Caption " + key + " " + v) });
    });
  });
  txt(s, [{ text: "Reference caption: ", options: { color: SLATE } }, { text: q(TRACE.reference), options: { bold: true } }], 0.5, 5.58, 12.33, 0.28, { fontSize: 14, align: "right" });
  const a = (k, v, f) => T1ROWS[k + "|" + v][f].toFixed(1);
  node(s, [{ text: "All 1,987 test trials.  ", options: { bold: true } },
    { text: `ROUGE-1 with vs without Stage 2:  Mistral ${a("Mistral", "ALL", "R1")} vs ${a("Mistral", "NO_STAGE2", "R1")}   ·   Qwen ${a("Qwen2.5", "ALL", "R1")} vs ${a("Qwen2.5", "NO_STAGE2", "R1")}   ·   Qwen refusals ${a("Qwen2.5", "ALL", "Ref")}% vs ${a("Qwen2.5", "NO_STAGE2", "Ref")}%` }],
    0.5, 5.98, 12.33, 0.72, { kind: "solid", col: INK, fontSize: 16, name: "Aggregate" });
  s.addNotes(NOTES.trace2);
}

// ---------- T3. Remaining ablations ----------
{
  const s = pres.addSlide(MAIN);
  s.addText(`Without the label the ${TRACE.true_label} disappears; with only the label it stays`, { placeholder: "title" });
  const X = { c: 0.5, i: 2.35, t: 5.35, b: 10.35 };
  txt(s, "CONDITION", X.c, 1.5, 1.7, 0.26, { fontSize: 12, bold: true, color: SLATE });
  txt(s, "WHAT THE LLM RECEIVES", X.i, 1.5, 2.8, 0.26, { fontSize: 12, bold: true, color: SLATE });
  txt(s, `MISTRAL OUTPUT FOR TEST TRIAL ${TRACE.sample_id}`, X.t, 1.5, 4.8, 0.26, { fontSize: 12, bold: true, color: SLATE });
  txt(s, "NAMES TRUE CLASS (1,987 TRIALS)", X.b, 1.5, 2.48, 0.26, { fontSize: 12, bold: true, color: SLATE });
  const rows = [
    ["ALL", "ALL", ["z", "label"]],
    ["ONLY EEG", "ONLY_EEG", ["z", null]],
    ["ONLY OBJ", "ONLY_OBJ", [null, "label"]],
    ["OBJ + RAND", "OBJ+RAND_EMB", ["rand", "label"]],
  ];
  rows.forEach(([name, v, ins], i) => {
    const y = 1.86 + i * 0.98, h = 0.88;
    panel(s, 0.5, y, 12.33, h, { name: "Row " + name });
    txt(s, name, X.c + 0.15, y, 1.6, h, { fontSize: 16, bold: true, valign: "middle" });
    if (ins[0] === "z") node(s, "EEG token", X.i, y + 0.19, 1.3, 0.5, { kind: "solid", col: BLUE, bold: true, margin: 2 });
    else if (ins[0] === "rand") node(s, "random token", X.i, y + 0.19, 1.3, 0.5, { col: GREY, bold: true, margin: 2 });
    else txt(s, "—", X.i, y + 0.19, 1.3, 0.5, { fontSize: 16, color: SLATE, align: "center", valign: "middle" });
    if (ins[1]) node(s, q(TRACE.pred_label), X.i + 1.42, y + 0.19, 1.3, 0.5, { kind: "solid", col: ORANGE, bold: true, margin: 2 });
    else txt(s, "—", X.i + 1.42, y + 0.19, 1.3, 0.5, { fontSize: 16, color: SLATE, align: "center", valign: "middle" });
    let runs;
    const text = cap("Mistral", v);
    const echo = "Describe this image in one sentence:";
    if (text.startsWith(echo)) runs = [{ text: "“" + echo + " ", options: { color: SLATE, italic: true } }, { text: text.slice(echo.length).trim() + "”" }];
    else runs = [{ text: q(text) }];
    txt(s, runs, X.t, y, 4.8, h, { fontSize: 14, valign: "middle" });
    const pct = T1ROWS["Mistral|" + v].Name;
    s.addShape(S.rect, { x: X.b, y: y + 0.27, w: Math.max(0.02, 1.6 * pct / 100), h: 0.34, fill: { color: ORANGE }, line: { color: ORANGE, width: 0.5 }, objectName: nm("Name-hit bar") });
    txt(s, pct.toFixed(1) + "%", X.b + 1.6 * pct / 100 + 0.1, y + 0.27, 0.9, 0.34, { fontSize: 14, bold: true, valign: "middle" });
  });
  txt(s, [
    { text: "Grey italics: the prompt echoed back by the model in ONLY OBJ.  ", options: { color: SLATE } },
    { text: "Qwen on the same trial: ", options: { bold: true } },
    { text: `ONLY EEG gives ${q(cap("Qwen2.5", "ONLY_EEG"))}  OBJ + RAND is a refusal.` },
  ], 0.5, 5.85, 12.33, 0.55, { fontSize: 12 });
  txt(s, "The three ablation conditions were decoded with sampling under the author protocol, so their exact words vary from run to run.", 0.5, 6.42, 12.33, 0.28, { fontSize: 12, color: SLATE });
  s.addNotes(NOTES.trace3);
}

// ---------- 3. Reproduction ----------
{
  const s = pres.addSlide(MAIN);
  s.addText("We reproduced Thought2Text, and caption object names followed the label in the prompt", { placeholder: "title" });
  txt(s, "Author protocol  ·  Mistral and Qwen both reproduced  ·  the same 1,987 test trials in every condition", 0.5, 1.5, 12.33, 0.35, { fontSize: 16, color: SLATE });

  panel(s, 0.5, 2.05, 4.1, 4.65);
  txt(s, "Image pretraining of the projector raises ROUGE-1 (Mistral)", 0.75, 2.2, 3.6, 0.6, { fontSize: 16, bold: true });
  txt(s, "32.5", 0.75, 3.0, 3.6, 0.75, { fontSize: 48, bold: true, color: GREEN, valign: "middle" });
  txt(s, "Image-pretrained projector kept (ALL)", 0.75, 3.78, 3.6, 0.55, { fontSize: 14 });
  txt(s, "30.3", 0.75, 4.5, 3.6, 0.75, { fontSize: 48, bold: true, color: SLATE, valign: "middle" });
  txt(s, [{ text: "Projector trained from scratch on EEG", options: { breakLine: true } }, { text: "(NO STAGE2)" }], 0.75, 5.28, 3.6, 0.55, { fontSize: 14 });
  txt(s, "ROUGE-1 × 100, same greedy decoding rule", 0.75, 6.2, 3.6, 0.3, { fontSize: 12, color: SLATE });

  panel(s, 4.9, 2.05, 7.93, 4.65);
  txt(s, "Did the caption name the true category? (Mistral, ALL)", 5.15, 2.2, 7.4, 0.35, { fontSize: 16, bold: true });
  const cx = 7.2, cy = 2.7, cw = 3.1, ch = 2.9, L = { x: 0.03, y: 0.04, w: 0.93, h: 0.8 };
  s.addChart(pres.charts.BAR, [{ name: "Captions naming the true category (%)", labels: ["Prompt label correct (963 of 1,150 trials)", "Prompt label wrong (3 of 837 trials)"], values: [83.7, 0.4] }], {
    x: cx, y: cy, w: cw, h: ch, barDir: "bar", layout: L, catAxisHidden: true, catAxisOrientation: "maxMin",
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 50, valAxisLabelFormatCode: '0"%"',
    valAxisLabelFontFace: "+mn-lt", valAxisLabelFontSize: 14, valAxisLabelColor: HEX.dk2, catAxisLabelFontFace: "+mn-lt",
    valGridLine: { color: RULE, size: 0.75 }, catGridLine: { style: "none" }, valAxisLineShow: false,
    chartColors: [ORANGE], barGapWidthPct: 60, showLegend: false, showValue: false,
    altText: "Bar chart: captions named the true category in 83.7% of trials when the prompt label was correct and 0.4% when it was wrong.",
  });
  const rc = [cy + ch * (L.y + L.h * 0.25), cy + ch * (L.y + L.h * 0.75)];
  txt(s, "Prompt label correct", 5.15, rc[0] - 0.35, 1.95, 0.7, { fontSize: 16, bold: true, valign: "middle" });
  txt(s, "Prompt label wrong", 5.15, rc[1] - 0.35, 1.95, 0.7, { fontSize: 16, bold: true, valign: "middle" });
  txt(s, "83.7%", 10.45, rc[0] - 0.5, 2.2, 0.6, { fontSize: 36, bold: true, color: ORANGE, valign: "middle" });
  txt(s, "963 / 1,150 trials", 10.45, rc[0] + 0.12, 2.2, 0.3, { fontSize: 14 });
  txt(s, "0.4%", 10.45, rc[1] - 0.5, 2.2, 0.6, { fontSize: 36, bold: true, color: ORANGE, valign: "middle" });
  txt(s, "3 / 837 trials", 10.45, rc[1] + 0.12, 2.2, 0.3, { fontSize: 14 });
  txt(s, [{ text: "Read this as an association. ", options: { bold: true } }, { text: "Trials are stratified by whether the predicted label was correct; the label was not manipulated." }], 5.15, 5.85, 7.4, 0.65, { fontSize: 14 });
  s.addNotes(NOTES.repro);
}

// ---------- 4. Why change the objective ----------
{
  const s = pres.addSlide(MAIN);
  s.addText("The label can write a plausible caption, but telling two mugs apart needs evidence for other words", { placeholder: "title" });
  const PY = 1.5, PH = 3.5;
  // A
  panel(s, 0.5, PY, 3.9, PH);
  txt(s, "Knowing “mug” is enough for a plausible sentence", 0.7, PY + 0.12, 3.5, 0.6, { fontSize: 16, bold: true });
  mug(s, 1.0, 2.6, 0.95, 1.05, "plain");
  mug(s, 2.75, 2.45, 0.85, 1.2, "striped");
  txt(s, "white", 0.75, 3.7, 1.6, 0.26, { fontSize: 14, align: "center" });
  txt(s, "blue-striped", 2.45, 3.7, 1.6, 0.26, { fontSize: 14, align: "center" });
  node(s, captionRuns(16), 0.75, 4.12, 3.4, 0.48, { kind: "outline", col: INK, fontSize: 16, name: "Caption" });
  txt(s, "Illustrative: the sentence fits both mugs", 0.75, 4.68, 3.4, 0.25, { fontSize: 12, color: SLATE, align: "center" });
  // B
  panel(s, 4.6, PY, 3.9, PH);
  txt(s, "MSE gives equal feature errors the same penalty", 4.8, PY + 0.12, 3.5, 0.6, { fontSize: 16, bold: true });
  const ccx = 6.55, ccy = 3.3, r = 0.85;
  s.addShape(S.ellipse, { x: ccx - r, y: ccy - r, w: 2 * r, h: 2 * r, fill: { color: WHITE }, line: { color: GREEN, width: 1.5, dashType: "dash" }, objectName: nm("Equal-error circle") });
  const a1 = (-35 * Math.PI) / 180, a2 = (150 * Math.PI) / 180;
  arrow(s, ccx, ccy, ccx + r * Math.cos(a1), ccy + r * Math.sin(a1), BLUE, { width: 2.25 });
  arrow(s, ccx, ccy, ccx + r * Math.cos(a2), ccy + r * Math.sin(a2), BLUE, { width: 2.25 });
  s.addShape(S.ellipse, { x: ccx - 0.09, y: ccy - 0.09, w: 0.18, h: 0.18, fill: { color: GREEN }, line: { color: GREEN, width: 0.5 }, objectName: nm("Sketch feature v") });
  txt(s, "v", ccx + 0.1, ccy + 0.06, 0.3, 0.26, { fontSize: 14, bold: true, color: GREEN });
  txt(s, "error 1", ccx + r * Math.cos(a1) + 0.08, ccy + r * Math.sin(a1) - 0.2, 0.8, 0.26, { fontSize: 14, bold: true, color: BLUE });
  txt(s, "error 2", 4.75, ccy + r * Math.sin(a2) - 0.2, 0.95, 0.26, { fontSize: 14, bold: true, color: BLUE, align: "right" });
  txt(s, "Same length, same squared error", 4.8, 4.4, 3.5, 0.3, { fontSize: 14, bold: true, align: "center" });
  txt(s, "Schematic", 4.8, 4.68, 3.5, 0.24, { fontSize: 12, color: SLATE, align: "center" });
  // C
  panel(s, 8.7, PY, 4.13, PH);
  txt(s, "The next word can react very differently", 8.9, PY + 0.12, 3.75, 0.6, { fontSize: 16, bold: true });
  txt(s, [{ text: "Striped mug, after the prefix " }, { text: "“a ceramic mug with …”", options: { bold: true } }], 8.9, 2.25, 3.75, 0.5, { fontSize: 14 });
  txt(s, "After error 1", 9.0, 2.85, 1.5, 0.26, { fontSize: 14, bold: true, color: BLUE, align: "center" });
  txt(s, "After error 2", 10.95, 2.85, 1.5, 0.26, { fontSize: 14, bold: true, color: BLUE, align: "center" });
  bars(s, 9.05, 4.1, [0.85, 0.5, 0.12], { labels: ["blue", "striped", "white"] });
  bars(s, 11.0, 4.1, [0.2, 0.12, 0.8], { labels: ["blue", "striped", "white"] });
  txt(s, "Next-word probability, schematic (not measured)", 8.9, 4.62, 3.75, 0.25, { fontSize: 12, color: SLATE, align: "center" });
  // hypothesis
  panel(s, 0.5, 5.2, 12.33, 1.5, { fill: { color: MAGENTA, transparency: 90 }, line: { color: MAGENTA, width: 1.5 } });
  txt(s, "HYPOTHESIS  ·  STATED BEFORE THE EXPERIMENT", 0.8, 5.33, 11.7, 0.28, { fontSize: 12, bold: true, color: MAGENTA, charSpacing: 2 });
  txt(s, "If the EEG encoder is trained directly on next-word prediction, will the generated captions keep more of the differences between images of the same class?", 0.8, 5.68, 11.7, 0.9, { fontSize: 20, bold: true });
  s.addNotes(NOTES.why);
}

// ---------- 5. Five objectives ----------
{
  const s = pres.addSlide(MAIN);
  s.addText("Five encoder objectives share one class loss and test five different explanations", { placeholder: "title" });
  panel(s, 0.5, 1.5, 3.95, 5.2);
  txt(s, "Stage 1 output: what supervises z?", 0.7, 1.62, 3.55, 0.32, { fontSize: 16, bold: true });
  node(s, "ChannelNet", 0.7, 2.1, 1.45, 0.5, { col: SLATE, bold: true });
  arrow(s, 2.15, 2.35, 2.55, 2.35, BLUE);
  node(s, "EEG vector z", 2.55, 2.1, 1.7, 0.5, { kind: "solid", col: BLUE, bold: true });
  const rows5 = [
    ["Class CE", "solid", ORANGE, "40-way label loss, kept in every group"],
    ["Feature", "solid", GREEN, "z vs. sketch feature v, by MSE or Huber"],
    ["Soft token", "tint", MAGENTA, "KL to the image teacher’s next-word distribution"],
    ["Hard token", "solid", MAGENTA, "CE on the reference caption’s next word"],
  ];
  rows5.forEach(([lab, kind, col, d], i) => {
    const y = 2.88 + i * 0.68;
    node(s, lab, 0.7, y, 1.25, 0.5, { kind, col, bold: true, margin: 2 });
    txt(s, d, 2.07, y - 0.03, 2.25, 0.56, { fontSize: 14, valign: "middle" });
  });
  node(s, [
    { text: "L = 0.5 L", options: { fontSize: 16, bold: true } }, { text: "class", options: { fontSize: 16, bold: true, subscript: true } },
    { text: " + 0.5 R + 0.5 U", options: { fontSize: 16, bold: true, breakLine: true } },
    { text: "R: feature term   U: token term   (unused = 0)", options: { fontSize: 12 } },
  ], 0.7, 5.72, 3.55, 0.8, { kind: "outline", col: INK, margin: 2, name: "Loss formula" });

  // matrix
  const X = { g: 4.75, f: 5.6, t: 7.2, d: 9.1 }, RW = 8.08;
  txt(s, "GROUP", X.g, 1.52, 0.8, 0.26, { fontSize: 12, bold: true, color: SLATE });
  txt(s, "FEATURE TERM", X.f, 1.52, 1.45, 0.26, { fontSize: 12, bold: true, color: SLATE, align: "center" });
  txt(s, "TOKEN TERM", X.t, 1.52, 1.7, 0.26, { fontSize: 12, bold: true, color: SLATE, align: "center" });
  txt(s, "WHAT THE GROUP TESTS", X.d, 1.52, 3.7, 0.26, { fontSize: 12, bold: true, color: SLATE });
  const groups = [
    ["A", "MSE", null, "Baseline: the original sketch-feature regression"],
    ["B", "Huber", null, "Does a different error penalty on the features help by itself?"],
    ["C", null, "Teacher KL", "Can the teacher’s next-word distribution replace feature regression?"],
    ["D", "Huber", "Teacher KL", "With the visual anchor kept, what does a soft token signal add?"],
    ["E", "Huber", "Caption CE", "Same Huber anchor as D, but only the word actually written"],
  ];
  groups.forEach(([g, f, t, d], i) => {
    const y = 1.86 + i * 0.7;
    panel(s, X.g, y, RW, 0.62, { name: "Row " + g });
    letterDot(s, g, X.g + 0.12, y + 0.08);
    if (f) node(s, f, X.f + 0.1, y + 0.09, 1.25, 0.44, { kind: "solid", col: GREEN, bold: true, margin: 2 });
    else txt(s, "—", X.f, y + 0.09, 1.45, 0.44, { fontSize: 16, color: SLATE, align: "center", valign: "middle" });
    if (t) node(s, t, X.t + 0.1, y + 0.09, 1.5, 0.44, { kind: t === "Caption CE" ? "solid" : "tint", col: MAGENTA, bold: true, margin: 2 });
    else txt(s, "—", X.t, y + 0.09, 1.7, 0.44, { fontSize: 16, color: SLATE, align: "center", valign: "middle" });
    txt(s, d, X.d, y, 3.65, 0.62, { fontSize: 14, valign: "middle" });
  });
  // D vs E
  panel(s, 4.75, 5.5, RW, 1.2, { fill: { color: WHITE }, line: { color: MAGENTA, width: 1.5 } });
  txt(s, [{ text: "D vs E", options: { fontSize: 18, bold: true, color: MAGENTA, breakLine: true } }, { text: "Everything else is identical", options: { fontSize: 14 } }], 4.95, 5.62, 2.2, 0.95, { valign: "middle" });
  bars(s, 7.3, 6.5, [0.7, 0.45, 0.2], { bw: 0.24, gap: 0.07 });
  txt(s, [{ text: "D: soft target", options: { bold: true, breakLine: true } }, { text: "several plausible words share the probability" }], 8.35, 5.6, 1.75, 1.0, { fontSize: 12, valign: "middle" });
  bars(s, 10.3, 6.5, [0.8, 0.0001, 0.0001], { bw: 0.24, gap: 0.07 });
  txt(s, [{ text: "E: hard target", options: { bold: true, breakLine: true } }, { text: "only the word written in the reference" }], 11.3, 5.6, 1.45, 1.0, { fontSize: 12, valign: "middle" });
  s.addNotes(NOTES.five);
}

// ---------- 6. Evaluation ----------
{
  const s = pres.addSlide(MAIN);
  s.addText("A same-class foil tests whether the caption identifies its own photograph", { placeholder: "title" });
  node(s, [{ text: "One validation", options: { bold: true, breakLine: true } }, { text: "EEG trial", options: { bold: true } }], 0.5, 2.25, 1.75, 0.95, { col: BLUE });
  arrow(s, 2.25, 2.725, 2.6, 2.725, SLATE);
  node(s, [
    { text: "FREE GENERATION", options: { fontSize: 12, bold: true, color: SLATE, breakLine: true } },
    ...captionRuns(16).map((r, i, a) => (i === a.length - 1 ? { text: r.text, options: { ...r.options, breakLine: true } } : r)),
    { text: "illustrative sentence; predicted label in the prompt", options: { fontSize: 12, color: SLATE } },
  ], 2.6, 2.0, 3.1, 1.45, { kind: "outline", col: INK, name: "Generated caption" });
  arrow(s, 5.7, 2.725, 6.05, 2.725, SLATE);
  node(s, [{ text: "CLIP ViT-L/14", options: { bold: true, breakLine: true } }, { text: "frozen scorer", options: { fontSize: 12 } }], 6.05, 2.25, 1.8, 0.95, { kind: "tint", col: GREY });
  arrow(s, 7.85, 2.725, 8.25, 2.725, SLATE);
  panel(s, 8.25, 1.5, 2.15, 2.45);
  panel(s, 10.68, 1.5, 2.15, 2.45);
  mug(s, 8.8, 1.9, 0.9, 1.0, "plain");
  mug(s, 11.25, 1.75, 0.8, 1.15, "striped");
  txt(s, [{ text: "Viewed photo", options: { bold: true, breakLine: true } }, { text: "target" }], 8.25, 3.1, 2.15, 0.6, { fontSize: 14, align: "center" });
  txt(s, [{ text: "Same-class photo", options: { bold: true, breakLine: true } }, { text: "foil" }], 10.68, 3.1, 2.15, 0.6, { fontSize: 14, align: "center" });
  txt(s, "vs", 10.4, 2.55, 0.28, 0.3, { fontSize: 14, bold: true, align: "center", color: SLATE });
  txt(s, "Both photos share the category, so the word “mug” cannot pick the target. Only a distinguishing detail can.", 0.5, 3.65, 7.5, 0.62, { fontSize: 16, bold: true });

  const chips = ["333 validation pictures", "Trials averaged per picture", "Target wins = 1, tie = ½", "Chance level = 50%"];
  chips.forEach((c, i) => node(s, c, 0.5 + i * 3.13, 4.4, 2.94, 0.55, { kind: "solid", col: INK, bold: true, fontSize: 16 }));
  txt(s, "Three numbers on the next two slides. Groups A–E share one clean protocol, Mistral and seed 42.", 0.5, 5.12, 12.33, 0.3, { fontSize: 14, color: SLATE });
  const cards = [
    ["Same-class forced choice", "validation · free generation", BLUE, "Does the generated sentence prefer its own photo to a same-class foil?"],
    ["Classification accuracy", "test · 40-way", ORANGE, "Does the encoder choose the right category for the trial?"],
    ["Caption loss", "validation · teacher-forced", MAGENTA, "Next-word prediction, given the true label and the reference words so far."],
  ];
  cards.forEach(([n, tag, col, d], i) => {
    const x = 0.5 + i * 4.18;
    panel(s, x, 5.5, 3.97, 1.25);
    txt(s, [
      { text: n, options: { fontSize: 14, bold: true, breakLine: true } },
      { text: tag, options: { fontSize: 12, bold: true, color: col, breakLine: true } },
      { text: d, options: { fontSize: 14 } },
    ], x + 0.18, 5.5, 3.62, 1.25, { valign: "middle" });
  });
  s.addNotes(NOTES.eval);
}

// ---------- 7. Table II ----------
{
  const s = pres.addSlide(MAIN);
  s.addText("The best classifier and the lowest caption loss are different models", { placeholder: "title" });
  const hdr = (t, al) => ({ text: t, options: { bold: true, color: SLATE, fontSize: 14, align: al || "left", fill: { color: HEX.lt2 } } });
  const cell = (t, o = {}) => ({ text: t, options: { fontSize: 16, align: o.align || "left", bold: o.bold || false, color: o.color || HEX.dk1, fill: o.fill ? { color: o.fill } : undefined } });
  const data = [
    ["A", "MSE", "54.15", "1.3796"], ["B", "Huber", "52.79", "1.4667"], ["C", "Token KL", "51.89", "1.3285"],
    ["D", "Huber + token KL", "53.95", "1.3681"], ["E", "Huber + caption CE", "55.46", "1.3772"],
  ];
  const rows = [[hdr("Group"), hdr("Additional supervision"), hdr("Test class acc. (%)", "right"), hdr("Val. caption loss", "right")]];
  data.forEach(([g, sup, acc, loss]) => {
    rows.push([
      cell(g, { bold: true }), cell(sup),
      g === "E" ? cell(acc, { align: "right", bold: true, color: "FFFFFF", fill: HEX.accent2 }) : cell(acc, { align: "right", bold: g === "A" }),
      g === "C" ? cell(loss, { align: "right", bold: true, color: "FFFFFF", fill: HEX.accent3 }) : cell(loss, { align: "right" }),
    ]);
  });
  s.addTable(rows, { x: 0.5, y: 1.55, w: 7.1, colW: [0.9, 2.7, 1.75, 1.75], rowH: 0.58, valign: "middle", margin: [0.03, 0.12, 0.03, 0.12], border: { type: "solid", pt: 0.75, color: RULE }, fontFace: THEME.bodyFontFace, objectName: "Table II excerpt" });
  txt(s, "From Table II of our report: clean protocol, Mistral, seed 42. Caption loss is the lowest validation loss during Stage 3 adaptation, computed with the true label and the reference prefix.", 0.5, 5.15, 7.1, 0.5, { fontSize: 12, color: SLATE });

  panel(s, 7.95, 1.55, 4.88, 1.65, { fill: { color: ORANGE, transparency: 90 }, line: { color: ORANGE, width: 1.25 } });
  txt(s, "+1.31 pp", 8.15, 1.62, 4.5, 0.62, { fontSize: 36, bold: true, color: ORANGE, valign: "middle" });
  txt(s, "E vs A on test classification: 1,102 vs 1,076 of 1,987 trials. Classification only has to pick the category.", 8.15, 2.28, 4.5, 0.82, { fontSize: 14 });
  panel(s, 7.95, 3.4, 4.88, 1.65, { fill: { color: MAGENTA, transparency: 90 }, line: { color: MAGENTA, width: 1.25 } });
  txt(s, "1.3285", 8.15, 3.47, 4.5, 0.62, { fontSize: 36, bold: true, color: MAGENTA, valign: "middle" });
  txt(s, "C has the lowest validation caption loss and the lowest test accuracy (51.89%). The loss scores one next word with the reference prefix given.", 8.15, 4.13, 4.5, 0.85, { fontSize: 14 });

  node(s, "Neither number is measured on a sentence the model wrote freely. Next: free generation against a same-class foil.", 0.5, 5.85, 12.33, 0.85, { kind: "solid", col: INK, fontSize: 18, bold: true, name: "Transition" });
  s.addNotes(NOTES.table2);
}

// ---------- 8. Core result ----------
{
  const s = pres.addSlide(MAIN);
  s.addText("All five objectives stay at chance when the foil shares the category", { placeholder: "title" });
  const cx = 2.9, cy = 1.75, cw = 4.2, ch = 4.1, L = { x: 0.03, y: 0.03, w: 0.94, h: 0.8 };
  s.addChart(pres.charts.SCATTER, [
    { name: "Accuracy (%)", values: [50.5, 49.0, 51.1, 48.1, 50.4] },
    { name: "Same-class forced choice (row: A=5 ... E=1)", values: [5, 4, 3, 2, 1] },
  ], {
    x: cx, y: cy, w: cw, h: ch, layout: L, lineSize: 0, lineDataSymbolSize: 12, chartColors: [C.text1],
    valAxisMinVal: 0.5, valAxisMaxVal: 5.5, valAxisHidden: true, valGridLine: { style: "none" },
    catAxisMinVal: 40, catAxisMaxVal: 60, catAxisMajorUnit: 5, catAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 14, catAxisLabelColor: HEX.dk2,
    catGridLine: { color: RULE, size: 0.75 }, showLegend: false,
    altText: "Dot plot with 95% confidence intervals: same-class forced-choice accuracy for groups A to E on 333 validation pictures; all intervals include 50%.",
  });
  const px = cx + cw * L.x, pw = cw * L.w, py = cy + ch * L.y, ph = ch * L.h;
  const labels = ["MSE", "Huber", "Token KL", "Huber + token KL", "Huber + caption CE"];
  const ci = [["50.5", "[46.7, 54.2]"], ["49.0", "[45.3, 52.6]"], ["51.1", "[47.3, 55.0]"], ["48.1", "[44.5, 51.8]"], ["50.4", "[46.8, 54.0]"]];
  txt(s, "GROUP", 0.5, 1.5, 2.3, 0.26, { fontSize: 12, bold: true, color: SLATE });
  txt(s, "chance = 50%", px + pw / 2 - 0.8, 1.5, 1.6, 0.26, { fontSize: 12, bold: true, color: SLATE, align: "center" });
  txt(s, "ACCURACY [95% CI]", 7.2, 1.5, 1.85, 0.26, { fontSize: 12, bold: true, color: SLATE });
  "ABCDE".split("").forEach((g, i) => {
    const rc = py + (ph * (i + 0.5)) / 5;
    letterDot(s, g, 0.5, rc - 0.23);
    txt(s, labels[i], 1.1, rc - 0.3, 1.85, 0.6, { fontSize: 16, valign: "middle" });
    txt(s, [{ text: ci[i][0] + "%  ", options: { fontSize: 16, bold: true } }, { text: ci[i][1], options: { fontSize: 14 } }], 7.2, rc - 0.3, 1.85, 0.6, { valign: "middle" });
  });
  txt(s, "Same-class forced-choice accuracy (%)", cx, cy + ch + 0.0, cw, 0.3, { fontSize: 14, align: "center", color: SLATE });
  txt(s, "333 validation pictures, per-picture averages, paired bootstrap over pictures (10,000 replicates). Mistral, seed 42.", 0.5, 6.3, 8.5, 0.45, { fontSize: 12, color: SLATE });

  panel(s, 9.3, 1.5, 3.53, 1.75);
  txt(s, "PAIRED COMPARISON  E − A", 9.5, 1.62, 3.15, 0.26, { fontSize: 12, bold: true, color: SLATE, charSpacing: 1 });
  txt(s, "−0.1 pp", 9.5, 1.92, 3.15, 0.65, { fontSize: 36, bold: true, valign: "middle" });
  txt(s, "95% CI [−2.5, +2.4]", 9.5, 2.62, 3.15, 0.35, { fontSize: 16 });
  panel(s, 9.3, 3.4, 3.53, 0.7);
  txt(s, "Every interval includes 50%", 9.5, 3.4, 3.15, 0.7, { fontSize: 16, bold: true, valign: "middle" });
  node(s, "In this single-seed experiment, better classification did not come with a reliably detectable gain in telling same-class pictures apart.", 9.3, 4.25, 3.53, 2.0, { kind: "solid", col: INK, fontSize: 16, bold: true, align: "left", margin: 10, name: "Conclusion" });
  txt(s, "Not a claim that EEG lacks image detail.", 9.3, 6.33, 3.53, 0.3, { fontSize: 12, color: SLATE });
  s.addNotes(NOTES.result);
}

// ---------- P. Two real photos of one class ----------
{
  const PAIR = JSON.parse(fs.readFileSync(path.join(MAT_DIR, "pair_coffee_mug.json"), "utf8"));
  const s = pres.addSlide(MAIN);
  s.addText("Two real mug photos, five objectives: every caption says “coffee mug”, none says which one", { placeholder: "title" });
  const colX = [1.15, 7.05], colW = 5.78;
  [PAIR.picture_1, PAIR.picture_2].forEach((p, j) => {
    slot(s, `images/${p.image}.JPEG`, colX[j], 1.5, 2.3, 1.75, "Photo " + (j + 1));
    txt(s, [
      { text: `PHOTO ${j + 1}`, options: { fontSize: 12, bold: true, color: SLATE, breakLine: true } },
      { text: "Reference caption", options: { fontSize: 12, color: SLATE, breakLine: true } },
      { text: q(p.reference), options: { fontSize: 16, bold: true, breakLine: true } },
      { text: `All five encoders predict ${q(PAIR.class)}`, options: { fontSize: 12, color: ORANGE, bold: true } },
    ], colX[j] + 2.45, 1.5, colW - 2.45, 1.75, { valign: "middle" });
  });
  txt(s, "GROUP", 0.5, 3.4, 0.6, 0.24, { fontSize: 12, bold: true, color: SLATE });
  txt(s, "GENERATED CAPTION FROM THE EEG TRIAL OF PHOTO 1", colX[0], 3.4, colW, 0.24, { fontSize: 12, bold: true, color: SLATE });
  txt(s, "GENERATED CAPTION FROM THE EEG TRIAL OF PHOTO 2", colX[1], 3.4, colW, 0.24, { fontSize: 12, bold: true, color: SLATE });
  PAIR.captions.forEach((r, i) => {
    const y = 3.7 + i * 0.56;
    panel(s, 0.5, y, 12.33, 0.5, { name: "Row " + r.group });
    letterDot(s, r.group, 0.56, y + 0.04, 0.42);
    txt(s, q(r.caption_1), colX[0], y, colW - 0.15, 0.5, { fontSize: 14, valign: "middle" });
    txt(s, q(r.caption_2), colX[1], y, colW - 0.15, 0.5, { fontSize: 14, valign: "middle" });
  });
  txt(s, `Validation trials of participant ${PAIR.subject} (pictures ${PAIR.picture_1.image} and ${PAIR.picture_2.image}). Photo 2 is the same-class foil paired with photo 1 in the forced-choice test. Mistral, seed 42.`, 0.5, 6.5, 12.33, 0.26, { fontSize: 12, color: SLATE });
  s.addNotes(NOTES.pair);
}

// ---------- 9. Close ----------
{
  const s = pres.addSlide(MAIN);
  s.addText("Which mug did the participant see? In this setup, the caption still cannot tell us", { placeholder: "title" });
  panel(s, 0.5, 1.5, 3.9, 5.2);
  txt(s, "ILLUSTRATIVE EXAMPLE", 0.75, 1.63, 3.4, 0.26, { fontSize: 12, bold: true, color: SLATE, charSpacing: 2 });
  mug(s, 0.95, 2.3, 1.1, 1.25, "plain");
  mug(s, 2.7, 2.1, 1.0, 1.45, "striped");
  node(s, captionRuns(18), 0.75, 3.9, 3.4, 0.6, { kind: "outline", col: INK, fontSize: 18, name: "Caption" });
  node(s, "The caption names the mug. It does not single out the photograph.", 0.75, 4.8, 3.4, 1.65, { kind: "solid", col: INK, fontSize: 20, bold: true, align: "left", margin: 10, name: "Answer" });

  const finds = [
    [ORANGE, "Reproduction", "Whether a caption names the true object goes with the prompt label: 83.7% when the label was right, 0.4% when it was wrong."],
    [MAGENTA, "Five objectives", "Supervision changed test classification (E 55.46% vs A 54.15%) and next-word loss (C lowest, 1.3285)."],
    [BLUE, "Free generation", "Same-class forced choice stayed at 48.1–51.1% for A–E, with chance at 50% (one seed, validation)."],
  ];
  finds.forEach(([col, h, d], i) => {
    const y = 1.5 + i * 1.12;
    s.addText(String(i + 1), { x: 4.7, y: y + 0.17, w: 0.56, h: 0.56, shape: S.ellipse, isTextBox: true, fill: { color: col }, line: { color: col, width: 0.5 }, color: WHITE, bold: true, fontSize: 18, align: "center", valign: "middle", margin: 0, objectName: nm("Finding number") });
    txt(s, [{ text: h, options: { fontSize: 16, bold: true, color: col, breakLine: true } }, { text: d, options: { fontSize: 14 } }], 5.5, y, 7.33, 0.95, { valign: "middle" });
  });
  panel(s, 4.7, 4.95, 8.13, 1.75, { fill: { color: WHITE }, line: { color: INK, width: 1.5, dashType: "dash" } });
  txt(s, "FUTURE WORK  ·  NOT DONE YET", 4.95, 5.08, 7.6, 0.26, { fontSize: 12, bold: true, color: SLATE, charSpacing: 2 });
  txt(s, "Build stimulus pairs that differ only in color, texture or shape, annotate the attribute words that separate them, and trace where each word is lost: encoder, projector or language model.", 4.95, 5.42, 7.63, 1.2, { fontSize: 18 });
  txt(s, [{ text: REPO_URL, options: { hyperlink: { url: "https://" + REPO_URL, tooltip: "Project repository" } } }], 7.9, 6.93, 4.3, 0.3, { fontSize: 11, color: BLUE, align: "right", valign: "middle", name: "Repository link" });
  s.addNotes(NOTES.close);
}

// =====================================================================
pres.addSection({ title: "Backup" });
const BK = { masterName: "BACKUP", sectionTitle: "Backup" };

// ---------- B1. Contrastive pilot ----------
{
  const s = pres.addSlide(BK);
  s.addText("Backup: a contrastive pilot shifted the embedding slightly, but not the caption", { placeholder: "title" });
  const hdr = (t, al) => ({ text: t, options: { bold: true, color: SLATE, fontSize: 14, align: al || "left", fill: { color: HEX.lt2 } } });
  const cell = (t, o = {}) => ({ text: t, options: { fontSize: 16, align: o.align || "left", bold: o.bold || false, color: HEX.dk1 } });
  const rows = [
    [hdr("Endpoint (validation)"), hdr("R0 (%)", "right"), hdr("R1 (%)", "right"), hdr("R1 − R0, pp [95% CI]", "right")],
    [cell("Within-class sketch win"), cell("49.7", { align: "right" }), cell("50.5", { align: "right" }), cell("+0.79 [+0.03, +1.54]", { align: "right", bold: true })],
    [cell("Full-gallery sketch Top-5"), cell("12.6", { align: "right" }), cell("14.6", { align: "right" }), cell("+2.1 [+1.0, +3.2]", { align: "right" })],
    [cell("Same-class caption choice"), cell("50.7", { align: "right" }), cell("49.7", { align: "right" }), cell("−1.0 [−3.1, +1.1]", { align: "right", bold: true })],
    [cell("Cross-class caption choice"), cell("76.9", { align: "right" }), cell("76.8", { align: "right" }), cell("−0.1 [−1.7, +1.6]", { align: "right" })],
  ];
  s.addTable(rows, { x: 0.5, y: 1.55, w: 12.33, colW: [5.0, 1.6, 1.6, 4.13], rowH: 0.55, valign: "middle", margin: [0.03, 0.12, 0.03, 0.12], border: { type: "solid", pt: 0.75, color: RULE }, fontFace: THEME.bodyFontFace, objectName: "Table III" });
  panel(s, 0.5, 4.6, 6.05, 1.75);
  txt(s, [
    { text: "What R0 and R1 are", options: { fontSize: 16, bold: true, breakLine: true } },
    { text: "Ten-epoch pilot continued from the group A checkpoint. R0 keeps class CE + MSE; R1 adds a global image-contrastive term. Only R0 and R1 generated captions. Exploratory: R1 was selected and evaluated on the same validation images.", options: { fontSize: 16 } },
  ], 0.7, 4.72, 5.65, 1.55);
  panel(s, 6.78, 4.6, 6.05, 1.75);
  txt(s, [
    { text: "Can the scorer see a difference at all?", options: { fontSize: 16, bold: true, breakLine: true } },
    { text: "Same-class forced choice when CLIP scores other captions:", options: { fontSize: 14, breakLine: true } },
    { text: "Target reference caption: 92.2% [89.2, 94.9]", options: { fontSize: 16, breakLine: true } },
    { text: "Foil reference caption: 6.9% [4.2, 9.6]", options: { fontSize: 16, breakLine: true } },
    { text: "Image teacher’s own caption: 56.8% [51.4, 62.2]", options: { fontSize: 16 } },
  ], 6.98, 4.72, 5.65, 1.55);
  s.addNotes(NOTES.b1);
}

// ---------- B2. References and resources ----------
{
  const s = pres.addSlide(BK);
  s.addText("Backup: key references and reproducible resources", { placeholder: "title" });
  const refs = [
    ["[1]", "A. Mishra et al., “Thought2Text: Text generation from EEG signal using large language models (LLMs),” Findings of ACL: NAACL 2025."],
    ["[4]", "Y. Goyal et al., “Making the V in VQA matter,” IEEE CVPR 2017."],
    ["[5]", "C. Spampinato et al., “Deep learning human mind for automated visual classification,” IEEE CVPR 2017."],
    ["[7]", "S. Palazzo et al., “Decoding brain representations by multimodal learning of neural activity and visual features,” IEEE TPAMI 2021."],
    ["[8]", "A. Radford et al., “Learning transferable visual models from natural language supervision,” ICML 2021."],
    ["[15]", "G. Hinton, O. Vinyals and J. Dean, “Distilling the knowledge in a neural network,” arXiv:1503.02531, 2015."],
    ["[16]", "Y. Kim and A. M. Rush, “Sequence-level knowledge distillation,” EMNLP 2016."],
    ["[17]", "P. J. Huber, “Robust estimation of a location parameter,” Ann. Math. Statist., 1964."],
    ["[18]", "R. Li et al., “The perils and pitfalls of block design for EEG classification experiments,” IEEE TPAMI 2021."],
  ];
  txt(s, "REFERENCES (numbering as in the report)", 0.5, 1.5, 7.1, 0.26, { fontSize: 12, bold: true, color: SLATE, charSpacing: 1 });
  refs.forEach(([n, t], i) => {
    const y = 1.88 + i * 0.54;
    txt(s, n, 0.5, y, 0.5, 0.48, { fontSize: 12, bold: true, color: BLUE });
    txt(s, t, 1.0, y, 6.6, 0.48, { fontSize: 12 });
  });
  panel(s, 7.95, 1.5, 4.88, 4.55);
  txt(s, "RESOURCES", 8.15, 1.63, 4.5, 0.26, { fontSize: 12, bold: true, color: SLATE, charSpacing: 1 });
  txt(s, [
    { text: "Project repository", options: { bold: true, breakLine: true } },
    { text: REPO_URL, options: { color: BLUE, hyperlink: { url: "https://" + REPO_URL }, breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "Authors’ code and released predictions [6]", options: { bold: true, breakLine: true } },
    { text: "github.com/abhijitmishra/Thought2Text", options: { color: BLUE, hyperlink: { url: "https://github.com/abhijitmishra/Thought2Text" }, breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "Run scripts", options: { bold: true, breakLine: true } },
    { text: "run_on_node.sh, t2t_kd_run.sh, t2t_ic_run.sh", options: { breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "Result reports by branch", options: { bold: true, breakLine: true } },
    { text: "paper-table1   paper-table2   paper-table3", options: { breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "Weights", options: { bold: true, breakLine: true } },
    { text: "Four author-protocol Stage 2 projectors with checksums are included. Other weights are listed in run manifests on NYU HPC; a public download is unverified." },
  ], 8.15, 1.98, 4.5, 4.6, { fontSize: 14 });
  s.addNotes(NOTES.b2);
}

(async () => {
  await pres.writeFile({ fileName: "raw.pptx" });
  await applyTheme("raw.pptx", THEME);
  console.log("wrote raw.pptx");
})();
