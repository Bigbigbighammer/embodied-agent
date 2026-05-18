import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const OUT_DIR = path.join(ROOT, "output");
const SCRATCH_DIR = path.join(ROOT, "scratch");
const PREVIEW_DIR = path.join(SCRATCH_DIR, "preview");
const ASSET_DIR = path.join(SCRATCH_DIR, "assets");

const W = 1280;
const H = 720;

const COLORS = {
  bg: "#1e293b",
  bg2: "#172033",
  primary: "#1e40af",
  primary2: "#2563eb",
  accent: "#f59e0b",
  white: "#f8fafc",
  soft: "#cbd5e1",
  mute: "#94a3b8",
  line: "#334155",
  panel: "#24324a",
  panel2: "#202c42",
};

const FONT = {
  title: "Microsoft YaHei",
  body: "Microsoft YaHei",
  mono: "Aptos Mono",
};

const slides = [
  {
    title: "基于 AI2-THOR 的多模态具身智能 Agent 系统设计与实现",
    subtitle: "视觉感知 + 语言理解 + 自主决策的闭环导航系统",
    people: "组员：李恒辉  孙坤梓",
    image: "kitchen.png",
  },
  {
    kicker: "背景与目标",
    title: "让智能体在 3D 室内环境中完成“看见、理解、行动”",
    image: "livingroom.png",
    left: [
      ["前沿方向", "具身智能要求智能体在 3D 环境中感知、决策并执行动作"],
      ["模型机会", "CLIP、LLM 等多模态模型带来自然语言到行动的桥梁"],
      ["平台选择", "AI2-THOR 部署简单、室内场景丰富、支持物体交互与可视化"],
    ],
    right: [
      ["ObjectNav", "Go to the red chair"],
      ["交互扩展", "Open / Pickup / Toggle"],
      ["核心对比", "纯视觉规则策略 vs 视觉 + 语言 LLM 策略"],
    ],
  },
  {
    kicker: "技术路线",
    title: "模块化闭环：从自然语言指令到动作执行",
    image: "bedroom.png",
    flow: ["自然语言", "任务解析", "RGB 观测", "YOLO 检测", "CLIP 匹配", "距离估计", "策略决策", "动作执行", "循环"],
    tech: [
      ["仿真环境", "AI2-THOR iTHOR"],
      ["目标检测", "YOLOv8"],
      ["语义匹配", "CLIP"],
      ["距离估计", "Depth Anything V2 / 启发式"],
      ["决策策略", "小型 LLM + 规则策略"],
      ["评估指标", "SPL / Success Rate"],
    ],
  },
  {
    kicker: "开发计划",
    title: "四阶段推进，每一阶段都有可运行交付物",
    image: "kitchen.png",
    phases: [
      ["01", "环境基础", "AI2-THOR 搭建 + 手动控制", "场景加载 + 截图"],
      ["02", "感知闭环", "YOLO + 启发式距离 + 规则策略", "自动导航 + Success Rate"],
      ["03", "LLM 决策", "LLM + CLIP + Depth Anything", "对比实验 + 指标"],
      ["04", "收尾完善", "可视化 + 可选交互 + 失败分析", "完整交付物"],
    ],
  },
  {
    kicker: "成果与风险",
    title: "以可运行 Demo、可视化轨迹和指标对比完成验证",
    image: "bathroom.png",
    outcomes: [
      "完整模块化源码 + 可运行 Demo",
      "10+ episode 可视化轨迹视频",
      "规则 vs LLM 性能对比表",
      "至少 3 个失败案例分析",
      "技术报告 + 演示视频",
    ],
    risks: [
      ["YOLO 检测仿真物体效果差", "CLIP 重排序 / 限定常见类别"],
      ["深度模型推理慢", "启发式距离替代"],
      ["LLM 输出不稳定", "动作白名单过滤 + 规则回退"],
      ["导航局部循环", "循环检测 + 碰撞优先转向"],
    ],
  },
];

async function ensureDirs() {
  await fs.mkdir(OUT_DIR, { recursive: true });
  await fs.mkdir(PREVIEW_DIR, { recursive: true });
}

async function readImageBlob(name) {
  const filePath = path.join(ASSET_DIR, name);
  const bytes = await fs.readFile(filePath);
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
}

async function saveBlob(blob, filePath) {
  if (typeof blob.save === "function") {
    await blob.save(filePath);
    return;
  }
  const bytes = new Uint8Array(await blob.arrayBuffer());
  await fs.writeFile(filePath, bytes);
}

function lineConfig(fill = "#00000000", width = 0) {
  return { style: "solid", fill, width };
}

function addShape(slide, geometry, x, y, w, h, fill = "#00000000", line = "#00000000", width = 0) {
  return slide.shapes.add({
    geometry,
    position: { left: x, top: y, width: w, height: h },
    fill,
    line: lineConfig(line, width),
  });
}

function addText(slide, value, x, y, w, h, opts = {}) {
  const box = addShape(slide, "rect", x, y, w, h, opts.fill ?? "#00000000", opts.line ?? "#00000000", opts.lineWidth ?? 0);
  box.text = value;
  box.text.fontSize = opts.size ?? 20;
  box.text.color = opts.color ?? COLORS.white;
  box.text.bold = Boolean(opts.bold);
  box.text.typeface = opts.face ?? FONT.body;
  box.text.alignment = opts.align ?? "left";
  box.text.verticalAlignment = opts.valign ?? "top";
  box.text.insets = opts.insets ?? { left: 0, right: 0, top: 0, bottom: 0 };
  return box;
}

async function addSceneImage(slide, name, x, y, w, h, opacityFill = "#00000080") {
  const img = slide.images.add({
    blob: await readImageBlob(name),
    fit: "cover",
    alt: `AI2-THOR indoor scene: ${name}`,
  });
  img.position = { left: x, top: y, width: w, height: h };
  if (opacityFill) addShape(slide, "rect", x, y, w, h, opacityFill);
  return img;
}

function addHeader(slide, kicker, index) {
  addText(slide, kicker, 72, 42, 360, 24, {
    size: 14,
    color: COLORS.accent,
    bold: true,
    face: FONT.mono,
  });
  addText(slide, `${String(index).padStart(2, "0")} / 05`, 1134, 42, 74, 24, {
    size: 13,
    color: COLORS.mute,
    face: FONT.mono,
    align: "right",
  });
  addShape(slide, "rect", 72, 76, 1136, 1.5, COLORS.line);
}

function addTitle(slide, title, y = 100, w = 880) {
  addText(slide, title, 72, y, w, 92, {
    size: 32,
    color: COLORS.white,
    bold: true,
    face: FONT.title,
  });
}

function addFooter(slide) {
  addText(slide, "Source image: AI2-THOR official scene examples", 72, 674, 520, 20, {
    size: 10,
    color: COLORS.mute,
    face: FONT.body,
  });
}

function addTinyBar(slide, x, y, w, color = COLORS.accent) {
  addShape(slide, "rect", x, y, w, 5, color);
}

async function cover(presentation) {
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  await addSceneImage(slide, slides[0].image, 600, 0, 680, 720, "#0f172ab0");
  addShape(slide, "rect", 0, 0, 660, 720, COLORS.bg);
  addShape(slide, "rect", 0, 0, 1280, 720, "#0f172a20");
  addTinyBar(slide, 80, 112, 90);
  addText(slide, "开题报告", 80, 76, 240, 28, {
    size: 16,
    color: COLORS.accent,
    bold: true,
    face: FONT.mono,
  });
  addText(slide, "基于 AI2-THOR 的多模态\n具身智能 Agent 系统\n设计与实现", 80, 142, 540, 176, {
    size: 35,
    color: COLORS.white,
    bold: true,
    face: FONT.title,
  });
  addText(slide, slides[0].subtitle, 82, 336, 590, 52, {
    size: 21,
    color: COLORS.soft,
    face: FONT.body,
  });
  addShape(slide, "roundRect", 82, 455, 350, 54, "#24324a", COLORS.line, 1);
  addText(slide, slides[0].people, 104, 470, 300, 26, {
    size: 18,
    color: COLORS.white,
    face: FONT.body,
  });
  addText(slide, "AI2-THOR  |  ObjectNav  |  CLIP + LLM", 80, 642, 560, 24, {
    size: 13,
    color: COLORS.mute,
    face: FONT.mono,
  });
}

async function backgroundAndGoals(presentation) {
  const data = slides[1];
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  await addSceneImage(slide, data.image, 860, 96, 300, 420, "#0f172a70");
  addHeader(slide, data.kicker, 2);
  addTitle(slide, data.title, 104, 760);
  addTinyBar(slide, 72, 208, 90);

  addText(slide, "研究背景", 72, 248, 260, 34, { size: 23, bold: true, color: COLORS.white });
  addText(slide, "研究目标", 500, 248, 260, 34, { size: 23, bold: true, color: COLORS.white });

  data.left.forEach(([label, body], i) => {
    const y = 306 + i * 90;
    addText(slide, label, 72, y, 130, 26, { size: 17, color: COLORS.accent, bold: true });
    addText(slide, body, 72, y + 32, 350, 42, { size: 18, color: COLORS.soft });
  });

  data.right.forEach(([label, body], i) => {
    const y = 306 + i * 90;
    addShape(slide, "rect", 500, y + 5, 5, 52, COLORS.accent);
    addText(slide, label, 522, y, 150, 26, { size: 17, color: COLORS.white, bold: true });
    addText(slide, body, 522, y + 31, 280, 40, { size: 18, color: COLORS.soft });
  });
  addFooter(slide);
}

async function architecture(presentation) {
  const data = slides[2];
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  await addSceneImage(slide, data.image, 938, 112, 238, 236, "#0f172a70");
  addHeader(slide, data.kicker, 3);
  addTitle(slide, data.title, 104, 760);
  addTinyBar(slide, 72, 208, 90);

  const startX = 72;
  const y1 = 272;
  const nodeW = 118;
  const gap = 12;
  data.flow.forEach((item, i) => {
    const row = i < 5 ? 0 : 1;
    const col = row === 0 ? i : i - 5;
    const x = startX + col * (nodeW + gap);
    const y = y1 + row * 98;
    const fill = i === 0 || i === data.flow.length - 1 ? COLORS.primary : COLORS.panel;
    addShape(slide, "roundRect", x, y, nodeW, 54, fill, COLORS.line, 1);
    addText(slide, item, x + 10, y + 17, nodeW - 20, 22, {
      size: 15,
      color: COLORS.white,
      bold: true,
      align: "center",
    });
    if (i < data.flow.length - 1 && i !== 4) {
      addText(slide, "→", x + nodeW + 1, y + 15, gap + 10, 24, {
        size: 20,
        color: COLORS.accent,
        align: "center",
      });
    }
  });
  addText(slide, "↓", startX + 4 * (nodeW + gap) + 48, y1 + 62, 30, 28, {
    size: 22,
    color: COLORS.accent,
    align: "center",
  });

  addText(slide, "技术选型", 72, 472, 160, 28, { size: 22, bold: true, color: COLORS.white });
  const tableX = 72;
  const tableY = 512;
  data.tech.forEach(([mod, tech], i) => {
    const y = tableY + i * 23;
    if (i % 2 === 0) addShape(slide, "rect", tableX, y - 2, 640, 23, "#24324a");
    addText(slide, mod, tableX + 14, y + 2, 140, 18, { size: 12.5, color: COLORS.soft, bold: true });
    addText(slide, tech, tableX + 172, y + 2, 430, 18, { size: 12.5, color: COLORS.white });
  });
  addFooter(slide);
}

async function plan(presentation) {
  const data = slides[3];
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  await addSceneImage(slide, data.image, 1000, 124, 160, 160, "#0f172a75");
  addHeader(slide, data.kicker, 4);
  addTitle(slide, data.title, 104, 760);
  addTinyBar(slide, 72, 208, 90);

  addShape(slide, "rect", 148, 354, 800, 4, COLORS.primary2);
  data.phases.forEach(([num, name, content, deliverable], i) => {
    const x = 112 + i * 250;
    addShape(slide, "ellipse", x, 320, 72, 72, i === 2 ? COLORS.accent : COLORS.primary, "#ffffff20", 1);
    addText(slide, num, x + 14, 339, 44, 24, { size: 21, bold: true, color: COLORS.white, align: "center", face: FONT.mono });
    addText(slide, name, x - 28, 424, 128, 28, { size: 21, bold: true, color: COLORS.white, align: "center" });
    addText(slide, content, x - 54, 464, 182, 44, { size: 15, color: COLORS.soft, align: "center" });
    addText(slide, deliverable, x - 54, 530, 182, 42, { size: 15, color: COLORS.accent, bold: true, align: "center" });
  });
  addFooter(slide);
}

async function outcomesAndRisks(presentation) {
  const data = slides[4];
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  await addSceneImage(slide, data.image, 914, 116, 240, 240, "#0f172a70");
  addHeader(slide, data.kicker, 5);
  addTitle(slide, data.title, 104, 780);
  addTinyBar(slide, 72, 208, 90);

  addText(slide, "预期成果", 72, 254, 180, 30, { size: 23, bold: true, color: COLORS.white });
  data.outcomes.forEach((item, i) => {
    const y = 306 + i * 52;
    addShape(slide, "ellipse", 76, y + 5, 18, 18, i === 0 ? COLORS.accent : COLORS.primary2);
    addText(slide, item, 112, y, 396, 30, { size: 18, color: COLORS.soft });
  });

  addText(slide, "风险应对", 560, 254, 180, 30, { size: 23, bold: true, color: COLORS.white });
  data.risks.forEach(([risk, response], i) => {
    const y = 304 + i * 70;
    addShape(slide, "rect", 560, y, 6, 46, i === 1 ? COLORS.accent : COLORS.primary2);
    addText(slide, risk, 580, y - 2, 270, 24, { size: 15, color: COLORS.white, bold: true });
    addText(slide, response, 580, y + 26, 280, 24, { size: 15, color: COLORS.soft });
  });
  addFooter(slide);
}

async function build() {
  await ensureDirs();
  const presentation = Presentation.create({ slideSize: { width: W, height: H } });
  await cover(presentation);
  await backgroundAndGoals(presentation);
  await architecture(presentation);
  await plan(presentation);
  await outcomesAndRisks(presentation);

  for (let i = 0; i < presentation.slides.items.length; i += 1) {
    const slide = presentation.slides.items[i];
    const preview = await presentation.export({ slide, format: "png", scale: 1 });
    await saveBlob(preview, path.join(PREVIEW_DIR, `slide-${String(i + 1).padStart(2, "0")}.png`));
  }

  const pptx = await PresentationFile.exportPptx(presentation);
  const pptxPath = path.join(OUT_DIR, "output.pptx");
  await saveBlob(pptx, pptxPath);
  console.log(JSON.stringify({ pptxPath, previewDir: PREVIEW_DIR, slideCount: presentation.slides.items.length }, null, 2));
}

await build();
