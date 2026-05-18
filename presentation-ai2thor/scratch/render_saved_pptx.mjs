import fs from "node:fs/promises";
import path from "node:path";
import { PresentationFile } from "@oai/artifact-tool";
const pptxPath = path.resolve("output/output.pptx");
const outDir = path.resolve("scratch/pptx-preview");
await fs.mkdir(outDir, { recursive: true });
const bytes = await fs.readFile(pptxPath);
const deck = await PresentationFile.importPptx(bytes);
for (let i = 0; i < deck.slides.items.length; i++) {
  const preview = await deck.export({ slide: deck.slides.items[i], format: "png", scale: 1 });
  const data = new Uint8Array(await preview.arrayBuffer());
  await fs.writeFile(path.join(outDir, `slide-${String(i + 1).padStart(2, "0")}.png`), data);
}
console.log(JSON.stringify({slideCount: deck.slides.items.length, previewDir: outDir}, null, 2));
