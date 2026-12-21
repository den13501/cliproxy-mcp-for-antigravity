import { build } from "esbuild";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const outHtmlPath = resolve(here, "../src/cliproxy_mcp/ui/app.html");

const result = await build({
  entryPoints: [resolve(here, "app.ts")],
  bundle: true,
  format: "iife",
  minify: true,
  write: false,
  target: ["es2022"],
});

const jsBundle = result.outputFiles[0].text;
const css = readFileSync(resolve(here, "styles.css"), "utf8");
const template = readFileSync(resolve(here, "template.html"), "utf8");

const finalHtml = template
  .replace("/* __INLINE_CSS__ */", () => css)
  .replace("/* __INLINE_JS__ */", () => jsBundle);

mkdirSync(dirname(outHtmlPath), { recursive: true });
writeFileSync(outHtmlPath, finalHtml, "utf8");

const sizeKb = (Buffer.byteLength(finalHtml, "utf8") / 1024).toFixed(1);
console.log(`Built ${outHtmlPath} (${sizeKb} KiB)`);
