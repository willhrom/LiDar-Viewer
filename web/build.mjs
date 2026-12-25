// Bundles the window into ../page.py, so that the app stays plain Python to build.
import { build } from "esbuild";
import { readFileSync, writeFileSync } from "node:fs";
import { deflateSync } from "node:zlib";

const js = await build({ entryPoints: ["main.js"], bundle: true, minify: true, write: false,
  format: "iife", target: "chrome110", legalComments: "inline" });
const css = await build({ entryPoints: ["style.css"], bundle: true, minify: true, write: false,
  loader: { ".woff2": "dataurl" } });
const icon = "data:image/png;base64," + readFileSync("icon.png").toString("base64");
const html = readFileSync("index.html", "utf8")
  .replace("/*icon*/", () => icon)
  .replace("/*css*/", () => css.outputFiles[0].text)
  .replace("/*js*/", () => js.outputFiles[0].text.replaceAll("</script", "<\\/script"));
const packed = deflateSync(Buffer.from(html), { level: 9 }).toString("base64");
writeFileSync("../page.py", `"""The app's window, packed by web/build.mjs. Edit the files in web/ instead."""
import base64
import zlib

DATA = (
${packed.match(/.{1,96}/g).map(line => `    "${line}"`).join("\n")}
)


def html():
    return zlib.decompress(base64.b64decode(DATA)).decode("utf-8")
`);
console.log(`page.py: ${(packed.length / 1024).toFixed(0)} KB`);
