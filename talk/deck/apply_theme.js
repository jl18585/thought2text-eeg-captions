// Writes the deck's colour scheme and theme name into the .pptx after pptxgenjs has saved it.
// pptxgenjs can set the two theme fonts but not the theme colours, so shapes that use scheme
// colours (accent1, text2, ...) would otherwise show Office's stock palette.
//
//   const { applyTheme } = require("./apply_theme.js");
//   await applyTheme("deck.pptx", { name, colors: { dk1, lt1, dk2, lt2, accent1..accent6, hlink, folHlink } });
const fs = require("fs");
const JSZip = require("jszip");

const SLOTS = ["dk1", "lt1", "dk2", "lt2", "accent1", "accent2", "accent3", "accent4", "accent5", "accent6", "hlink", "folHlink"];
const xmlEscape = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

async function applyTheme(file, theme) {
  for (const k of SLOTS) {
    if (!/^[0-9A-Fa-f]{6}$/.test(theme.colors[k] || "")) throw new Error(`theme colour ${k} must be a 6-digit hex value`);
  }
  const zip = await JSZip.loadAsync(fs.readFileSync(file), { createFolders: false });
  for (const n of Object.keys(zip.files)) if (zip.files[n].dir) delete zip.files[n]; // no folder entries in the package
  const names = Object.keys(zip.files).filter((n) => /^ppt\/theme\/theme\d+\.xml$/.test(n));
  if (!names.length) throw new Error("no theme part found in " + file);
  const name = xmlEscape(theme.name || "Custom");
  const scheme = `<a:clrScheme name="${name}">` +
    SLOTS.map((k) => `<a:${k}><a:srgbClr val="${theme.colors[k].toUpperCase()}"/></a:${k}>`).join("") + "</a:clrScheme>";
  for (const n of names) {
    let xml = await zip.file(n).async("string");
    if (!/<a:clrScheme[\s\S]*?<\/a:clrScheme>/.test(xml)) throw new Error("no colour scheme in " + n);
    xml = xml.replace(/<a:clrScheme[\s\S]*?<\/a:clrScheme>/, scheme);
    xml = xml.replace(/(<a:theme\b[^>]*\bname=")[^"]*(")/, `$1${name}$2`);
    zip.file(n, xml, { createFolders: false });
  }
  fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

module.exports = { applyTheme };
