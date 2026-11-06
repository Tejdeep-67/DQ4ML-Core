// Copies the standalone dashboard page (a single HTML file shipped inside the Python package, so the
// CLI's HTML report and the hosted dashboard are literally the same page) to public/dashboard/index.html.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const src = path.resolve(here, "..", "..", "backend", "dq4ml", "quality", "assets", "dashboard.html");
const dst = path.resolve(here, "..", "public", "dashboard", "index.html");
fs.mkdirSync(path.dirname(dst), { recursive: true });
fs.copyFileSync(src, dst);
console.log(`dashboard: ${path.relative(process.cwd(), dst)} (${fs.statSync(dst).size} bytes)`);
