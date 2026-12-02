// usage: npm run new -- "my post title"
import { writeFileSync, existsSync } from "node:fs";

const title = process.argv.slice(2).join(" ").trim();
if (!title) { console.error('usage: npm run new -- "post title"'); process.exit(1); }

const slug = title.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/(^-|-$)/g, "");
const path = `src/content/learnings/${slug}.md`;
if (existsSync(path)) { console.error(`${path} already exists`); process.exit(1); }

const date = new Date().toISOString().slice(0, 10);
writeFileSync(path, `---\ntitle: ${JSON.stringify(title)}\ndate: ${date}\ntags: []\ndraft: true\n---\n\n`);
console.log(`created ${path}`);
