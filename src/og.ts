// Social cards: one 1200x630 png per page, drawn at build time.
// Same pieces as the site: dark paper, a dot grid, Silkscreen labels, Geist Mono title, toned ghosts.
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import satori from "satori";
import { Resvg } from "@resvg/resvg-js";
import { toneFor, type Tone } from "./lib";

const require = createRequire(import.meta.url);
const font = (pkg: string, file: string) => readFile(require.resolve(`@fontsource/${pkg}/files/${file}`));

const W = 1200, H = 630;
const C = { bg: "#0f0f0f", fg: "#ecebe8", muted: "#84827e", faint: "#262625", accent: "#a3e635", accent2: "#a594f9" };
const TONE: Record<Tone, string> = { mint: "#7fdc9b", lilac: "#b89bff", peach: "#ffaa7a", sky: "#7cc8f5", butter: "#f5d55e", rose: "#ff92bb" };

// The site's ghost on its 8x10 grid, as an svg data uri.
function ghost(tone: Tone, px: number) {
  const body = ["..XXXX..", ".XXXXXX.", ...Array(7).fill("XXXXXXXX")];
  const rects = body.flatMap((row, y) => [...row].flatMap((c, x) => (c === "X" ? [`<rect x="${x}" y="${y}" width="1" height="1"/>`] : [])));
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 8 10" width="${px * 8}" height="${px * 10}" shape-rendering="crispEdges">
<g fill="${TONE[tone]}">${rects.join("")}<rect x="0" y="9" width="2" height="1"/><rect x="3" y="9" width="2" height="1"/><rect x="6" y="9" width="2" height="1"/></g>
<rect x="2" y="1" width="1" height="1" fill="#fff" opacity="0.85"/>
<g fill="#1b1b1f"><rect x="2" y="3" width="1" height="2"/><rect x="5" y="3" width="1" height="2"/></g>
<g fill="${tone === "rose" || tone === "peach" ? "#e0456c" : "#ff6f91"}" opacity="0.75"><rect x="1" y="5" width="1" height="1"/><rect x="6" y="5" width="1" height="1"/></g>
</svg>`;
  return `data:image/svg+xml;base64,${Buffer.from(svg).toString("base64")}`;
}

function dots() {
  let r = "";
  for (let x = 20; x < W; x += 40) for (let y = 20; y < H; y += 40) r += `<rect x="${x}" y="${y}" width="3" height="3"/>`;
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}"><g fill="${C.faint}">${r}</g></svg>`;
  return `data:image/svg+xml;base64,${Buffer.from(svg).toString("base64")}`;
}

// satori takes a react-like tree; h() keeps it readable without jsx.
type Node = { type: string; props: Record<string, unknown> };
const h = (type: string, style: Record<string, unknown>, ...children: (Node | string)[]): Node => ({
  type,
  props: { style: { display: "flex", ...style }, children: children.length === 1 ? children[0] : children },
});
const img = (src: string, w: number, hgt: number, style: Record<string, unknown> = {}): Node => ({
  type: "img",
  props: { src, width: w, height: hgt, style },
});

export interface Card { title: string; eyebrow?: string; tags?: string[]; date?: string; hero?: Tone }

export async function renderCard({ title, eyebrow, tags = [], date, hero }: Card) {
  const heroTone = hero ?? (tags[0] ? toneFor(tags[0]) : "mint");
  const size = title.length > 48 ? 64 : title.length > 28 ? 76 : 92;
  const tree = h(
    "div",
    { width: W, height: H, background: C.bg, position: "relative", fontFamily: "Geist Mono", color: C.fg },
    img(dots(), W, H, { position: "absolute", left: 0, top: 0 }),
    h("div", { position: "absolute", left: 0, top: 0, width: 12, height: H, background: C.accent }),
    h(
      "div",
      { position: "absolute", left: 0, top: 0, right: 0, bottom: 0, flexDirection: "column", justifyContent: "space-between", padding: "64px 72px 56px 88px" },
      h(
        "div",
        { alignItems: "center", fontFamily: "Silkscreen", fontSize: 28, color: C.muted, letterSpacing: 1 },
        h("div", { width: 14, height: 14, background: C.accent, marginRight: 16 }),
        eyebrow ?? "notes",
      ),
      h("div", { fontSize: size, fontWeight: 500, lineHeight: 1.12, letterSpacing: -1, maxWidth: 820 }, title),
      h(
        "div",
        { alignItems: "center", justifyContent: "space-between", fontFamily: "Silkscreen", fontSize: 24, color: C.muted },
        h(
          "div",
          { alignItems: "center" },
          ...tags.slice(0, 3).map((t) =>
            h("div", { alignItems: "center", marginRight: 28 }, img(ghost(toneFor(t), 3), 24, 30, { marginRight: 10 }), t),
          ),
        ),
        h("div", { color: C.muted }, [date, "vikramxd.github.io"].filter(Boolean).join("  ·  ")),
      ),
    ),
    img(ghost(heroTone, 22), 176, 220, { position: "absolute", right: 72, top: 150 }),
  );
  const svg = await satori(tree as never, {
    width: W,
    height: H,
    fonts: [
      { name: "Geist Mono", data: await font("geist-mono", "geist-mono-latin-500-normal.woff"), weight: 500, style: "normal" },
      { name: "Silkscreen", data: await font("silkscreen", "silkscreen-latin-400-normal.woff"), weight: 400, style: "normal" },
    ],
  });
  return new Resvg(svg, { fitTo: { mode: "width", value: W } }).render().asPng();
}
