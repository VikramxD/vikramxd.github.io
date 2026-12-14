import { getCollection, type CollectionEntry } from "astro:content";

export type Post = CollectionEntry<"learnings">;

export async function getPosts() {
  const posts = await getCollection("learnings", (p) => import.meta.env.DEV || !p.data.draft);
  return posts.sort((a, b) => b.data.date.valueOf() - a.data.date.valueOf());
}

export const fmtDate = (d: Date) => d.toISOString().slice(0, 10);

// ~220 wpm, ignoring code blocks, display math, and inline html/svg, so a formula-heavy post isn't overestimated.
export function readingTime(body = "") {
  const prose = body
    .replace(/```[\s\S]*?```/g, "")
    .replace(/\$\$[\s\S]*?\$\$/g, "")
    .replace(/<svg[\s\S]*?<\/svg>/g, "")
    .replace(/<[^>]+>/g, "");
  const words = prose.split(/\s+/).filter(Boolean).length;
  return `${Math.max(1, Math.round(words / 220))} min`;
}

// Ghost colours. A tag always gets the same one, picked from its name.
export const TONES = ["mint", "lilac", "peach", "sky", "butter", "rose"] as const;
export type Tone = (typeof TONES)[number];
export function toneFor(name: string): Tone {
  let h = 7;
  for (const c of name) h = (h * 31 + c.charCodeAt(0)) >>> 0;
  return TONES[h % TONES.length];
}
