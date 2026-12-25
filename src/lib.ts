import { getCollection, type CollectionEntry } from "astro:content";
import { SITE } from "./site";

export type Post = CollectionEntry<"learnings">;

export async function getPosts() {
  const posts = await getCollection("learnings", (p) => import.meta.env.DEV || !p.data.draft);
  return posts.sort((a, b) => b.data.date.valueOf() - a.data.date.valueOf());
}

export type Project = CollectionEntry<"projects">;

export async function getProjects() {
  return (await getCollection("projects")).sort((a, b) => a.data.order - b.data.order);
}

export const repoUrl = (repo: string) => `https://github.com/${SITE.github}/${repo}`;

// Star counts and last-push years, fetched once per build. Empty if the GitHub API is unreachable or rate-limited.
type RepoStats = Map<string, { stars: number; year: string }>;
let stats: Promise<RepoStats> | undefined;
export const getRepoStats = () => (stats ??= fetchRepoStats());
async function fetchRepoStats(): Promise<RepoStats> {
  try {
    const res = await fetch(`https://api.github.com/users/${SITE.github}/repos?per_page=100`, {
      headers: { Accept: "application/vnd.github+json" },
    });
    if (!res.ok) return new Map();
    const repos: { name: string; stargazers_count: number; pushed_at: string | null }[] = await res.json();
    return new Map(repos.map((r) => [r.name, { stars: r.stargazers_count, year: (r.pushed_at ?? "").slice(0, 4) }]));
  } catch {
    return new Map();
  }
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
