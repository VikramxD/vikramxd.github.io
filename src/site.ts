// All site-wide copy lives here.
export const SITE = {
  title: "vikram",
  author: "vikram",
  tagline: "founding ml engineer at <a href=\"https://dreamflux.ai\">dreamflux</a>, building <a href=\"https://sokii.tv/\">sokii.tv</a>.",
  description:
    "vikram's notes on diffusion models, video generation, inference, and multi-agent systems, written down while learning.",
  intro:
    "i work on characters that remember you, agents that run a story together, and the gpu pipelines underneath them. these are my working notes: the math, the papers, and the outages.",
  // one line, shown next to the record dot on the home page
  now: "npc memory on temporal knowledge graphs",
  github: "VikramxD", // drives the contribution graph on the home page
  links: [
    { label: "github", href: "https://github.com/VikramxD" },
    { label: "x", href: "https://x.com/V_J_S_1" },
    { label: "rss", href: "/rss.xml" },
  ],
  location: "bangalore",
  // build date, shown in the footer as "rendered 2026-12-02"
  rendered: new Date().toISOString().slice(0, 10),
};
