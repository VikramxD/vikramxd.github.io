// All site-wide copy lives here.
export const SITE = {
  title: "vikram",
  author: "vikram",
  tagline: "ml engineer. i build ai characters that remember.",
  description:
    "vikram's notes on diffusion models, video generation, inference, and multi-agent systems, written down while learning.",
  intro:
    "founding ml engineer at dreamflux, where we're building <a href=\"https://sokii.tv/\">sokii.tv</a>. day to day that means characters that remember you, agents that run a story together, and gpu pipelines that turn a script into a hundred episodes a day. these notes are what i learn on the way: the math, the papers, and the outages.",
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
