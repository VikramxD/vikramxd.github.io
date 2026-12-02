// All site-wide copy lives here.
export const SITE = {
  title: "vikram",
  author: "vikram",
  tagline: "ml engineer. i build ai characters that remember.",
  description:
    "vikram's notes on diffusion models, video generation, inference, and multi-agent systems, written down while learning.",
  intro:
    "founding engineer at dreamflux, building <a href=\"https://sokii.tv/\">sokii.tv</a>, an app for dreaming up worlds and the characters in them. these are my working notes: the math behind the models i ship, papers worth re-deriving, and what broke in production.",
  // one line, shown next to the record dot on the home page
  now: "giving ai characters layered, long-term memory",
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
