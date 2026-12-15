// All site-wide copy lives here.
export const SITE = {
  title: "vikram",
  author: "vikram",
  tagline: "founding engineer at <a class=\"with-logo\" href=\"https://sokii.tv/\"><img src=\"/sokii.svg\" alt=\"\" width=\"22\" height=\"22\" />sokii.tv</a>.",
  description:
    "vikram's notes on video and image generation, rl for generative models, inference, and multi-agent systems, written while taking papers to production.",
  intro:
    "sokii is interactive stories where the characters remember you. these are my notes from building it, and from rebuilding video and image generation papers to see what actually holds up.",
  // one line, shown next to the record dot on the home page
  now: "on the side, building nodeship, an engineer for comfyui that other agents call.",
  nowLink: { label: "part 1 is out", href: "/learnings/building-an-autonomous-comfyui-engineer/" },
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
