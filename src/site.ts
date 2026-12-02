// All site-wide copy lives here.
export const SITE = {
  title: "vikram",
  author: "vikram",
  tagline: "ml engineer · bangalore",
  description:
    "vikram's notes on diffusion models, video generation, inference, and multi-agent systems, written down while learning.",
  intro:
    "i'm a founding engineer at dreamflux, where i build ai characters that remember things and the worlds they live in. before that i shipped serverless diffusion and video pipelines at playjump. this is where i write down what i'm learning: derivations, paper notes, and whatever broke in production this week.",
  now: [
    "layered, long-term memory for ai characters",
    "multi-agent worlds with spatial reasoning",
    "making video diffusion cheaper and faster to serve",
    "re-deriving papers until the math actually clicks",
  ],
  github: "VikramxD", // drives the contribution graph on the home page
  links: [
    { label: "github", href: "https://github.com/VikramxD" },
    { label: "x", href: "https://x.com/V_J_S_1" },
    { label: "rss", href: "/rss.xml" },
  ],
  // shown in the footer as v2026.12.02
  version: new Date().toISOString().slice(0, 10).replaceAll("-", "."),
};
