export const SITE = {
  title: "notes",
  author: "your name",
  tagline: "learning in public, one equation at a time",
  description: "things i'm learning, written down.",
  now: [
    "reading papers and re-deriving the math by hand",
    "writing small kernels and breaking them",
    "turning every rabbit hole into a post",
  ],
  links: [
    { label: "github", href: "https://github.com/your-handle" },
    { label: "rss", href: "/rss.xml" },
  ],
  // shown in the footer as v2026.12.02
  version: new Date().toISOString().slice(0, 10).replaceAll("-", "."),
};
