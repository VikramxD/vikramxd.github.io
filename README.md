# vikram's notes

A minimal Astro blog for posting learnings: Markdown/MDX, LaTeX math (KaTeX), syntax highlighting, dark mode, tags, RSS, and a sitemap.

## Write

```bash
npm run new -- "what i learned about kv caches"   # creates a draft in src/content/learnings/
npm run dev                                        # http://localhost:4321, drafts visible
```

Set `draft: false` (or delete the line) to publish. Math: `$inline$` and `$$display$$`.
Use `.mdx` when you want to import components into a post.

Site-wide copy (intro, tagline, "now" list, links) is in `src/site.ts`; the about page is `src/pages/about.astro`. `site` in `astro.config.mjs` is the public URL.
The accent (neon green, with purple as the second color) is `--accent` at the top of `src/styles/global.css`; the logo is `src/components/Mark.astro`.

## Deploy (GitHub Pages)

The site lives at https://vikramxd.github.io. `.github/workflows/deploy.yml` builds and publishes it:

- on every push to `main`,
- every day at 06:00 IST, so the contribution grid and star counts stay fresh,
- by hand from the Actions tab ("deploy" → Run workflow).

Pages must be set to "GitHub Actions" under the repo's Settings → Pages.
