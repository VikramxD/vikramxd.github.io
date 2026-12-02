# vikram's notes

A minimal Astro blog for posting learnings: Markdown/MDX, LaTeX math (KaTeX), syntax highlighting, dark mode, tags, RSS, and a sitemap.

## Write

```bash
npm run new -- "what i learned about kv caches"   # creates a draft in src/content/learnings/
npm run dev                                        # http://localhost:4321, drafts visible
```

Set `draft: false` (or delete the line) to publish. Math: `$inline$` and `$$display$$`.
Use `.mdx` when you want to import components into a post.

Site-wide copy (intro, tagline, "now" list, links) is in `src/site.ts`; the about page is `src/pages/about.astro`. Set and `site` in `astro.config.mjs` (your domain).
The accent (record red) is `--accent` at the top of `src/styles/global.css`; the logo is `src/components/Mark.astro`.

## Deploy (Cloudflare Pages, free)

1. Push this folder to a GitHub repo.
2. Cloudflare dashboard → Workers & Pages → Create → Pages → connect the repo.
3. Build command `npm run build`, output directory `dist`.
4. Add your custom domain under the project's Custom domains tab.

Each push to `main` redeploys. Netlify, Vercel and GitHub Pages work the same way (build `npm run build`, publish `dist`).

## Daily rebuild

The home page timeline shows your GitHub activity, fetched when the site builds.
`.github/workflows/daily-rebuild.yml` triggers a rebuild every day at 06:00 IST:

1. Cloudflare Pages → project → Settings → Builds → Deploy hooks → add one.
2. GitHub repo → Settings → Secrets and variables → Actions → new secret `CF_DEPLOY_HOOK` with that URL.

Run it by hand from the repo's Actions tab ("daily rebuild" → Run workflow).
