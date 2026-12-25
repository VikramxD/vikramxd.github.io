// /og/<post id>.png for each post, /og/projects/<id>.png for each project, plus /og/site.png for every other page.
import type { APIRoute, GetStaticPaths } from "astro";
import { getPosts, getProjects, fmtDate } from "../../lib";
import { renderCard, type Card } from "../../og";

const site: Card = { title: "notes on generative media, agents, and taking papers to production", eyebrow: "vikram", tags: ["diffusion", "agents", "ml"], hero: "mint" };

export const getStaticPaths = (async () => {
  const cards: [slug: string, card: Card][] = [
    ["site", site],
    ...(await getPosts()).map(({ id, data }): [string, Card] => [id, { title: data.title, eyebrow: data.series ?? "notes", tags: data.tags, date: fmtDate(data.date) }]),
    ...(await getProjects()).map(({ id, data }): [string, Card] => [`projects/${id}`, { title: data.title, eyebrow: "project", tags: data.stack }]),
  ];
  return cards.map(([slug, card]) => ({ params: { slug }, props: { card } }));
}) satisfies GetStaticPaths;

export const GET: APIRoute<{ card: Card }> = async ({ props: { card } }) =>
  new Response(await renderCard(card), { headers: { "Content-Type": "image/png" } });
