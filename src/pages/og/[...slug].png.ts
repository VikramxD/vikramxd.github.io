// /og/<post id>.png for each post, plus /og/site.png for every other page.
import type { APIRoute, GetStaticPaths } from "astro";
import { getPosts, fmtDate, type Post } from "../../lib";
import { renderCard } from "../../og";

export const getStaticPaths = (async () => {
  const posts = await getPosts();
  return [
    { params: { slug: "site" }, props: { post: undefined } },
    ...posts.map((post) => ({ params: { slug: post.id }, props: { post } })),
  ];
}) satisfies GetStaticPaths;

export const GET: APIRoute<{ post?: Post }> = async ({ props: { post } }) => {
  const png = post
    ? await renderCard({ title: post.data.title, eyebrow: post.data.series ?? "notes", tags: post.data.tags, date: fmtDate(post.data.date) })
    : await renderCard({ title: "notes on generative media, agents, and taking papers to production", eyebrow: "vikram", tags: ["diffusion", "agents", "ml"], hero: "mint" });
  return new Response(png, { headers: { "Content-Type": "image/png" } });
};
