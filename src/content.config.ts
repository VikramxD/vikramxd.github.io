import { defineCollection } from "astro:content";
import { glob } from "astro/loaders";
import { z } from "astro/zod";

const learnings = defineCollection({
  loader: glob({ pattern: "**/*.{md,mdx}", base: "./src/content/learnings" }),
  schema: z.object({
    title: z.string(),
    date: z.coerce.date(),
    description: z.string().optional(),
    tags: z.array(z.string()).default([]),
    draft: z.boolean().default(false),
    // shown above the title on the social card, e.g. "nodeship, part 1"
    series: z.string().optional(),
  }),
});

export const collections = { learnings };
