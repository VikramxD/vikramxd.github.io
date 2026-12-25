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

const projects = defineCollection({
  loader: glob({ pattern: "**/*.mdx", base: "./src/content/projects" }),
  schema: z.object({
    title: z.string(),
    description: z.string(),
    order: z.number(),
    status: z.string(),
    // repo name on github. leave it out when the code isn't public
    repo: z.string().optional(),
    stack: z.array(z.string()),
    // posts with this tag are listed on the project's page
    tag: z.string().optional(),
  }),
});

export const collections = { learnings, projects };
