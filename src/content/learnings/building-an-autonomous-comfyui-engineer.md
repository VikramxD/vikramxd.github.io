---
title: "building an autonomous comfyui engineer"
date: 2026-12-12
description: "part 0 of a series on nodeship, an engineer for comfyui that other agents call. what it returns today, why i'm building it, and three bugs that taught me what it has to be."
tags: [nodeship, comfyui, agents]
---

an agent asked nodeship for a music bed with seed `9563392`. thirty-two seconds later, this came back:

```json
"status": "succeeded",
"artifacts": [{ "kind": "audio", "mime": "audio/flac",
                "sha256": "87818855c9ab…", "bytes": 14079553 }],
"timings": { "queue": 0.11, "cold_start": 0, "run": 32.36 },
"provenance": { "workflow_hash": "28dfc06f8988…", "seed": 9563392 }
```

nothing in that answer is a guess. the file has a hash, the run has a time, and the workflow that made it has a hash too, so the same call tomorrow can be checked against today's. that's the whole idea of the project, and getting there has taken since january.

the first commit is from 23 january 2026. the main file was called `we_vibin.py`. a month later it got renamed to `nodeship_cli.py`, which is about when i stopped treating this as a weekend thing.

<details class="toc">
<summary>contents</summary>

1. [why i'm building this](#why-im-building-this)
2. [what exists, and what i couldn't find](#what-exists-and-what-i-couldnt-find)
3. [the bet: refusals and facts, never guesses](#the-bet-refusals-and-facts-never-guesses)
4. [three bugs that shaped it](#three-bugs-that-shaped-it)
5. [what's still hard](#whats-still-hard)
6. [what's next](#whats-next)

</details>

## why i'm building this

over the last year and a half i've watched comfyui turn into the place where the craft of generative media actually gets written down. someone who understands samplers, vaes and conditioning builds a graph once, and after that anyone can run it to make a story, a song or a moving character without knowing how any of it works. it democratised creation for people.

agents didn't get that. an agent that can hold a story's continuity and plan a shot list still gets handed a text-to-image endpoint and a prompt box. if agents are going to distil a craft and do it well, they need a tool as powerful as the one people got, and they need it to be safe to use without a human watching every step.

so nodeship is an engineer for comfyui that other agents call over mcp. it changes workflow graphs, runs them on a gpu, checks what came out, and keeps a record that survives a crash. the calling agent decides what to make. nodeship decides whether a change is valid, whether a run worked, and what actually happened.

## what exists, and what i couldn't find

queueing a workflow from an agent is solved. comfy org's own mcp server has 42 tools in beta, validates graphs, reports the failing node with a traceback, and asks before it spends money on paid models.[^comfy-mcp] that's good work, and i'm not rebuilding it.

research has mostly asked whether an agent can *write* a workflow. on comfybench, the best agent got 56% of 200 tasks to execute, and a judge said 32.5% did what was asked. on creative tasks it was 15%.[^comfybench]

my problem started after that. once an agent has a workflow, can it change one input without breaking a wire three nodes away? can it tell a run that worked from a run that merely finished? if the network drops after a job is accepted, does the retry start a second, paid, identical job? i couldn't find a tool that answered those. the security record made it more urgent: in october 2025, a node pack posing as a 4k upscaler shipped an infostealer and got 790 downloads before it was pulled.[^upscaler] every custom node is a stranger's python running next to your keys.

## the bet: refusals and facts, never guesses

an agent never edits workflow json in nodeship. it sends ops, and every batch applies at a known revision or not at all. when an op is wrong, the agent gets a refusal it can act on.

here's an agent trying to wire an image output into a sampler's latent input:

```json
{"op": "connect",
 "source": {"node": "17", "output": "IMAGE"},
 "target": {"node": "10", "input": "latent_image"}}
```

and what comes back:

```json
{"code": "TYPE_MISMATCH",
 "node": {"path": "10", "class": "KSamplerAdvanced"},
 "op_index": 0,
 "allowed": {"values": ["5.out.LATENT", "19.in.images"], "total": 2},
 "applied": false,
 "note": "nothing was applied, and later ops were not checked"}
```

the `allowed` list is the part i care about. it tells the agent what *would* have worked, so the next attempt isn't a guess. it also leaves out `11.out.LATENT`, which is a `LATENT` output and looks valid, because node 10 already feeds node 11 and that wire would close a loop.

the run side follows the same rule. nodeship reports what code can compute: per-node time, peak vram, how many weight bytes crossed from host to gpu, frame counts, durations, whether a video keeps the same face as its source. it never says whether an output is *good*. taste belongs to the agent that asked, and to people.

## three bugs that shaped it

each of these looked fine from the outside. each one would have made an agent confidently wrong.

### 1. "no node 53"

an agent read a graph at revision 0. meanwhile another edit added an upscaler as node 53, moving the graph to revision 1. the agent, still at revision 0, sent an op that touched node 53.

nodeship answered `UNKNOWN_NODE`: no node 53. that's true at revision 0 and false at revision 1, and it's the worst answer to give, because the obvious next move for the agent is to add the node again.

the fix checks the revision before any op. a stale call now refuses with `STALE_REVISION` and the current revision, whatever the ops say. the test sends four batches at the old revision: one touching node 53, one with a bad value, one removing a node that doesn't exist, and one that's valid. all four must come back stale:

```python
assert (refused.value.code, refused.value.refusal.current_revision) == ("STALE_REVISION", 1)
```

### 2. the gpu that said the model was resident

the run observer reports whether a node's weights were already on the card, because that's the difference between a fast repeat run and one that reloads everything.

on a t4 at 2048 px, a run moved 16.9 gb over pci-e, and the observer still said resident. it judged residency by whether the memory pages a node touched were still mapped when the node ended. comfyui's dynamic vram evicts weight pages mid-node and faults them back in, so by the end they were mapped again, and every one of those gigabytes was invisible.

now nodeship hooks the function comfyui uses to copy weights to the card and counts the bytes. a node is resident only if it copied zero. when the hook isn't there, residency is reported as unknown, never true. that rule matters more than the fix: an observer that can't see something should say so.

### 3. the job that ran twice

every submit carries an idempotency key, so a retry gets the original job back instead of starting a new one. job status lived in a fast in-memory board, with postgres behind it.

when the board lost an entry, through a clear or an expiry, a retry with the same key didn't find it and started the job again. a finished, paid job ran a second time. the test that now guards it is short:

```python
rig.board.data.clear()
again = rig.submit(idempotency_key="k")
assert again.json()["job"]["status"] == "succeeded"
assert len(rig.calls.spawned) == 1
```

admission now reads the stored status, and a runner claims its job in postgres too, so a runner started by mistake exits without running. i also wrote the idempotency rules as tla+ models, with deliberately broken configs that have to fail, so the rule is checked in every reachable state and not only in the ones i thought to test. that's part 3.

## what's still hard

the same week, a different bug made the custom-node risk concrete. the runner stopped passing secrets to comfyui through its environment, and the test confirmed exactly that. but comfyui ran as root beside the runner, so a custom node could read the runner's environment from `/proc/1/environ`, database url included. the test checked what it was told to check, and the leak was one directory over. comfyui now runs as its own user, uid 10001, and can only read its inputs. a real sandbox for untrusted nodes still isn't built.

the checks have limits i haven't solved. the lip-sync check has no face detector, so the clip must already frame one face. weight bytes counted at the copy are a lower bound on pci-e traffic, not the full number.

and the engineer itself, one mcp surface over all of this that an agent can hand a whole task to, doesn't exist yet.

## what's next

each part takes one piece apart, with the code and the bugs:

- **part 1, edits that refuse:** the typed graph, revisions, and why `allowed` beats an error message.
- **part 2, runs that prove themselves:** the observer, output probes, and the residency bug in full.
- **part 3, records that survive:** idempotency, the running cap, rollback, and the tla+ models. this one comes first.
- **part 4, the engineer:** when it exists.

if you're building agents that make media, or you've fought comfyui in production, i'd like to hear what broke for you. i'm [@V_J_S_1](https://x.com/V_J_S_1) on x.

[^comfy-mcp]: comfy org, [comfy-mcp](https://github.com/Comfy-Org/comfy-mcp), readme and tool list, 2026.
[^comfybench]: xue et al., [comfybench: benchmarking llm-based agents in comfyui](https://arxiv.org/abs/2409.01392), cvpr 2025.
[^upscaler]: comfy org, [upscaler-4k malicious node pack post-mortem](https://blog.comfy.org/p/upscaler-4k-malicious-node-pack-post), january 2026.
