// Choreography for the hand-drawn figures. Times are in ms from the moment a figure starts, positions are offsets
// from where the drawing leaves things, so the last frame is always the drawing itself.
export type Key = [ms: number, transform: string, ease?: string, opacity?: number];
type Move =
  | { hop: number; ms: number; to: [number, number]; h: number }
  | { walk: number; ms: number; to: [number, number]; steps: number }
  | { pose: number; as: string; ease?: string };

export const up = "cubic-bezier(0, 0.5, 0.5, 1)", down = "cubic-bezier(0.5, 0, 1, 0.5)";
export const out = "cubic-bezier(0.23, 1, 0.32, 1)", inOut = "cubic-bezier(0.77, 0, 0.175, 1)";

/** One element's whole performance as a single keyframe track. `then` is what it does once the story is over. */
export function track(sel: string, keys: Key[], then = "") {
  const total = Math.max(1, keys.at(-1)![0]), name = "k" + sel.replace(/[^a-z0-9]+/gi, "-");
  keys.forEach(([ms], i) => { if (i && ms < keys[i - 1][0]) throw new Error(`${sel}: key at ${ms}ms is out of order`); });
  const frames = keys.map(([ms, transform, ease, opacity]) =>
    `${((ms / total) * 100).toFixed(3)}%{transform:${transform}${opacity === undefined ? "" : `;opacity:${opacity}`}${ease ? `;animation-timing-function:${ease}` : ""}}`);
  if (keys[0][0] > 0) frames.unshift(frames[0].replace(/^[^{]+/, "0%").replace(/;animation-timing-function:[^}]+/, ""));
  return `@keyframes ${name}{${frames.join("")}}.anim.in ${sel}{animation:${name} ${total}ms linear both${then && `,${then.replace("$", `${total}ms`)}`}}`;
}

/** Moves a worker. Every hop winds up, stretches, lands heavy and settles, and the hat arrives a beat late. */
export function puppet(sel: string, start: [number, number], moves: Move[], { rest = true } = {}) {
  const at = (x: number, y: number) => `translate(${x}px,${y}px)`;
  let [cx, cy] = start;
  const x: Key[] = [[0, at(cx, 0)]], y: Key[] = [[0, at(0, cy)]], body: Key[] = [[0, "none"]], hat: Key[] = [[0, "none"]];
  for (const m of moves) {
    if ("pose" in m) { body.push([m.pose, m.as, m.ease ?? "ease-in-out"]); continue; }
    const [nx, ny] = m.to, dir = Math.sign(nx - cx);
    if ("walk" in m) {
      const t = m.walk, step = m.ms / m.steps;
      x.push([t, at(cx, 0), "cubic-bezier(0.3, 0, 0.35, 1)"], [t + m.ms, at(nx, 0)]);
      y.push([t, at(0, cy), up]);
      body.push([t - 160, "none", "ease-out"], [t, `rotate(${-dir * 6}deg) scale(1.05,0.93)`, "ease-out"]);
      for (let i = 0; i < m.steps; i++) {
        y.push([t + step * (i + 0.5), at(0, cy - 9), down], [t + step * (i + 1), at(0, cy), up]);
        body.push([t + step * (i + 0.5), `rotate(${dir * 6}deg) scale(0.98,1.03)`, "ease-in-out"]);
        if (i < m.steps - 1) body.push([t + step * (i + 1), `rotate(${dir * 3}deg) scale(1.03,0.96)`, "ease-in-out"]);
      }
      const e = t + m.ms;
      body.push([e + 40, `rotate(${dir * 9}deg) scale(1.04,0.95)`, "ease-in-out"], [e + 230, `rotate(${-dir * 3}deg)`, "ease-in-out"], [e + 380, "none"]);
      hat.push([e, "none", "ease-out"], [e + 110, `rotate(${dir * 5}deg)`, "ease-in-out"], [e + 330, `rotate(${-dir * 2}deg)`, "ease-in-out"], [e + 450, "none"]);
    } else {
      const t = m.hop, e = t + m.ms, top = Math.min(cy, ny) - m.h;
      const rise = Math.sqrt(cy - top), fall = Math.sqrt(ny - top), peak = t + (m.ms * rise) / (rise + fall);
      x.push([t, at(cx, 0)], [e, at(nx, 0)]);
      y.push([t, at(0, cy), up], [peak, at(0, top), down], [e, at(0, ny)]);
      body.push([t - 170, "none", "ease-out"], [t - 20, `scale(1.13,0.84) rotate(${-dir * 3}deg)`, "ease-out"], [t + m.ms * 0.3, `scale(0.92,1.11) rotate(${dir * 7}deg)`, "ease-in-out"],
        [e - 30, `scale(0.95,1.07) rotate(${dir * 2}deg)`, "ease-out"], [e + 60, "scale(1.16,0.81)", "ease-in-out"], [e + 190, "scale(0.96,1.05)", "ease-in-out"], [e + 310, "none"]);
      hat.push([t, "none", "ease-out"], [peak, "none"], [e, "translateY(-9px)", down], [e + 110, "translateY(3px)", "ease-out"], [e + 260, "none"]);
    }
    [cx, cy] = [nx, ny];
  }
  return track(sel, x) + track(`${sel} .w-hop`, y) + track(`${sel} .w-body`, body, rest ? "w-idle 2.8s ease-in-out $ infinite" : "") + track(`${sel} .w-hat`, hat);
}

export const stage = (...css: string[]) => `@media (prefers-reduced-motion:no-preference){${css.join("")}}`;
