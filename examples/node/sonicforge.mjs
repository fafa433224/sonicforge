// Thin Node wrapper around the SonicForge CLI. Requires `sonicforge` on PATH.
import { execFile } from "node:child_process";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);

function parse(stdout, label) {
  try {
    return JSON.parse(stdout);
  } catch (err) {
    throw new Error(`SonicForge ${label}: non-JSON output: ${stdout.slice(0, 200)}`);
  }
}

/** Render one SFX. Returns metadata with `path` and `analysis`. */
export async function sfx({
  name, description, duration, intensity, seed = 0, params,
  out = "sonicforge_sfx.wav", format = "wav", sr = 48000,
} = {}) {
  const args = ["sfx", "--seed", String(seed), "--sr", String(sr),
                "--out", out, "--format", format, "--json"];
  if (name) args.push(name);
  if (description) args.push("--desc", description);
  if (duration != null) args.push("--duration", String(duration));
  if (intensity != null) args.push("--intensity", String(intensity));
  if (params) args.push("--params", JSON.stringify(params));
  const { stdout } = await execFileAsync("sonicforge", args);
  return parse(stdout, "sfx");
}

/** Compose and render a music cue. */
export async function bgm({
  genre = "cinematic_score", mood = "epic", duration = 30,
  tempo, key, scale, energy, density, brightness, structure,
  stemsDir, lufs, seed = 0, out = "sonicforge_bgm.wav",
  format = "wav", sr = 48000,
} = {}) {
  const args = ["bgm", "--genre", genre, "--mood", mood,
                "--duration", String(duration), "--seed", String(seed),
                "--sr", String(sr), "--out", out, "--format", format, "--json"];
  if (tempo != null) args.push("--tempo", String(tempo));
  if (key) args.push("--key", key);
  if (scale) args.push("--scale", scale);
  if (energy != null) args.push("--energy", String(energy));
  if (density != null) args.push("--density", String(density));
  if (brightness != null) args.push("--brightness", String(brightness));
  if (structure) args.push("--structure", structure.join(","));
  if (stemsDir) args.push("--stems", stemsDir);
  if (lufs != null) args.push("--lufs", String(lufs));
  const { stdout } = await execFileAsync("sonicforge", args);
  return parse(stdout, "bgm");
}

/** Render a full recipe from a JSON file. */
export async function render(recipePath, { out = "sonicforge_render.wav",
  stemsDir, format = "wav" } = {}) {
  const args = ["render", recipePath, "--out", out, "--format", format, "--json"];
  if (stemsDir) args.push("--stems", stemsDir);
  const { stdout } = await execFileAsync("sonicforge", args);
  return parse(stdout, "render");
}

export const capabilities = async () => {
  const { stdout } = await execFileAsync("sonicforge", ["capabilities"]);
  return JSON.parse(stdout);
};
