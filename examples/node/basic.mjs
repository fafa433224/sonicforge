import { sfx, bgm } from "./sonicforge.mjs";

const hit = await sfx({ name: "impact", duration: 0.8, seed: 42, out: "node_hit.wav" });
console.log("sfx", hit.analysis.lufs, "LUFS", hit.path);

const cue = await bgm({
  genre: "lofi_hiphop", mood: "chill", duration: 20, tempo: 76,
  seed: 7, out: "node_cue.wav", stemsDir: "node_stems",
});
console.log("bgm", cue.score.title, cue.score.tracks);
