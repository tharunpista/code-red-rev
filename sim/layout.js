// Dump CODE RED's own seeded layouts, so Isaac uses exactly the web simulation's positions.
require(process.argv[2] + '/web/core/world.js');
const W = globalThis.CR.world;
const out = {};
for (let s = +process.argv[3]; s <= +process.argv[4]; s++) {
  const w = W.makeWorld(s);
  out[s] = { cubes: w.cubes.map((c) => [c.color, c.pos.x, c.pos.z]), bins: w.bins.map((b) => [b.color, b.x, b.z]) };
}
console.log(JSON.stringify({ table: W.TABLE, cube: W.CUBE, bin: W.BIN, layouts: out }));
