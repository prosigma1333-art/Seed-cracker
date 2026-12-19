# Nether Bedrock Cracker

Recovers the structure seed (low 48 bits of the world seed) of a Minecraft **Java Edition 1.18+** world from Nether bedrock positions.

- `index.html` – the browser tool (runs fully locally with Web Workers, no server needed)
- `NetherBedrockCracker.java` – the original command-line version (`java NetherBedrockCracker.java crack example_cells.txt`)
- `example_cells.txt` – sample input: one cell per line, `x y z [B|N]` (B = bedrock, N = natural solid non-bedrock)

Use floor y 1–4 and roof y 123–126 (y=4 and y=123 are the most informative). You need roughly 48 bits of information in total; the page shows how many your cells carry.


**Performance:** the browser tool uses a WebAssembly SIMD scan kernel (falls back to plain JS on browsers without SIMD), about 3.5x faster than the pure-JS loop with identical results.

**Thorough mode** (default) scans the whole search space and re-verifies every candidate with an independent forward model; results are ranked and can be copied with one tap.
