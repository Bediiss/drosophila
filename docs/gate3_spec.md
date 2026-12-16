# Gate 3 spec: art direction and visual polish

Status: spec only (2026-12-16). Gate 3 work starts in a fresh session, with a plan for approval first.
The loop stays the same: measure, diagnose, fix, verify. Gate 3 is a **look-only** gate.

## Guardrails (any violation fails the gate)

1. **Zero gameplay or physics changes.** Nothing under `src/drosophila/world/` changes behaviour, including
   creatures, arena colliders, sim, brain, pacing and server.
   - Proof: the seeded pacing audit and the collision soak give the same numbers as `main` at `97d5e83`.
   - Ideally `git diff main -- src/` is empty. A server-side change is allowed only if it sends extra
     *display-only* fields, and it needs its own justification.
2. **Zero changes to frozen `v1.0.0`.** `git diff v1.0.0` is empty over `src/drosophila/sim/`,
   `src/drosophila/body/`, `configs/`, `load_baseline()` and the M1–M4 tests.
3. **Zero emojis in `web/`.** Icons stay inline SVG.
4. **Zero performance regression:**
   - 60 fps in the headless Chrome bench;
   - exactly one shader-compile batch, at startup (`warmShaders()` must cover every new material and texture);
   - no frame over 100 ms after startup;
   - the Gate 1 frame-delivery metrics in every phase of `scripts/sandbox_phase_driver.py`: send gap p50
     16.7 ± 1 ms, p95 ≤ 20 ms, max ≤ 50 ms;
   - no slowdown of `tick_ms@0.1`.
5. **Lightweight assets only.** Textures are generated procedurally at startup on a canvas. No new image files, CDN
   libraries or post-processing passes beyond the current renderer. Startup texture generation adds ≤ 150 ms,
   measured. The three.js version stays pinned at 0.170.0.

## Starting point (what `web/` already has)

- **Renderer** (`web/app.js:13-16`): `ACESFilmicToneMapping`, sRGB output, PCF soft shadows. The sun shadow map is
  2048² over ±170 mm (`web/scene.js:303-310`).
- **Atmosphere:** a sky gradient shader, a hemisphere light, a sun and a moon `DirectionalLight`, stars, and a
  moon sprite and halo. Linear fog runs 320 to 950 mm; the Gate 2.5 rim is mossy.
- **Materials:** flat `MeshStandardMaterial` colours, plus vertex colours on the ground, rim and rocks. The glowing
  caps have emissive light plus a `PointLight` each. The fly already has red eyes (`0xc0151b`) and translucent
  physical-material wings.
- **HUD:** `web/hud.js` and `web/style.css`.

So tone mapping and red eyes are tuning work, not new features.

## Work items

1. **Procedural textures and materials.** One small `web/textures.js` module builds shared `CanvasTexture`s once:
   an albedo texture, plus a bump or roughness map where it pays.
   - Mossy earth for the ground and rim.
   - Weathered rock grain.
   - Speckled mushroom caps and radial gills.
   - Veined fern fronds.
   - Constraints: at most 512² per map, tiled, and shared between props.
2. **Lighting, tone mapping and atmosphere.**
   - Tune ACES exposure.
   - One palette function for day, dusk and night that drives the sky, the fog colour and the hemisphere light
     together.
   - Warm low-sun rim light at dusk against cool moonlight at night.
   - Richer bioluminescence on the caps: gill glow and a soft ground pool. Do not add `PointLight`s; the light count
     changes shader variants.
   - Cleaner contact shadows: tune the bias and the shadow frustum, plus cheap blob or AO decals under props and
     creatures.
3. **Creature readability and HUD polish.**
   - Fly: a subtle iridescent thorax (`MeshPhysicalMaterial` iridescence or sheen), distinct red compound eyes (a
     facet bump), and a wing glint.
   - Spider and bird: sharper silhouettes through rim or fresnel contrast against fog and sky.
   - HUD: sleeker and less cluttered, so the scene breathes. The same information stays reachable: the GF trace,
     the status line and the controls.

## Visual verification (required in the PR)

- **Committed capture script.** A script such as `scripts/sandbox_shots.py` drives headless Chrome over CDP with a
  throwaway profile. The same seed and DVR times are used before (`main` at `97d5e83`) and after. It captures four
  shots:
  1. day follow-cam;
  2. overview of the clearing;
  3. night bioluminescence;
  4. mid-strike, during bullet-time.

  The images go in `data/runs/` (not committed) and are attached to the PR as before/after pairs.
- **Checks reported in the PR:**
  - `scripts/sandbox_phase_driver.py`, all phases;
  - the headless Chrome bench (fps, compile batches, long frames);
  - `scripts/sandbox_pacing_audit.py` and `scripts/sandbox_collision_soak.py`, unchanged from `main`;
  - `ruff`;
  - full `pytest`;
  - the frozen-path `git diff v1.0.0`;
  - the emoji count in `web/`.

## Out of scope

Gameplay, pacing, predator behaviour, the camera rig logic (apart from visual-only framing), new creatures, audio,
post-processing (bloom or SSAO composers), and pixel-based vision.
