"""Launch the sandbox.

uv run --group world python -m drosophila.world [--port 8765] [--no-browser]
"""

from __future__ import annotations

import argparse
import asyncio
import threading
import time
import webbrowser


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    import warnings

    warnings.filterwarnings("ignore", category=UserWarning, module="drosophila.sim.network")
    print("loading the frozen v1.0.0 brain (1,099 neurons) ...", flush=True)
    from drosophila.experiments.baseline import load_baseline
    from drosophila.world.brain_rt import RealtimeBrain
    from drosophila.world.server import Runner, serve
    from drosophila.world.sim import World

    t0 = time.perf_counter()
    brain = RealtimeBrain(load_baseline(), seed=a.seed)
    brain.tick([0.0] * 10)  # compile the numba kernels
    world = World(brain, seed=a.seed)
    runner = Runner(world)
    threading.Thread(target=runner.loop, daemon=True).start()
    url = f"http://{a.host}:{a.port}/"
    print(f"ready in {time.perf_counter() - t0:.1f} s -> {url}  (Ctrl+C to stop)", flush=True)

    def ready():
        if not a.no_browser:
            webbrowser.open(url)

    try:
        asyncio.run(serve(runner, a.host, a.port, on_ready=ready))
    except KeyboardInterrupt:
        pass
    finally:
        runner.running = False


if __name__ == "__main__":
    main()
