import pytest

from drosophila.connectome.cache import REPO_ROOT
from drosophila.experiments.baseline import BASELINE_CONFIG, load_baseline
from drosophila.experiments.loom import INDEGREE_TABLE

DATA = (REPO_ROOT / "data/processed/escape_subgraph/nodes.parquet").exists() and (
    REPO_ROOT / INDEGREE_TABLE
).exists()


@pytest.mark.skipif(not DATA, reason="needs the processed subgraph and in-degree table (data/)")
def test_frozen_baseline_builds_with_documented_values():
    b = load_baseline()
    assert b.circuit.params.w_syn == pytest.approx(0.275)
    assert b.encoder.method == "nnls"
    assert (b.encoder.gain_lc4_hz, b.encoder.gain_lplc2_hz) == (15.0, 10.0)
    gf = b.circuit.idx("DNp01")
    assert set(b.v_th_mv) == set(gf)
    assert all(v == pytest.approx(-48.0) for v in b.v_th_mv.values())
    assert b.background.targets == tuple(gf) and b.background.sigma_v_mv == pytest.approx(0.9)
    net = b.circuit.built.net
    psi, dlm = b.circuit.idx("PSI"), b.circuit.idx("DLMn a, b", "DLMn c-f")
    vals = [
        float(net.val[k])
        for i in psi
        for k in range(int(net.crow[i]), int(net.crow[i + 1]))
        if int(net.col[k]) in dlm
    ]
    assert vals and all(v == pytest.approx(300.0) for v in vals)


def test_baseline_config_is_frozen_without_background():
    import yaml

    cfg = yaml.safe_load(BASELINE_CONFIG.read_text(encoding="utf-8"))
    assert cfg["background"] is None
    assert cfg["gf_readout"] == {"dv_th_mv": 4.0, "sigma_mv": 0.9}
