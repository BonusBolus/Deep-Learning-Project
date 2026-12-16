import numpy as np
import pandas as pd
import pytest

import scr.generateDataFromSet as generateDataFromSet
from scr.generateDataFromSet import generate_data


@pytest.mark.parametrize("perbuation", [False, True])
def test_generate_data(tmp_path, monkeypatch, perbuation):
    # Writes to tmp_path/data instead of the real data folder
    monkeypatch.setattr(generateDataFromSet, "__file__", str(tmp_path / "scr" / "generateData.py"))
    path = generate_data("test", 1.0, 0.05, "ias15", 0.001, (1.0, 2.0), 3, perbuation)
    assert path.parent == tmp_path / "data" and path.name.startswith("test_")

    data = pd.read_pickle(path)
    assert data.attrs["sim_time_range"] == (1.0, 2.0) and data.attrs["N_sim"] == 3
    assert data.attrs["perbuation"] == perbuation and data.attrs["r_eject"] == generateDataFromSet.r_eject
    assert data.system.nunique() == 3
    assert data.groupby("system").run.nunique().eq(3 if perbuation else 1).all()
    assert ("chaos" in data) == perbuation

    for run in data.trajectory:
        assert np.shape(run.positions) == np.shape(run.velocities) == (len(run.times), len(run.bodies), 2)
        assert np.linalg.norm(run.positions, axis=2).max() <= generateDataFromSet.r_eject
        # ias15 conserves all three
        assert max(*run.energy_error, *run.momentum_error, *run.angular_momentum_error) < 1e-10

    if perbuation:
        for _, system in data.groupby("system"):
            # Recompute the label from the saved final positions
            final = [np.array(run.positions[-1]) for run in system.trajectory]
            expected = max(np.linalg.norm(final[i] - final[j], axis=1).max() for i, j in [(0, 1), (0, 2), (1, 2)])
            np.testing.assert_allclose(system.final_difference, expected)
            assert (system.chaos == (expected > generateDataFromSet.chaos_threshold)).all()

            # Every run starts from its own perbuation
            for start in ([[b.mass for b in run.bodies] for run in system.trajectory],
                          [run.positions[0] for run in system.trajectory],
                          [run.velocities[0] for run in system.trajectory]):
                assert all(len(np.unique(values)) == 3 for values in np.reshape(start, (3, -1)).T)
