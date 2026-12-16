"""SSI_MS with step > 1: each pole column holds the model order it is drawn at."""

from __future__ import annotations

import numpy as np
import pytest

from pyoma2.algorithms import SSI_MS
from pyoma2.functions.gen import example_data
from pyoma2.setup import MultiSetup_PreGER

# br * number of reference sensors = 20 * 2 = 40, the highest order SSI_MS allows here
ORDMAX = 40


@pytest.fixture(scope="module")
def datasets() -> list[np.ndarray]:
    """Two setups of the 5-storey example, sharing the two top-floor sensors."""
    data, _, _ = example_data()
    return [data[:, [3, 4, 0]], data[:, [3, 4, 1, 2]]]


def _poles(datasets: list[np.ndarray], step: int) -> np.ndarray:
    msp = MultiSetup_PreGER(fs=100, ref_ind=[[0, 1], [0, 1]], datasets=datasets)
    alg = SSI_MS(name="ssi_ms", method="cov", br=20, ordmax=ORDMAX, step=step)
    msp.add_algorithms(alg)
    msp.run_all()
    return alg.result.Fn_poles


@pytest.fixture(scope="module")
def every_order(datasets: list[np.ndarray]) -> np.ndarray:
    """Poles of the run with step = 1: column j holds model order j."""
    return _poles(datasets, step=1)


@pytest.mark.parametrize("step", [2, 4])
def test_each_column_holds_the_poles_of_its_order(
    datasets: list[np.ndarray], every_order: np.ndarray, step: int
) -> None:
    stepped = _poles(datasets, step=step)

    # stab_plot draws column j at model order j * step
    assert stepped.shape[1] == ORDMAX // step + 1
    for j in range(stepped.shape[1]):
        np.testing.assert_allclose(
            stepped[:, j],
            every_order[:, j * step],
            rtol=1e-12,
            atol=0,
            err_msg=f"column {j}",
        )
