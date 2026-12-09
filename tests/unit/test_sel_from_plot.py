"""Tests for the interactive pole selection in SelFromPlot.

The Tk window is mocked by the autouse ``mock_imports`` fixture in conftest.py:
the clicks are sent to the event handlers while ``mainloop`` runs.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from pyoma2.algorithms import SSI
from pyoma2.functions.gen import example_data
from pyoma2.setup import SingleSetup
from pyoma2.support.sel_from_plot import SelFromPlot

Click = tuple[int, float, float]  # mouse button, frequency, model order (or y value)


def _event(button=None, xdata=None, ydata=None, key=None) -> SimpleNamespace:
    """A matplotlib-like event; the data coordinates of a click are numpy floats."""
    if xdata is not None:
        xdata, ydata = np.float64(xdata), np.float64(ydata)
    return SimpleNamespace(button=button, xdata=xdata, ydata=ydata, key=key)


def _click(picker: SelFromPlot, clicks: list[Click]) -> None:
    """Hold SHIFT and click on the picker's plot."""
    picker.on_key_press(_event(key="shift"))
    for button, x, y in clicks:
        if picker.plot == "FDD":
            picker.on_click_FDD(_event(button, x, y))
        else:
            picker.on_click_SSI(_event(button, x, y), picker.plot)
    picker.on_key_release(_event(key="shift"))


def _open(algo: SimpleNamespace, plot: str, clicks: list[Click]) -> SelFromPlot:
    """Open the picker and click while its window is open."""

    class Picker(SelFromPlot):
        def _initialize_gui(self) -> None:
            super()._initialize_gui()
            self.root.mainloop.side_effect = lambda: _click(self, clicks)

    return Picker(algo=algo, freqlim=(0, 8), plot=plot)


def _result(picker: SelFromPlot) -> tuple[list[float], list[int]]:
    sel_freq, orders = picker.result
    return [float(f) for f in sel_freq], [int(o) for o in orders]


def _algo(columns: list[list[float]], **run_params) -> SimpleNamespace:
    """A ran algorithm whose pole array has one column per entry of ``columns``."""
    Fn = np.full((6, len(columns)), np.nan)
    for j, freqs in enumerate(columns):
        Fn[: len(freqs), j] = freqs
    return SimpleNamespace(
        fs=20.0,
        run_params=SimpleNamespace(**run_params),
        result=SimpleNamespace(Fn_poles=Fn, Lab=np.where(np.isnan(Fn), 0, 1)),
    )


# SSI layout: stab_plot draws column j at model order j * step (here step = 2);
# column 0 (order 0) is empty, as in the output of SSI_poles.
SSI_COLUMNS = [
    [],  # order 0
    [6.0],  # order 2
    [6.0],  # order 4
    [1.0, 6.0],  # order 6
    [1.0, 3.0, 6.0],  # order 8
    [1.0, 3.0, 6.0],  # order 10
]


def _ssi_algo(ordmin: int = 0) -> SimpleNamespace:
    return _algo(SSI_COLUMNS, ordmin=ordmin, ordmax=10, step=2)


def _fdd_algo() -> SimpleNamespace:
    freq = np.linspace(0.0, 8.0, 81)
    S_val = np.ones((2, 2, freq.size))
    S_val[0, 0, 10] = 5.0  # peak at 1.0 Hz
    S_val[0, 0, 30] = 3.0  # peak at 3.0 Hz
    return SimpleNamespace(
        fs=20.0,
        run_params=SimpleNamespace(),
        result=SimpleNamespace(freq=freq, S_val=S_val),
    )


def test_each_frequency_keeps_its_order() -> None:
    # pick the higher mode first
    picker = _open(_ssi_algo(), "SSI", [(1, 3.0, 8), (1, 1.0, 10)])

    assert _result(picker) == ([1.0, 3.0], [10, 8])


def test_right_click_removes_the_last_pick() -> None:
    clicks = [(1, 1.0, 10), (1, 6.0, 4), (1, 3.0, 8), (3, 0.0, 0)]
    picker = _open(_ssi_algo(), "SSI", clicks)

    assert _result(picker) == ([1.0, 6.0], [10, 4])


def test_middle_click_removes_the_closest_pick() -> None:
    clicks = [(1, 6.0, 4), (1, 3.0, 8), (1, 1.0, 10), (2, 3.1, 8)]
    picker = _open(_ssi_algo(), "SSI", clicks)

    assert _result(picker) == ([1.0, 6.0], [10, 4])


def test_click_reads_the_plotted_order_when_ordmin_is_set() -> None:
    # order 6 holds a pole at 1.0 Hz; order 2 (column 1) only holds 6.0 Hz
    picker = _open(_ssi_algo(ordmin=4), "SSI", [(1, 1.0, 6)])

    assert _result(picker) == ([1.0], [6])


def test_click_when_ordmin_is_not_a_multiple_of_step() -> None:
    # orders 0 to 4 are below ordmin = 5: the closest order that can be picked is 6
    picker = _open(_ssi_algo(ordmin=5), "SSI", [(1, 1.0, 5)])

    assert _result(picker) == ([1.0], [6])


@pytest.mark.parametrize("ordmin", [0, 2])
def test_click_below_the_first_order_with_poles(ordmin: int) -> None:
    picker = _open(_ssi_algo(ordmin=ordmin), "SSI", [(1, 5.8, 0)])

    assert _result(picker) == ([6.0], [2])


def test_plscf_picker_without_step_parameter() -> None:
    # pLSCF run parameters have no step: one model order per column
    algo = _algo([[], [6.0], [1.0, 6.0], [1.0, 3.0, 6.0]], ordmin=0, ordmax=4)
    picker = _open(algo, "pLSCF", [(1, 3.0, 3), (1, 1.0, 2)])

    assert _result(picker) == ([1.0, 3.0], [2, 3])


def test_fdd_frequency_indices_stay_paired() -> None:
    algo = _fdd_algo()
    picker = _open(algo, "FDD", [(1, 3.0, 0.0), (1, 1.0, 0.0)])

    sel_freq, _ = picker.result
    assert np.allclose(sel_freq, [1.0, 3.0])
    assert np.allclose(algo.result.freq[picker.freq_ind], sel_freq)


def test_fdd_right_click_removes_the_last_pick() -> None:
    algo = _fdd_algo()
    picker = _open(algo, "FDD", [(1, 3.0, 0.0), (1, 1.0, 0.0), (3, 0.0, 0.0)])

    sel_freq, _ = picker.result
    assert np.allclose(sel_freq, [3.0])
    assert np.allclose(algo.result.freq[picker.freq_ind], sel_freq)


def test_mpe_from_plot_extracts_the_clicked_modes(monkeypatch) -> None:
    """SSI.mpe_from_plot hands the picks to SSI_mpe, here with step = 2 and ordmin > 0."""
    data, _, _ = example_data()
    ss = SingleSetup(data, fs=100)
    ssi = SSI(name="SSIdat", method="dat", br=30, ordmin=10, ordmax=50, step=2)
    ss.add_algorithms(ssi)
    ss.run_all()

    # the second mode first, then the first mode at a lower order
    clicks = [(1, 2.59, 16), (1, 0.88, 14)]
    initialize_gui = SelFromPlot._initialize_gui

    def initialize_and_click(picker: SelFromPlot) -> None:
        initialize_gui(picker)
        picker.root.mainloop.side_effect = lambda: _click(picker, clicks)

    monkeypatch.setattr(SelFromPlot, "_initialize_gui", initialize_and_click)
    ss.mpe_from_plot("SSIdat", freqlim=(0, 8))

    assert np.allclose(ssi.result.Fn, [0.89, 2.59], atol=0.02)
    assert list(ssi.result.order_out) == [14, 16]
