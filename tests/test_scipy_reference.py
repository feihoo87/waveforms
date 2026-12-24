"""Independent numerical references for the SciPy-free runtime."""

import numpy as np
import pytest
from scipy import signal, sparse
from scipy.interpolate import PchipInterpolator
from scipy.optimize import linear_sum_assignment

import waveforms as wf
from waveforms import distortion as d
from waveforms._signal import match_roots
from waveforms.utils import freeze


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("amp,tau", [
    ([], []),
    ([1.], [50e-9]),  # zero at infinity
    ([.12, -.04, .08], [50e-9, 200e-9, 1e-6]),
    ([.4, .6], [1e-6, 10e-6]),
    ([-.7705683210838576, 1.2281917445401525],
     [.16403751431595373e-6, .6086642966036362e-6]),  # conjugate zeros
    ([1.2, -.02, .01, .02], [2e-9, 40e-9, 7e-7, 1e-5]),
])
def test_filter_forms_and_long_stream(amp, tau, inverse):
    args = amp, tau, 7e9, inverse
    z, p, k = wf.exp_decay_filter(*args, output="zpk")
    actual = wf.exp_decay_filter(*args, output="sos")
    reference = signal.zpk2sos(z, p, k)
    np.testing.assert_allclose(actual, reference, atol=1e-15, rtol=1e-15)
    for coeff, expected in zip(wf.exp_decay_filter(*args), signal.zpk2tf(z, p, k)):
        np.testing.assert_allclose(coeff, expected, atol=1e-15, rtol=1e-15)
    values = np.random.default_rng(19).standard_normal(32768)
    np.testing.assert_allclose(signal.sosfilt(actual, values),
                               signal.sosfilt(reference, values),
                               atol=2e-12, rtol=3e-12)


@pytest.mark.parametrize("rate", [5e8, 2.4e9, 7e9])
def test_cascade_sample_against_independent_design(rate):
    stages = {50e-9: .12, 200e-9: -.04, 1e-6: .08}
    w = .25 + .5 * wf.cos(2 * np.pi * 7e6)
    w.start, w.stop, w.sample_rate = 0., 5e-6, rate
    raw = w.sample()
    amp, tau = wf.exp_decay_filter_from_cascade([(a, t) for t, a in stages.items()])
    zpk = wf.exp_decay_filter(amp, tau, rate, inv=True, output="zpk")
    sos = signal.zpk2sos(*zpk)
    # Recreate 3.7's sampling path exactly. Mixing two different builds of
    # the recurrence can accumulate differences for poles near unity.
    reference, _ = wf._waveform.sosfilt_samples(raw.copy(), sos, raw[0])
    np.testing.assert_array_equal(w.sample(filters=stages), reference)
    np.testing.assert_array_equal(w.sample(filters=stages, dtype=np.int16),
                                  wf._waveform.quantize_samples(reference, 16))
    # Independently check the full stream with SciPy's recurrence on both
    # sets of coefficients, including the coefficients used by sample().
    actual_sos = wf.waveform._prepare_filters(stages, rate)
    np.testing.assert_array_equal(actual_sos, sos)
    np.testing.assert_array_equal(signal.sosfilt(actual_sos.copy(), raw - raw[0]),
                                  signal.sosfilt(sos, raw - raw[0]))


def test_rectangular_and_tied_assignments():
    rng = np.random.default_rng(15)
    for n in range(1, 14):
        for m in range(1, n + 1):
            for cost in (rng.random((n, m)), rng.integers(0, 4, (n, m))):
                rows, cols = match_roots(cost)
                assert len(set(rows)) == m
                assert sorted(cols) == list(range(m))
                expected = cost[linear_sum_assignment(cost)].sum()
                assert cost[rows, cols].sum() == pytest.approx(expected, abs=1e-14)


def test_complex_coefficients_and_complex_state():
    rng = np.random.default_rng(172)
    sos = signal.butter(6, .25, output="sos").astype(complex)
    sos[:, [0, 1, 2, 4, 5]] += 1j * rng.normal(size=(3, 5)) * 1e-5
    values = rng.normal(size=8192) + 1j * rng.normal(size=8192)
    initial = values[0]
    zi = (rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))) * .01
    ref, state = signal.sosfilt(sos, values - initial, zi=zi)
    sos.flags.writeable = zi.flags.writeable = False
    actual, final = wf.waveform._filter_and_finish(
        values, sos, None, 1., None, -np.inf, np.inf, zi=zi, initial=initial)
    np.testing.assert_allclose(actual, ref + initial, atol=2e-14, rtol=2e-14)
    np.testing.assert_allclose(final, state, atol=2e-14, rtol=2e-14)


@pytest.mark.parametrize("b,a", [
    ([.4], [1.]),
    ([.8, -.2], [1., -.35]),
    ([.7, -.1, .23], [2., -.3]),
    ([.2, .03j], [1., -.3, .01j, .003]),
    ([.3, -.2, .4, .12], [1.]),
])
@pytest.mark.parametrize("complex_input", [False, True])
def test_predistort_history_and_streaming(b, a, complex_input):
    rng = np.random.default_rng(123)
    values = rng.normal(size=1031)
    if complex_input:
        values = values + 1j * rng.normal(size=len(values))
    filters = [(b, a)]
    b, a = d.combine_filters(filters)
    x, y = np.array([.21, .43]), np.array([-.67])
    # SciPy 1.15 does not divide the initial history by a[0]. Normalize
    # only the reference here, leaving the inputs to predistort unchanged.
    zi = signal.lfiltic(b / a[0], a / a[0], y, x)
    expected, state = signal.lfilter(b, a, values, zi=zi)
    one, mid = d.predistort(values[:77], filters, initial_x=x, initial_y=y,
                            return_zf=True)
    before = mid.copy()
    two, final = d.predistort(values[77:], filters, zi=mid, return_zf=True)
    np.testing.assert_array_equal(mid, before)
    np.testing.assert_allclose(np.r_[one, two], expected, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(final, state, rtol=2e-14, atol=2e-14)


@pytest.mark.parametrize("order", [*range(1, 10), 16])
def test_filter_orders_and_nonzero_state(order):
    rng = np.random.default_rng(229)
    b = rng.uniform(-.2, .2, order + 1)
    a = np.r_[1., rng.uniform(-.03, .03, order)]
    zi = rng.standard_normal(order)
    values = rng.standard_normal(2049)
    expected, state = signal.lfilter(b, a, values, zi=zi)
    actual, final = d.predistort(values, [(b, a)], zi=zi, return_zf=True)
    np.testing.assert_allclose(actual, expected, atol=5e-15, rtol=5e-15)
    np.testing.assert_allclose(final, state, atol=5e-15, rtol=5e-15)


@pytest.mark.parametrize("width", [1, 2, 25, 400])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_centered_kernel_crop(width, dtype):
    rng = np.random.default_rng(5)
    values = rng.normal(size=123).astype(dtype)
    kernel = rng.normal(size=width).astype(dtype)
    if np.iscomplexobj(values):
        kernel += .3j * rng.normal(size=width)
    start = len(values) + width // 2
    ref = signal.fftconvolve(np.pad(values, len(values)), kernel)[start:start+len(values)]
    actual = d.predistort(values, ker=kernel)
    assert actual.dtype == ref.dtype
    tol = 100 * np.finfo(dtype).eps * np.sqrt(width)
    np.testing.assert_allclose(actual, ref, atol=tol, rtol=0)


@pytest.mark.parametrize("y", [[1., -1.], [3., 3., 2., 1., 1.],
                               [-5., -4.9, -2., -2., 2., 9.]])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pchip_irregular_flat_and_two_point_tables(y, dtype):
    x = np.cumsum([.05, .23, .41, .18, .47, 1.1][:len(y)])
    grid = np.linspace(x[0], x[-1], 513)
    ref = PchipInterpolator(grid, PchipInterpolator(x, y)(grid))
    table = wf.NonlinearMap.from_samples(x, y, method="pchip",
                                         table_size=len(grid), dtype=dtype)
    points = np.linspace(x[0], x[-1], 4097)
    tol = 32 * np.finfo(dtype).eps
    np.testing.assert_allclose(table(points), ref(points), rtol=tol, atol=tol)


@pytest.mark.parametrize("fmt", ["csr", "csc", "bsr", "coo"])
def test_freeze_sparse_matrix(fmt):
    matrix = sparse.eye(3, format=fmt)
    assert freeze(matrix) is matrix
    assert not matrix.data.flags.writeable
    for attr in (("row", "col") if fmt == "coo" else ("indices", "indptr")):
        assert not getattr(matrix, attr).flags.writeable
