"""Run in a fresh process so imports from reference tests cannot mask a dependency."""

import subprocess
import sys


def check_runtime():
    import numpy as np
    import waveforms as wf
    from waveforms import distortion as d
    from waveforms.utils import freeze

    assert not any(hasattr(d, name) for name in
                   ("extractKernel", "zDistortKernel", "phase_curve"))
    amp, tau = [.12, -.04, .08], [50e-9, 200e-9, 1e-6]
    cascade = wf.exp_decay_filter_to_cascade(amp, tau)
    np.testing.assert_allclose(wf.exp_decay_filter_from_cascade(cascade)[0], amp)
    wave = .8 * wf.cos(2 * np.pi * 7e6)
    wave.start, wave.stop = 0., 1e-6
    wave.filters = {t: a for a, t in cascade}
    wave.nonlinear = wf.NonlinearMap.from_samples([-1., 0., 1.], [-.6, 0., .9])
    samples = wave.sample(1e9)
    assert np.isfinite(samples).all()
    chunks = wave.sample(1e9, chunk_size=37)
    np.testing.assert_allclose(np.concatenate(list(chunks)), samples)
    assert wave.sample(1e9, dtype=np.int16).dtype == np.int16
    assert not freeze(samples).flags.writeable
    assert d.stable_filter(cascade, 1e9)
    distorted = d.distort(samples, cascade, 1e9)
    assert np.isfinite(distorted).all()
    np.testing.assert_allclose(d.predistort(distorted, ker=[0., 1., 0.]),
                               distorted, atol=1e-14)
    sos = wf.exp_decay_filter(amp, tau, 1e9, output="sos").astype(complex)
    sos[0, 0] += .01j
    filtered, state = wf.waveform._filter_and_finish(
        samples, sos, None, 1., None, -np.inf, np.inf)
    assert np.isfinite(filtered).all() and np.isfinite(state).all()
    assert "scipy" not in sys.modules


def test_no_scipy_import():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
import runpy

class BlockSciPy:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "scipy":
            raise AssertionError(f"unexpected runtime import of {fullname}")

sys.meta_path.insert(0, BlockSciPy())
runpy.run_path(sys.argv[1])["check_runtime"]()
""", __file__], check=True)
