"""Compare two built source trees, alternating their measurement order."""

import argparse
import importlib.util
from pathlib import Path
import statistics
import subprocess
import sys
import timeit

import numpy as np
from scipy.signal import butter


def load_baseline(root):
    spec = importlib.util.spec_from_file_location(
        "previous_waveforms", root / "waveforms" / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def cases(wf, count):
    rate = 2_400_000_000
    stages = {50e-9: .12, 200e-9: -.04, 1e-6: .08}
    values = np.random.default_rng(42).uniform(-1., 1., count)
    kernel = np.hanning(257)
    kernel /= kernel.sum()
    x = np.linspace(-1, 1, 65)
    y = np.tanh(1.7 * x)
    wave = .8 * wf.cos(2 * np.pi * 100e6)
    wave.start, wave.stop, wave.sample_rate = 0., count / rate, rate

    def compile_map():
        return wf.NonlinearMap.from_samples(x, y, table_size=4097)

    def compile_sos():
        wf.waveform._exp_decay_sos.cache_clear()
        return wf.waveform._prepare_filters(stages, rate)

    def complex_sos(sections):
        sos = butter(2 * sections, .25, output="sos").astype(complex)
        sos[0, 0] += .01j
        return lambda: wf.waveform._filter_and_finish(
            values, sos, None, 1., None, -np.inf, np.inf, initial=.03)[0]

    mapping = compile_map()
    low, high = [butter(3, .15)], [butter(8, .25)]
    return {
        "plain": lambda: wave.sample(),
        "map_apply": lambda: mapping(values),
        "warm_sos": lambda: wave.sample(filters=stages),
        "mapped_sos_int16": lambda: wave.sample(
            filters=stages, nonlinear=mapping, dtype=np.int16),
        "chunked": lambda: np.concatenate(list(
            wave.sample(filters=stages, chunk_size=16384))),
        "compile_sos": compile_sos,
        "compile_pchip": compile_map,
        "cascade": lambda: wf.exp_decay_filter_to_cascade(
            [.12, -.04, .08], list(stages)),
        "iir3": lambda: wf.distortion.predistort(values, low),
        "iir8": lambda: wf.distortion.predistort(values, high),
        "complex3": complex_sos(3),
        "complex8": complex_sos(8),
        "fir": lambda: wf.distortion.predistort(values, ker=kernel),
    }


def measure(functions, repeats):
    times = [[], []]
    warm = max(timeit.timeit(f, number=2) / 2 for f in functions)
    loops = max(1, int(.022 / warm))
    for i in range(repeats):
        for j in ((0, 1) if i % 2 == 0 else (1, 0)):
            elapsed = timeit.timeit(functions[j], number=loops)
            times[j].append(1000 * elapsed / loops)
    return [statistics.median(t) for t in times]


def report(name, old, new, error=""):
    print(f"{name:18s} {old:10.5f} {new:10.5f} {new / old - 1:+8.1%}  {error}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--count", type=int, default=262144)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    current = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(current))
    import waveforms as wf

    baseline = args.baseline.resolve()
    old, new = [cases(module, args.count) for module in (load_baseline(baseline), wf)]
    print("case                  old_ms     new_ms   change   max_abs_error")
    imports = [[], []]
    script = ("import time; t=time.perf_counter(); import waveforms; "
              "print(1000*(time.perf_counter()-t))")
    for i in range(args.repeats):
        for j in ((0, 1) if i % 2 == 0 else (1, 0)):
            duration = subprocess.check_output(
                [sys.executable, "-B", "-c", script], cwd=(baseline, current)[j])
            imports[j].append(float(duration))
    report("import", *map(statistics.median, imports))
    for name in old:
        functions = old[name], new[name]
        a, b = [f() for f in functions]
        if name == "compile_pchip":
            a, b = a.to_bytes(), b.to_bytes()
            error = "identical bytes" if a == b else "different bytes"
        else:
            a, b = np.asarray(a), np.asarray(b)
            np.testing.assert_allclose(a, b, rtol=3e-12, atol=2e-12)
            error = f"{np.max(np.abs(a - b)):.3g}"
        report(name, *measure(functions, args.repeats), error)


if __name__ == "__main__":
    main()
