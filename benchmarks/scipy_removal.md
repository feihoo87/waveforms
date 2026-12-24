# Removing SciPy from the runtime

Compared the working tree with the pre-change package at `8de30eb` on
macOS arm64, CPython 3.12.10, NumPy 2.3.1, Cython 3.3.0 and SciPy 1.16.0
for the baseline and reference tests. Times are medians of 15 rounds.
Each round alternates which implementation runs first. Import timings use
fresh interpreters with bytecode writes disabled. Other cases run warm in
one process, with the SOS cache cleared for each coefficient compilation.

To repeat, build the extensions in both checkouts and run from this checkout
with the test dependencies installed.

```sh
python benchmarks/benchmark_scipy_removal.py --baseline /path/to/old/checkout
```

## Elapsed time in milliseconds

| Operation | Before | After | Change |
|---|---:|---:|---:|
| Import waveforms | 457.286 | 54.651 | −88.0% |
| Plain sampling | 0.6679 | 0.6665 | −0.2% |
| Apply cubic calibration | 0.5180 | 0.5207 | +0.5% |
| Sample with cached SOS | 3.3046 | 3.3171 | +0.4% |
| Map, filter and quantize to int16 | 3.9091 | 3.9083 | <0.1% |
| Filtered sampling in chunks of 16,384 | 3.4115 | 3.4078 | −0.1% |
| Compile SOS from three stages | 0.4864 | 0.3549 | −27.0% |
| Compile PCHIP from 65 points to 4,097 nodes | 0.4318 | 0.3575 | −17.2% |
| Convert three exponential terms to cascade | 0.3052 | 0.3124 | +2.4% |
| Direct third-order IIR | 2.5754 | 1.6207 | −37.1% |
| Direct eighth-order IIR | 2.0830 | 1.5429 | −25.9% |
| Complex SOS coefficients, three sections | 3.5107 | 3.4901 | −0.6% |
| Complex SOS coefficients, eight sections | 8.2992 | 6.7254 | −19.0% |
| Centered convolution with 257 taps | 14.9310 | 8.7657 | −41.3% |

The signal cases use 262,144 samples. Sampling uses a 100 MHz cosine at
2.4 GHz. The separate coefficient and cascade conversion rows measure one
call each. Cascade conversion took about 7 microseconds longer. This
conversion is outside the sampling loop. Small timing differences vary
across runs and machines.

## Numerical checks

All timed outputs matched exactly on this host except for the FFT convolution,
whose maximum absolute difference was 1.25 × 10⁻¹⁶. The new convolution uses a
shorter zero-padded input and keeps the original half-kernel crop, including
for even kernels.

A separate comparison covered 960 filter designs with one to twelve terms
and both filter directions. All SOS coefficients matched exactly. The maximum
absolute difference in transfer polynomial coefficients was 6.65 × 10⁻¹⁸.
For some conjugate roots NumPy returned real coefficients where the baseline
retained a tiny imaginary residual. All 120 irregular PCHIP tables matched
byte for byte, and all 24 distortion runs matched across six filter orders
and four sample rates.

The release test suite passed 420 cases, including 60 new cases. A wheel rebuilt
from the source distribution also passed the runtime checks in a separate
environment containing NumPy 2.5.3, click, dill and the ANTLR runtime,
without SciPy. The checks are in [test_without_scipy.py](../tests/test_without_scipy.py)
and [test_scipy_reference.py](../tests/test_scipy_reference.py).
