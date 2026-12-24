# waveforms
[![View build status](https://github.com/feihoo87/waveforms/actions/workflows/workflow.yml/badge.svg)](https://github.com/feihoo87/waveforms/)
[![Coverage Status](https://coveralls.io/repos/github/feihoo87/waveforms/badge.svg?branch=master)](https://coveralls.io/github/feihoo87/waveforms?branch=master)
[![PyPI version](https://badge.fury.io/py/waveforms.svg)](https://pypi.org/project/waveforms/)

Form waveforms used in experiment.

## Installation
We encourage installing waveforms via the pip tool (a python package manager):
```bash
python -m pip install waveforms
```

Waveform generation, nonlinear calibration, filter design and predistortion
run without SciPy. The test suite and comparison benchmarks use SciPy as a
numerical reference. From a source checkout, install the test dependencies
with `python -m pip install -e ".[test]"`.

### Upgrading to 4.0.0

Pass the sampling rate in Hz to every `sample(rate)` or `sample_iq(rate)`
call. Remove assignments to `wave.sample_rate`. Waveforms and stacks now
have fixed attributes. Regenerate any waveforms saved as 3.x pickles.

You can now bind `wave.filters = (amp, tau)` directly for a parallel sum of
exponential tails. The existing `{tau: amp}` mapping still describes a cascade.
See [predistortion](#sample-rate-independent-predistortion) for examples.

### Building from source

To install from the latest source, you need to clone the GitHub repository on your machine.
```bash
git clone https://github.com/feihoo87/waveforms.git
```

Then dependencies and `waveforms` can be installed in this way:
```bash
cd waveforms
python -m pip install numpy
python -m pip install -e .
```

## Usage
```python
import numpy as np
import matplotlib.pyplot as plt

from waveforms import *

pulse = cosPulse(20e-9)

x_wav = zero()
y_wav = zero()

I, Q = mixing(0.5*pulse, freq=-20e6, DRAGScaling=0.2)
x_wav += I
y_wav += Q

I, Q = mixing(pulse >> 1e-6, freq=-20e6, phase=np.pi/2, DRAGScaling=0.2)
x_wav += I
y_wav += Q

I, Q = mixing((0.5 * pulse) >> 2e-6, freq=-20e6, DRAGScaling=0.2)
x_wav += I
y_wav += Q


t = np.linspace(-1e-6, 9e-6, 10001)
plt.plot(t, x_wav(t))
plt.plot(t, y_wav(t))
plt.show()
```

### Unified binary representation

`Waveform` is the common base class for every signal object. `RealWaveform`
and `ComplexWaveform` are concrete waveforms; `WaveVStack` is the common stack
base, with `RealWaveVStack` and `ComplexWaveVStack` as its concrete forms.
The original construction style remains unchanged and automatically selects
the compact C core for common pulses and repeated-pulse stacks:

```python
import waveforms as wf

# The default tick is already the period of 120 GHz (1 / 120e9 seconds).
# To use another global tick, override it before constructing/loading waveforms:
# wf.set_time_resolution(1e-12)

pulse = (wf.gaussian(12e-9) >> 20e-9) * wf.cos(2 * wf.pi * 5e9)
data = pulse.to_bytes()
restored = wf.Waveform.from_bytes(data)

assert isinstance(pulse, wf.Waveform)
stack = wf.WaveVStack([pulse, pulse >> 40e-9])
assert isinstance(stack, wf.RealWaveVStack)
assert isinstance(stack, wf.WaveVStack)
```

The C block format stores signed 64-bit ticks using a process-wide clock. The
default is 120 GHz. A different process-wide time resolution may be selected
before the first waveform is constructed; the same C representation and
evaluator continue to be used. The setting is locked by the first object.

`sample(sample_rate, ...)` and `sample_iq(sample_rate, ...)` require the rate in
Hz on every call. Set `start` and `stop` in seconds on the waveform or stack.

`sample` has integer-grid fast paths for 500 MHz, 1 GHz, 1.2 GHz, 2 GHz,
2.4 GHz, 2.5 GHz, 4 GHz, 6 GHz, 8 GHz, and 10 GHz. Real waveforms can be
quantized directly to signed DAC buffers:

```python
pulse.start = 0
pulse.stop = 100e-9
dac16 = pulse.sample(2_400_000_000, dtype=np.int16, full_scale=1.0)
```

The low-level cores store and evaluate real-valued signals only. Complex signals
are represented in Python as independent real and imaginary channels:

```python
z = (1 + 0.25j) * wf.gaussian(12e-9)
assert isinstance(z, wf.ComplexWaveform)

stack = wf.ComplexWaveVStack([z, z >> 20e-9])
samples = stack(t)  # complex NumPy array
stack.start, stack.stop = -20e-9, 40e-9
i, q = stack.sample_iq(sample_rate=2.4e9)
```

Real waveforms and stacks therefore avoid complex storage and arithmetic for
the common real-valued case. `ComplexWaveform.real` and `.imag` expose the two
real channel waveforms.

### Post-sampling nonlinear calibration

`NonlinearMap` compiles one monotone branch of calibration samples to a compact
native lookup table.  A centered map is useful when a waveform describes a
frequency excursion around an idle point:

```python
frequency = np.array([4.0e9, 4.5e9, 5.0e9, 5.5e9, 6.0e9])
flux = np.array([0.31, 0.22, 0.08, -0.06, -0.16])

frequency_to_flux = wf.NonlinearMap.from_samples(
    frequency,
    flux,
    method="monotone_cubic",  # PCHIP compiled to uniform cubic segments
    reference=5.0e9,          # map(0) == 0 around the idle frequency
    dtype=np.float32,
    extrapolate="error",
)

trajectory.start = 0
trajectory.stop = 200e-9
trajectory.nonlinear = frequency_to_flux
flux_samples = trajectory.sample(sample_rate=2_400_000_000, dtype=np.int16)
```

The sampling order is waveform accumulation, nonlinear mapping, optional SOS
filtering/predistortion, output amplitude limits (`min`/`max`), and finally
integer quantization or floating-point output. This is important for
`WaveVStack`: the map is applied to the accumulated trajectory rather than to
each pulse event independently. `method="linear"` selects the smaller and
fastest two-point interpolation path. Maps serialize independently through
`to_bytes()`/`from_bytes()` using the language-neutral `NLM1` format.

Every waveform and stack has output limits, defaulting to `min=-np.inf` and
`max=np.inf`. A stack ignores its child waveforms' limits and uses only its own:

```python
stack.min = -0.2
stack.max = 0.3
samples = stack.sample(sample_rate=2_400_000_000)
```

Limits apply to whole and chunked sampling, including `out=` buffers and
integer output. Complex signals limit I and Q independently; `sample_iq()`
uses the same final limits. The filter state continues from the unclipped
filtered signal across chunks. DAC `full_scale` controls integer conversion
and saturation separately from these amplitude limits.

### Sample-rate-independent predistortion

Assign `(amp, tau)` directly to a waveform or stack. Use two scalars for one
exponential tail or two equal-length 1D sequences for a parallel sum of tails.
Time constants `tau` are positive and measured in seconds. Reuse the same
waveform and calibration at different rates by passing the rate to `sample`.

```python
import waveforms as wf

pulse = wf.gaussian(12e-9) >> 20e-9
pulse.start, pulse.stop = 0, 200e-9
amp, tau = [0.12, -0.04], [100e-9, 2e-6]
pulse.filters = amp, tau

samples_1g = pulse.sample(sample_rate=1e9)
samples_2g4 = pulse.sample(sample_rate=2.4e9)
single_tail = pulse.sample(1e9, filters=(0.12, 100e-9))
unfiltered = pulse.sample(1e9, filters={})
```

Assignment copies the parameters. Sampling uses the same parallel model as
`exp_decay_filter(amp, tau, sample_rate, inv=True)`. The `filters=` argument to
`sample()` or `sample_iq()` overrides the bound parameters for one call.
Assign `pulse.filters = None` to clear them.

For **cascaded stages**, use a `{tau: amp}` mapping. The default is a
`defaultdict(float)`, so each amplitude can be adjusted in place.

```python
pulse.filters = {100e-9: 0.12}
pulse.filters[2e-6] += -0.04
```

Sampling converts cascades with `exp_decay_filter_from_cascade` before
designing the inverse filter. Both forms use an internal cache of SOS
coefficients keyed by the model, parameters and actual sample rate.
Pickle saves the bound parameters and leaves out the cached coefficients.
The old `(sos, initial)` representation is no longer accepted.

The initial level is the first sample **after nonlinear mapping**, before
output limiting: the system is assumed to have held that level indefinitely
before playback. This stage subtracts that baseline, applies the inverse
filter, restores the baseline, and applies the final limits. Chunked sampling
retains both the initial level and the unclipped filter state across chunks;
complex signals use the first I and Q values independently.

SOS filtering runs in the C core for float64 and complex128 signals.
Real int16/int32 output is quantized in the same stage, without allocating a
full filtered floating-point buffer. Float output can reuse the sampled
buffer. A small fixed scratch buffer keeps filtering and conversion local;
waveform evaluation and nonlinear mapping still precede this stage.
`sample_iq()` still converts the filtered complex result into separate I/Q
output arrays. See [the SOS benchmark](benchmarks/sos_filter.md).

Calling `waveform(t)` applies waveform/event accumulation, the object's
nonlinear mapping, and then its own amplitude limits. It does not apply SOS
filters or DAC quantization. Stacks and complex wrappers use raw child values;
child maps and limits do not affect the parent's processing chain. Thus direct
evaluation and unfiltered floating-point sampling have the same processing
semantics on the same time grid, subject to floating-point rounding. With
`out=` and `accumulate=True`, the processed contribution is added to the
existing buffer without mapping or limiting its previous contents. Sampling
starts from raw values so mapping and limits are each applied only once, with
SOS filtering between them when configured. Maps and limits are metadata
preserved by pickle, not part of the raw WNF4/WNS4 binary blocks.

## Reporting Issues
Please report all issues [on github](https://github.com/feihoo87/waveforms/issues).

## License

[MIT](https://opensource.org/licenses/MIT)
