"""Filter design and one-dimensional signal processing for waveform calibration."""

import numpy as np

from ._filters import filter_inplace, sections_inplace


def match_roots(cost):
    """Minimum-cost distinct pole for each finite zero, in cubic time.

    Use a rectangular Hungarian assignment. Each augmentation starts at a
    new zero, follows minimum reduced costs and ends at an unused pole.
    Index zero is a sentinel for the start of the augmenting path.
    """
    poles, zeros = cost.shape
    if zeros > poles or not np.isfinite(cost).all():
        raise ValueError("invalid pole-zero assignment costs")
    rows = cost.T.tolist()
    prices = [0.] * (poles + 1)
    offsets = [0.] * (zeros + 1)
    assigned = [0] * (poles + 1)
    for start in range(1, zeros + 1):
        assigned[0] = start
        distance = [float('inf')] * (poles + 1)
        visited = [False] * (poles + 1)
        previous = [0] * (poles + 1)
        i = 0
        while assigned[i]:
            visited[i] = True
            z = assigned[i]
            row = rows[z - 1]
            best = 0
            for j in range(1, poles + 1):
                if visited[j]:
                    continue
                reduced = row[j - 1] - offsets[z] - prices[j]
                if reduced < distance[j]:
                    distance[j], previous[j] = reduced, i
                if distance[j] < distance[best]:
                    best = j
            if not best:
                raise ValueError("no finite pole-zero assignment")
            delta = distance[best]
            for j in range(poles + 1):
                if visited[j]:
                    offsets[assigned[j]] += delta
                    prices[j] -= delta
                else:
                    distance[j] -= delta
            i = best
        while i:
            assigned[i] = assigned[previous[i]]
            i = previous[i]
    indices = np.flatnonzero(assigned[1:])
    return indices, np.asarray(assigned[1:])[indices] - 1


def zpk_to_tf(z, p, k):
    """Transfer polynomials, including constant numerators or denominators."""
    return np.atleast_1d(k * np.poly(z)), np.atleast_1d(np.poly(p))


def _root_pairs(roots, size):
    """Keep one representative per conjugate pair and pad with real zeros."""
    real = [0.] * (size - len(roots))
    upper, lower = [], []
    tol = 100 * np.finfo(float).eps
    for r in roots.tolist():
        if abs(r.imag) <= tol * abs(r):
            real.append(r.real)
        elif r.imag > 0:
            upper.append(r)
        else:
            lower.append(r.conjugate())

    def key(r):
        return r.real, r.imag

    upper.sort(key=key)
    lower.sort(key=key)
    if len(upper) != len(lower):
        raise ValueError("complex roots must occur in conjugate pairs")
    pairs = []
    for a, b in zip(upper, lower):
        if abs(a - b) > tol * abs(a):
            raise ValueError("complex roots must occur in conjugate pairs")
        pairs.append((a + b) / 2)
    return pairs + sorted(real)


def _take_pair(roots, key):
    first = min(roots, key=key)
    roots.remove(first)
    if first.imag:
        return first, first.conjugate()
    second = min((r for r in roots if not r.imag), key=key)
    roots.remove(second)
    return first, second


def _quadratic(first, second):
    # Use the same polynomial expansion as the transfer function for complex
    # roots. A one-ulp change in the product can move a near-unit pole.
    if first.imag:
        return np.poly([first, second]).real
    return 1., -(first + second), first * second


def zpk_to_sos(z, p, k):
    """Build real digital biquads using nearest pole-zero pairing.

    Padding to even order leaves an even number of real roots on each
    side. Pair poles closest to the unit circle first and place these
    sections last to limit intermediate gain.
    """
    size = 2 * max(1, (max(len(p), len(z)) + 1) // 2)
    poles, zeros = _root_pairs(p, size), _root_pairs(z, size)
    sos = np.empty((size // 2, 6))
    for section in sos[::-1]:
        p1, p2 = _take_pair(poles, lambda r: abs(1 - abs(r)))
        z1, z2 = _take_pair(zeros, lambda r: abs(r - p1))
        section[:3] = _quadratic(z1, z2)
        section[3:] = _quadratic(p1, p2)
    sos[0, :3] *= k
    return sos


def filter_sections(values, sos, zi, initial):
    """SOS path for complex coefficients or extended precision."""
    sos = np.atleast_2d(sos)
    if sos.ndim != 2 or sos.shape[1] != 6 or not np.all(sos[:, 3] == 1):
        raise ValueError("expected (n, 6) second-order sections with a0 = 1")
    dtype = np.result_type(values, sos, initial, zi if zi is not None else np.float32)
    result = np.empty(values.shape, dtype=dtype)
    if initial:
        np.subtract(values, initial, out=result)
    else:
        result[:] = values
    coeff = np.require(sos, dtype=dtype, requirements=["C", "A"])
    shape = (len(sos), 2)
    state = (np.zeros(shape, dtype=dtype) if zi is None
             else np.array(zi, dtype=dtype, order="C", copy=True))
    if state.shape != shape:
        raise ValueError("zi must have shape (n_sections, 2)")
    sections_inplace(result, coeff, state)
    if initial:
        result += initial
    return result, state


def _history(values, initial, size):
    if values is None:
        return np.full(size, initial)
    values = np.asarray(values)[:size]
    if len(values) < size:
        values = np.pad(values, (0, size - len(values)))
    return values


def filter_signal(values, b, a, zi, initial, initial_x, initial_y):
    """Apply a transfer function, accepting either state or newest-first history."""
    if a[0] == 0:
        raise ValueError("a[0] must be nonzero")
    order = max(len(a), len(b)) - 1
    if zi is None and initial_x is None and initial_y is None and initial == 0:
        zi = np.zeros(order, dtype=np.result_type(a, b, np.asarray(initial)))
    elif zi is None:
        x = _history(initial_x, initial, len(b) - 1)
        y = _history(initial_y, initial, len(a) - 1)
        zi = np.zeros(order, dtype=np.result_type(a, b, x, y))
        for coeff, past, sign in ((b, x, 1), (a, y, -1)):
            for j in range(len(past)):
                zi[j] += sign * np.sum(coeff[j + 1:] * past[:len(past) - j])
        zi /= a[0]
    values, zi = np.asarray(values), np.asarray(zi)
    dtype = np.result_type(values, b, a, zi)
    result = np.array(values, dtype=dtype, order="C", copy=True)
    state = np.array(zi, dtype=dtype, order="C", copy=True)
    if not result.ndim or state.shape != result.shape[:-1] + (order,):
        raise ValueError("zi must have one state per filter delay and signal")
    numerator = np.zeros(order + 1, dtype=dtype)
    numerator[:len(b)] = b / a[0]
    if len(a) == 1 and result.ndim == 1 and len(result):
        # FIR transfer functions can use a direct convolution. The tail is
        # the delay state, even when the chunk is shorter than the kernel.
        full = np.convolve(result, numerator)
        full[:order] += state
        return full[:len(result)], full[len(result):].copy()
    denominator = np.zeros(order + 1, dtype=dtype)
    denominator[0] = 1
    denominator[1:len(a)] = a[1:] / a[0]
    if result.ndim == 1:
        filter_inplace(result, numerator, denominator, state)
    else:
        for index in np.ndindex(result.shape[:-1]):
            filter_inplace(result[index], numerator, denominator, state[index])
    return result, state


def centered_convolve(values, kernel):
    """Linear FFT convolution cropped at floor(len(kernel) / 2), even or odd."""
    values, kernel = np.asarray(values), np.asarray(kernel)
    if values.ndim != 1 or kernel.ndim != 1:
        raise ValueError("expected a one-dimensional signal and kernel")
    if not values.size or not kernel.size:
        return np.empty(0)
    # A single zero-padded FFT suffices, without materializing idle samples
    # on both sides of the input. Use a power of two to avoid large primes.
    size = 1 << (len(values) + len(kernel) - 2).bit_length()
    dtype = np.result_type(values, kernel)
    if dtype.kind in 'fc':
        # Cast before the FFT so mixed precision inputs use a common precision.
        values = values.astype(dtype, copy=False)
        kernel = kernel.astype(dtype, copy=False)
    if np.iscomplexobj(values) or np.iscomplexobj(kernel):
        forward, inverse = np.fft.fft, np.fft.ifft
    else:
        forward, inverse = np.fft.rfft, np.fft.irfft
    spectrum = forward(values, size) * forward(kernel, size)
    start = len(kernel) // 2
    result = inverse(spectrum, size)[start:start + len(values)]
    if dtype.kind in 'fc':
        return result.astype(np.result_type(dtype, np.float32), copy=False)
    return result
