# cython: language_level=3
# distutils: define_macros = CYTHON_CCOMPLEX=0
"""Direct-form II transposed filtering for transfer functions and complex SOS."""

# Use Cython's pair of real scalars for complex arithmetic. On arm64, C99
# complex multiplication rounds differently from the reference recurrence.
cimport cython


ctypedef fused Sample:
    float
    double
    long double
    float complex
    double complex
    long double complex


cdef inline void _filter(Sample* values, Py_ssize_t n, const Sample* b,
                         const Sample* a, Sample* state, Py_ssize_t order) noexcept nogil:
    cdef Py_ssize_t i, j
    # Keep the first delay in a register across the feedback loop.
    cdef Sample x, y, delay = state[0]
    for i in range(n):
        x = values[i]
        y = delay + b[0] * x
        if order == 1:
            delay = b[1] * x - a[1] * y
            values[i] = y
            continue
        delay = state[1] + b[1] * x - a[1] * y
        for j in range(1, order - 1):
            state[j] = state[j + 1] + b[j + 1] * x - a[j + 1] * y
        state[order - 1] = b[order] * x - a[order] * y
        values[i] = y
    state[0] = delay


@cython.boundscheck(False)
@cython.wraparound(False)
def filter_inplace(Sample[::1] values, const Sample[::1] b,
                   const Sample[::1] a, Sample[::1] state):
    """Filter owned buffers with normalized, equally padded coefficients."""
    cdef Py_ssize_t i, order = state.shape[0], n = values.shape[0]
    if b.shape[0] != order + 1 or a.shape[0] != order + 1 or a[0] != 1:
        raise ValueError("invalid filter coefficients or state length")
    if n == 0:
        return
    with nogil:
        if order == 0:
            for i in range(n):
                values[i] = values[i] * b[0]
        # Constant bounds enable loop unrolling for small filters.
        elif order == 1:
            _filter(&values[0], n, &b[0], &a[0], &state[0], 1)
        elif order == 2:
            _filter(&values[0], n, &b[0], &a[0], &state[0], 2)
        elif order == 3:
            _filter(&values[0], n, &b[0], &a[0], &state[0], 3)
        elif order == 4:
            _filter(&values[0], n, &b[0], &a[0], &state[0], 4)
        elif order == 5:
            _filter(&values[0], n, &b[0], &a[0], &state[0], 5)
        elif order == 6:
            _filter(&values[0], n, &b[0], &a[0], &state[0], 6)
        elif order == 7:
            _filter(&values[0], n, &b[0], &a[0], &state[0], 7)
        elif order == 8:
            _filter(&values[0], n, &b[0], &a[0], &state[0], 8)
        else:
            _filter(&values[0], n, &b[0], &a[0], &state[0], order)


@cython.boundscheck(False)
@cython.wraparound(False)
def sections_inplace(Sample[::1] values, const Sample[:, ::1] sos,
                     Sample[:, ::1] state):
    """Run all biquads in one pass, preserving the SOS arithmetic order."""
    cdef Py_ssize_t i, j
    cdef Sample x, y, z0, z1
    cdef const Sample *coeff
    cdef Sample *delay
    if sos.shape[1] != 6 or state.shape[1] != 2 or state.shape[0] != sos.shape[0]:
        raise ValueError("invalid SOS or state shape")
    if not sos.shape[0]:
        return
    with nogil:
        # Retain the first section's state locally across input samples.
        z0, z1 = state[0, 0], state[0, 1]
        for i in range(values.shape[0]):
            x = values[i]
            y = sos[0, 0] * x + z0
            z0 = sos[0, 1] * x - sos[0, 4] * y + z1
            z1 = sos[0, 2] * x - sos[0, 5] * y
            x = y
            for j in range(1, sos.shape[0]):
                coeff = &sos[j, 0]
                delay = &state[j, 0]
                y = coeff[0] * x + delay[0]
                delay[0] = coeff[1] * x - coeff[4] * y + delay[1]
                delay[1] = coeff[2] * x - coeff[5] * y
                x = y
            values[i] = x
        state[0, 0], state[0, 1] = z0, z1
