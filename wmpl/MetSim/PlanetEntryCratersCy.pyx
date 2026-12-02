# Compute the powers of doubles with pow() of C, without the check of Python for a complex result
# cython: cpow=True
""" The merging of overlapping craters (PlanetEntryClusters.mergeCraters) in C. """

import numpy as np

cimport cython
cimport numpy as np
from libc.math cimport hypot, pow, INFINITY



cdef inline double overlapRatio(double* x, double* y, double* diam, Py_ssize_t i, Py_ssize_t j) noexcept nogil:
    """ Distance of two craters over the distance at which they merge, 0.75 max(R1, R2) + 0.25 (R1 + R2), or infinity
    if they do not overlap (a ratio of 1 or more). Every product has its own statement, so that the compiler does not
    fuse it with a sum (the results are then the same on every platform). """

    cdef double r1 = diam[i]/2
    cdef double r2 = diam[j]/2
    cdef double large = r1 if r1 > r2 else r2
    cdef double a = 0.75*large
    cdef double b = 0.25*(r1 + r2)
    cdef double limit = a + b
    cdef double dx = x[i] - x[j]
    cdef double dy = y[i] - y[j]
    cdef double ratio

    # Far pairs are left out before the square root (with a margin for the rounding)
    if dx*dx + dy*dy > 1.000001*limit*limit:
        return INFINITY

    ratio = hypot(dx, dy)/limit

    return ratio if ratio < 1 else INFINITY


cdef void closestPartner(double* x, double* y, double* diam, Py_ssize_t* following, Py_ssize_t k, double* closest,
    Py_ssize_t* partner) noexcept nogil:
    """ The closest crater of larger index that overlaps crater k (the first of those equally close). """

    cdef double ratio
    cdef Py_ssize_t m = following[k]

    closest[k] = INFINITY
    partner[k] = -1
    while m >= 0:
        ratio = overlapRatio(x, y, diam, k, m)
        if ratio < closest[k]:
            closest[k] = ratio
            partner[k] = m
        m = following[m]


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def mergeOverlapping(x_in, y_in, diam_in):
    """ Merge overlapping craters, the closest pair first (see PlanetEntryClusters.mergeCraters). Every crater keeps
    its closest overlapping crater of larger index, and after each merge only those that the merge changes are found
    again, so the work grows as the square of the number of craters instead of its cube.

    Arguments:
        x_in, y_in: [array_like] Centres (m).
        diam_in: [array_like] Diameters (m).

    Return:
        (x, y, diam, index): [tuple of ndarrays] The craters left and the place of each in the input.

    """

    x_arr = np.array(x_in, dtype=np.float64, order='C').ravel()
    y_arr = np.array(y_in, dtype=np.float64, order='C').ravel()
    diam_arr = np.array(diam_in, dtype=np.float64, order='C').ravel()
    cdef Py_ssize_t n = len(diam_arr)
    if (len(x_arr) != n) or (len(y_arr) != n):
        raise ValueError("The coordinates and the diameters of the craters have different lengths")
    if n < 2:
        return x_arr, y_arr, diam_arr, np.arange(n)
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr)) and np.all(diam_arr > 0)):
        raise ValueError("Craters need finite positions and positive diameters")

    order_arr = np.argsort(x_arr, kind='stable').astype(np.intp)
    closest_arr = np.full(n, np.inf)
    partner_arr = np.full(n, -1, dtype=np.intp)
    following_arr = np.arange(1, n + 1, dtype=np.intp)
    following_arr[n - 1] = -1
    previous_arr = np.arange(-1, n - 1, dtype=np.intp)

    cdef double[::1] x_view = x_arr
    cdef double[::1] y_view = y_arr
    cdef double[::1] diam_view = diam_arr
    cdef double[::1] closest_view = closest_arr
    cdef Py_ssize_t[::1] order = order_arr
    cdef Py_ssize_t[::1] partner_view = partner_arr
    cdef Py_ssize_t[::1] following_view = following_arr
    cdef Py_ssize_t[::1] previous = previous_arr

    cdef double* x = &x_view[0]
    cdef double* y = &y_view[0]
    cdef double* diam = &diam_view[0]
    cdef double* closest = &closest_view[0]
    cdef Py_ssize_t* partner = &partner_view[0]
    cdef Py_ssize_t* following = &following_view[0]

    cdef double reach = 1.25*float(np.max(diam_arr))/2*(1 + 1e-6)
    cdef double ratio, smallest, vi, vj, total, part_i, part_j
    cdef Py_ssize_t a, b, i, j, k, head

    with nogil:

        # The closest partners, among the craters close enough in x to overlap
        for a in range(n):
            for b in range(a + 1, n):
                if x[order[b]] - x[order[a]] > reach:
                    break
                i, j = order[a], order[b]
                if j < i:
                    i, j = j, i
                ratio = overlapRatio(x, y, diam, i, j)
                if (ratio < closest[i]) or ((ratio == closest[i]) and (ratio < INFINITY) and (j < partner[i])):
                    closest[i] = ratio
                    partner[i] = j

        # The first crater is never removed (the merged crater takes the place of the first of the two)
        head = 0

        while True:

            # The closest pair (of pairs equally close, the first in the order of the craters)
            smallest = INFINITY
            i = -1
            k = head
            while k >= 0:
                if closest[k] < smallest:
                    smallest = closest[k]
                    i = k
                k = following[k]
            if i < 0:
                break
            j = partner[i]

            # One crater of the summed volume at the volume-weighted centre, in the place of the first
            vi = pow(diam[i], 3.0)
            vj = pow(diam[j], 3.0)
            total = vi + vj
            part_i = x[i]*vi
            part_j = x[j]*vj
            x[i] = part_i + part_j
            x[i] = x[i]/total
            part_i = y[i]*vi
            part_j = y[j]*vj
            y[i] = part_i + part_j
            y[i] = y[i]/total
            diam[i] = pow(total, 1.0/3)

            following[previous[j]] = following[j]
            if following[j] >= 0:
                previous[following[j]] = previous[j]

            # The partners that the merge changes
            closest[i] = INFINITY
            partner[i] = -1
            k = head
            while k >= 0:
                if k < i:
                    ratio = overlapRatio(x, y, diam, k, i)
                    if (partner[k] == i) or (partner[k] == j):
                        # The merged crater stays the closest of k if it is not farther than its partner was
                        if ratio <= closest[k] and ratio < INFINITY:
                            closest[k] = ratio
                            partner[k] = i
                        else:
                            closestPartner(x, y, diam, following, k, closest, partner)
                    elif (ratio < closest[k]) or ((ratio == closest[k]) and (ratio < INFINITY) and (i < partner[k])):
                        closest[k] = ratio
                        partner[k] = i
                elif k > i:
                    ratio = overlapRatio(x, y, diam, i, k)
                    if ratio < closest[i]:
                        closest[i] = ratio
                        partner[i] = k
                    if partner[k] == j:
                        closestPartner(x, y, diam, following, k, closest, partner)
                k = following[k]

    left = np.zeros(n, dtype=bool)
    k = head
    while k >= 0:
        left[k] = True
        k = following[k]

    return x_arr[left], y_arr[left], diam_arr[left], np.nonzero(left)[0]
