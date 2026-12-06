# Compute the powers of doubles with pow() of C, without the check of Python for a complex result
# cython: cpow=True
""" The merging of overlapping craters (PlanetEntryClusters.mergeCraters) in C. """

import numpy as np

cimport cython
cimport numpy as np
from libc.math cimport hypot, pow, floor, INFINITY
from libc.stdint cimport int64_t, uint64_t
from libc.stdlib cimport malloc, realloc, free


# Fibonacci hashing of the cells of the grids
cdef uint64_t GOLDEN = ((<uint64_t>0x9E3779B9) << 32) | (<uint64_t>0x7F4A7C15)

# Number of grids, each with cells twice as large as the one before
cdef enum:
    N_GRIDS = 64


cdef struct Field:

    Py_ssize_t n
    double* x
    double* y
    double* diam
    np.int8_t* alive

    # The closest overlapping crater of larger index of every crater (-1 if none), and the craters whose closest one
    #   it is (lists linked through wnext and wprev, starting at whead)
    double* closest
    Py_ssize_t* partner
    Py_ssize_t* whead
    Py_ssize_t* wnext
    Py_ssize_t* wprev

    # Grids of cells of side h[g] = 2^g h[0]: every crater is in the first grid whose cells are as large as 1.25 times
    #   its radius (the largest distance at which it overlaps a crater as large as it or smaller). The cells of all the
    #   grids are in one hash table, each with its craters linked through cnext and cprev; the craters of each grid are
    #   also linked through gnext and gprev, starting at ghead
    double h[N_GRIDS]
    Py_ssize_t ghead[N_GRIDS]
    Py_ssize_t gcount[N_GRIDS]
    double x0
    double y0
    int64_t kx
    int64_t ky
    np.int64_t* keys
    Py_ssize_t* heads
    Py_ssize_t cap
    int shift
    np.int8_t* grid
    Py_ssize_t* slot
    Py_ssize_t* cnext
    Py_ssize_t* cprev
    Py_ssize_t* gnext
    Py_ssize_t* gprev

    # Craters found by a search, and the craters whose closest crater was one of a merged pair
    Py_ssize_t* cand
    Py_ssize_t* found_i
    Py_ssize_t* found_j

    # Heap of the closest overlapping pair of every crater: (ratio, crater, stamp), the entries whose stamp is not the
    #   current one of the crater being stale
    Py_ssize_t* stamp
    double* hkey
    Py_ssize_t* hidx
    Py_ssize_t* hstamp
    Py_ssize_t hsize
    Py_ssize_t hcap
    bint failed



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



### HEAP ###

cdef inline bint _before(double key_a, Py_ssize_t idx_a, double key_b, Py_ssize_t idx_b) noexcept nogil:
    """ Whether the pair of crater a comes before that of crater b: the closer one, and of pairs equally close the one
    of the first crater in the order. """

    return (key_a < key_b) or ((key_a == key_b) and (idx_a < idx_b))


cdef void heapPush(Field* f, double key, Py_ssize_t idx) noexcept nogil:
    """ Add the closest pair of a crater to the heap. """

    cdef Py_ssize_t pos, parent, cap
    cdef double* new_key
    cdef Py_ssize_t* new_idx
    cdef Py_ssize_t* new_stamp

    if f.hsize == f.hcap:
        cap = 2*f.hcap
        new_key = <double*>realloc(f.hkey, cap*sizeof(double))
        if new_key == NULL:
            f.failed = True
            return
        f.hkey = new_key
        new_idx = <Py_ssize_t*>realloc(f.hidx, cap*sizeof(Py_ssize_t))
        if new_idx == NULL:
            f.failed = True
            return
        f.hidx = new_idx
        new_stamp = <Py_ssize_t*>realloc(f.hstamp, cap*sizeof(Py_ssize_t))
        if new_stamp == NULL:
            f.failed = True
            return
        f.hstamp = new_stamp
        f.hcap = cap

    pos = f.hsize
    f.hsize += 1
    while pos > 0:
        parent = (pos - 1)//2
        if not _before(key, idx, f.hkey[parent], f.hidx[parent]):
            break
        f.hkey[pos], f.hidx[pos], f.hstamp[pos] = f.hkey[parent], f.hidx[parent], f.hstamp[parent]
        pos = parent
    f.hkey[pos], f.hidx[pos], f.hstamp[pos] = key, idx, f.stamp[idx]


cdef void heapPop(Field* f) noexcept nogil:
    """ Remove the first entry of the heap. """

    cdef Py_ssize_t pos = 0, child
    cdef double key
    cdef Py_ssize_t idx, stamp

    f.hsize -= 1
    if f.hsize == 0:
        return
    key, idx, stamp = f.hkey[f.hsize], f.hidx[f.hsize], f.hstamp[f.hsize]
    while True:
        child = 2*pos + 1
        if child >= f.hsize:
            break
        if (child + 1 < f.hsize) and _before(f.hkey[child + 1], f.hidx[child + 1], f.hkey[child], f.hidx[child]):
            child += 1
        if not _before(f.hkey[child], f.hidx[child], key, idx):
            break
        f.hkey[pos], f.hidx[pos], f.hstamp[pos] = f.hkey[child], f.hidx[child], f.hstamp[child]
        pos = child
    f.hkey[pos], f.hidx[pos], f.hstamp[pos] = key, idx, stamp

### ###



### GRIDS ###

cdef inline Py_ssize_t findSlot(Field* f, int64_t key, bint insert) noexcept nogil:
    """ Slot of the hash table of a cell (added if asked, -1 if absent). """

    cdef Py_ssize_t s = <Py_ssize_t>(((<uint64_t>key)*GOLDEN) >> f.shift)

    while True:
        if f.keys[s] == key:
            return s
        if f.keys[s] < 0:
            if not insert:
                return -1
            f.keys[s] = key
            f.heads[s] = -1
            return s
        s = (s + 1) & (f.cap - 1)


cdef inline int64_t cellKey(Field* f, int g, int64_t cx, int64_t cy) noexcept nogil:
    return (g*f.kx + cx)*f.ky + cy


cdef inline int gridOf(Field* f, double diam) noexcept nogil:
    """ The first grid whose cells are at least as large as 1.25 times the radius (with a margin for the rounding). """

    cdef double reach = 1.25*diam/2*(1 + 1e-6)
    cdef int g = 0

    while (f.h[g] < reach) and (g < N_GRIDS - 1):
        g += 1

    return g


cdef void place(Field* f, Py_ssize_t k) noexcept nogil:
    """ Put a crater in its grid. """

    cdef int g = gridOf(f, f.diam[k])
    cdef Py_ssize_t s = findSlot(f, cellKey(f, g, <int64_t>floor((f.x[k] - f.x0)/f.h[g]),
        <int64_t>floor((f.y[k] - f.y0)/f.h[g])), True)

    f.grid[k] = g
    f.slot[k] = s
    f.cprev[k] = -1
    f.cnext[k] = f.heads[s]
    if f.heads[s] >= 0:
        f.cprev[f.heads[s]] = k
    f.heads[s] = k

    f.gprev[k] = -1
    f.gnext[k] = f.ghead[g]
    if f.ghead[g] >= 0:
        f.gprev[f.ghead[g]] = k
    f.ghead[g] = k
    f.gcount[g] += 1


cdef void unplace(Field* f, Py_ssize_t k) noexcept nogil:
    """ Take a crater out of its grid. """

    cdef int g = f.grid[k]

    if f.cprev[k] >= 0:
        f.cnext[f.cprev[k]] = f.cnext[k]
    else:
        f.heads[f.slot[k]] = f.cnext[k]
    if f.cnext[k] >= 0:
        f.cprev[f.cnext[k]] = f.cprev[k]

    if f.gprev[k] >= 0:
        f.gnext[f.gprev[k]] = f.gnext[k]
    else:
        f.ghead[g] = f.gnext[k]
    if f.gnext[k] >= 0:
        f.gprev[f.gnext[k]] = f.gprev[k]
    f.gcount[g] -= 1
    f.slot[k] = -1


cdef Py_ssize_t candidates(Field* f, Py_ssize_t k) noexcept nogil:
    """ The craters that may overlap crater k, in f.cand: in every grid, those of the cells within reach of crater k
    (1.25 times the larger radius of two craters, which for a crater of the grid is at most the side of its cells), or
    all those of the grid if they are fewer than the cells. Return their number. """

    cdef Py_ssize_t count = 0, m, s
    cdef double reach_k = 1.25*f.diam[k]/2, reach
    cdef int64_t cx0, cx1, cy0, cy1, cx, cy
    cdef int g

    for g in range(N_GRIDS):

        if f.gcount[g] == 0:
            continue

        reach = reach_k if reach_k > f.h[g] else f.h[g]
        reach = reach*(1 + 1e-6)
        cx0 = <int64_t>floor((f.x[k] - reach - f.x0)/f.h[g])
        cx1 = <int64_t>floor((f.x[k] + reach - f.x0)/f.h[g])
        cy0 = <int64_t>floor((f.y[k] - reach - f.y0)/f.h[g])
        cy1 = <int64_t>floor((f.y[k] + reach - f.y0)/f.h[g])
        if cx0 < 0:
            cx0 = 0
        if cy0 < 0:
            cy0 = 0
        if cx1 > f.kx - 1:
            cx1 = f.kx - 1
        if cy1 > f.ky - 1:
            cy1 = f.ky - 1

        if (cx1 - cx0 + 1)*(cy1 - cy0 + 1) > f.gcount[g]:
            m = f.ghead[g]
            while m >= 0:
                if m != k:
                    f.cand[count] = m
                    count += 1
                m = f.gnext[m]
            continue

        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                s = findSlot(f, cellKey(f, g, cx, cy), False)
                if s < 0:
                    continue
                m = f.heads[s]
                while m >= 0:
                    if m != k:
                        f.cand[count] = m
                        count += 1
                    m = f.cnext[m]

    return count

### ###



### PARTNERS ###

cdef void setPartner(Field* f, Py_ssize_t k, Py_ssize_t p, double ratio) noexcept nogil:
    """ Make p the closest overlapping crater of k (none if -1), at the given ratio, and add the pair to the heap. """

    cdef Py_ssize_t q = f.partner[k]

    if q >= 0:
        if f.wprev[k] >= 0:
            f.wnext[f.wprev[k]] = f.wnext[k]
        else:
            f.whead[q] = f.wnext[k]
        if f.wnext[k] >= 0:
            f.wprev[f.wnext[k]] = f.wprev[k]

    f.partner[k] = p
    f.closest[k] = ratio if p >= 0 else INFINITY
    f.stamp[k] += 1
    if p < 0:
        return

    f.wprev[k] = -1
    f.wnext[k] = f.whead[p]
    if f.whead[p] >= 0:
        f.wprev[f.whead[p]] = k
    f.whead[p] = k
    heapPush(f, ratio, k)


cdef void closestPartner(Field* f, Py_ssize_t k) noexcept nogil:
    """ Find the closest crater of larger index that overlaps crater k (the first of those equally close). """

    cdef Py_ssize_t count = candidates(f, k), q, m, best = -1
    cdef double ratio, best_ratio = INFINITY

    for q in range(count):
        m = f.cand[q]
        if m > k:
            ratio = overlapRatio(f.x, f.y, f.diam, k, m)
            if (ratio < best_ratio) or ((ratio == best_ratio) and (ratio < INFINITY) and (m < best)):
                best_ratio = ratio
                best = m

    setPartner(f, k, best, best_ratio)


cdef Py_ssize_t watchers(Field* f, Py_ssize_t m, Py_ssize_t skip, Py_ssize_t* out) noexcept nogil:
    """ The craters whose closest crater is m, but skip, in out. Return their number. """

    cdef Py_ssize_t count = 0, k = f.whead[m]

    while k >= 0:
        if k != skip:
            out[count] = k
            count += 1
        k = f.wnext[k]

    return count


cdef void updateWatcher(Field* f, Py_ssize_t k, Py_ssize_t i) noexcept nogil:
    """ Crater k had as its closest crater one of the pair just merged into crater i. If k comes before i and the merged
    crater is not farther than that one was, it is the closest (the others, at least as far, come after it), otherwise
    the closest is found again. """

    cdef double ratio

    if k < i:
        ratio = overlapRatio(f.x, f.y, f.diam, k, i)
        if (ratio <= f.closest[k]) and (ratio < INFINITY):
            setPartner(f, k, i, ratio)
            return

    closestPartner(f, k)

### ###



@cython.boundscheck(False)
@cython.wraparound(False)
def _joinCoincident(Py_ssize_t[::1] order, np.int8_t[::1] first, double[::1] diam, np.int8_t[::1] alive):
    """ Make the craters at exactly the same place (consecutive in the given order, by place and then index, each group
    starting where first is set) one crater of their summed volume (summed in the order of the craters), in the place of
    the first of them. """

    cdef Py_ssize_t n = order.shape[0], p = 0, q, head
    cdef double total

    with nogil:
        while p < n:
            head = order[p]
            total = pow(diam[head], 3.0)
            q = p + 1
            while (q < n) and not first[q]:
                total = total + pow(diam[order[q]], 3.0)
                alive[order[q]] = 0
                q += 1
            if q > p + 1:
                diam[head] = pow(total, 1.0/3)
            p = q


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def mergeOverlapping(x_in, y_in, diam_in):
    """ Merge overlapping craters, the closest pair first (see PlanetEntryClusters.mergeCraters). Every crater keeps
    its closest overlapping crater of larger index, the pairs are taken from a heap, and after each merge only the
    craters that it changes are looked at: those near the merged crater, found in grids of cells as large as the
    craters in them, and those whose closest crater was one of the pair. The work then grows with the number of
    craters and of their neighbours, instead of the square of the number of craters.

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

    # Craters at exactly the same place are one crater of their summed volume, in the place of the first of them: their
    #   merging two by two gives this crater to the rounding, at a cost growing as the square of their number (all the
    #   grains of a MetSim grain group land at one place without separation, tens of thousands at times)
    alive_arr = np.ones(n, dtype=np.int8)
    order_arr = np.lexsort((np.arange(n), y_arr, x_arr)).astype(np.intp)
    x_sorted, y_sorted = x_arr[order_arr], y_arr[order_arr]
    first_arr = np.ones(n, dtype=np.int8)
    first_arr[1:] = (x_sorted[1:] != x_sorted[:n - 1]) | (y_sorted[1:] != y_sorted[:n - 1])
    if not np.all(first_arr):
        _joinCoincident(order_arr, first_arr, diam_arr, alive_arr)

    # The cells of the first grid: as large as 1.25 times the smallest radius, and no smaller than 1e-7 of the extent
    #   of the craters, which keeps the keys of the cells below 2^63
    x_min, x_max, y_min, y_max = np.min(x_arr), np.max(x_arr), np.min(y_arr), np.max(y_arr)
    extent = max(x_max - x_min, y_max - y_min)
    h0 = max(1.25*float(np.min(diam_arr[alive_arr > 0]))/2*(1 + 1e-6), 1e-7*extent, 1e-12)

    # All the craters merged into one must fit in the last grid
    if 1.25*float(np.sum(diam_arr**3))**(1.0/3)/2*(1 + 1e-6) > h0*2.0**(N_GRIDS - 1):
        raise ValueError("The sizes of the craters span too many orders of magnitude")

    # The hash table: a power of two of at least four slots per crater (each merge adds at most one cell)
    cdef int bits = 2
    while (1 << bits) < 4*n:
        bits += 1

    grid_arr = np.zeros(n, dtype=np.int8)
    closest_arr = np.full(n, np.inf)
    ints = {name: np.full(n, -1, dtype=np.intp) for name in ('partner', 'whead', 'wnext', 'wprev', 'slot', 'cnext',
        'cprev', 'gnext', 'gprev', 'cand', 'found_i', 'found_j')}
    stamp_arr = np.zeros(n, dtype=np.intp)
    keys_arr = np.full(1 << bits, -1, dtype=np.int64)
    heads_arr = np.full(1 << bits, -1, dtype=np.intp)

    cdef double[::1] x_view = x_arr
    cdef double[::1] y_view = y_arr
    cdef double[::1] diam_view = diam_arr
    cdef double[::1] closest_view = closest_arr
    cdef np.int8_t[::1] alive_view = alive_arr
    cdef np.int8_t[::1] grid_view = grid_arr
    cdef np.int64_t[::1] keys_view = keys_arr
    cdef Py_ssize_t[::1] heads_view = heads_arr
    cdef Py_ssize_t[::1] stamp_view = stamp_arr
    cdef Py_ssize_t[::1] partner_view = ints['partner']
    cdef Py_ssize_t[::1] whead_view = ints['whead']
    cdef Py_ssize_t[::1] wnext_view = ints['wnext']
    cdef Py_ssize_t[::1] wprev_view = ints['wprev']
    cdef Py_ssize_t[::1] slot_view = ints['slot']
    cdef Py_ssize_t[::1] cnext_view = ints['cnext']
    cdef Py_ssize_t[::1] cprev_view = ints['cprev']
    cdef Py_ssize_t[::1] gnext_view = ints['gnext']
    cdef Py_ssize_t[::1] gprev_view = ints['gprev']
    cdef Py_ssize_t[::1] cand_view = ints['cand']
    cdef Py_ssize_t[::1] found_i_view = ints['found_i']
    cdef Py_ssize_t[::1] found_j_view = ints['found_j']

    cdef Field f
    cdef int g
    f.n = n
    f.x, f.y, f.diam, f.alive = &x_view[0], &y_view[0], &diam_view[0], &alive_view[0]
    f.closest, f.partner, f.stamp = &closest_view[0], &partner_view[0], &stamp_view[0]
    f.whead, f.wnext, f.wprev = &whead_view[0], &wnext_view[0], &wprev_view[0]
    f.keys, f.heads, f.cap, f.shift = &keys_view[0], &heads_view[0], 1 << bits, 64 - bits
    f.grid, f.slot, f.cnext, f.cprev = &grid_view[0], &slot_view[0], &cnext_view[0], &cprev_view[0]
    f.gnext, f.gprev = &gnext_view[0], &gprev_view[0]
    f.cand, f.found_i, f.found_j = &cand_view[0], &found_i_view[0], &found_j_view[0]
    for g in range(N_GRIDS):
        f.h[g] = h0*2.0**g
        f.ghead[g] = -1
        f.gcount[g] = 0
    f.x0, f.y0 = x_min - h0, y_min - h0
    f.kx = int(np.floor((x_max - f.x0)/h0)) + 3
    f.ky = int(np.floor((y_max - f.y0)/h0)) + 3

    f.hcap = 2*n + 16
    f.hsize = 0
    f.failed = False
    f.hkey = <double*>malloc(f.hcap*sizeof(double))
    f.hidx = <Py_ssize_t*>malloc(f.hcap*sizeof(Py_ssize_t))
    f.hstamp = <Py_ssize_t*>malloc(f.hcap*sizeof(Py_ssize_t))

    cdef double vi, vj, total, part_i, part_j
    cdef Py_ssize_t i, j, k, q, m, n_i, n_j, count
    cdef double ratio, best_ratio
    cdef Py_ssize_t best

    try:
        if (f.hkey == NULL) or (f.hidx == NULL) or (f.hstamp == NULL):
            raise MemoryError()

        with nogil:

            for k in range(n):
                if f.alive[k]:
                    place(&f, k)

            # The closest partners
            for k in range(n):
                if f.alive[k]:
                    closestPartner(&f, k)

            while (f.hsize > 0) and not f.failed:

                # The closest pair (of pairs equally close, the first in the order of the craters)
                i = f.hidx[0]
                if f.hstamp[0] != f.stamp[i]:
                    heapPop(&f)
                    continue
                heapPop(&f)
                j = f.partner[i]

                # The craters whose closest crater is one of the pair
                n_j = watchers(&f, j, i, f.found_j)
                n_i = watchers(&f, i, -1, f.found_i)

                # Crater j is merged away, and crater i is taken out of its grid until it has its new place
                unplace(&f, i)
                unplace(&f, j)
                setPartner(&f, j, -1, INFINITY)
                f.alive[j] = 0
                setPartner(&f, i, -1, INFINITY)

                # One crater of the summed volume at the volume-weighted centre, in the place of the first
                vi = pow(f.diam[i], 3.0)
                vj = pow(f.diam[j], 3.0)
                total = vi + vj
                part_i = f.x[i]*vi
                part_j = f.x[j]*vj
                f.x[i] = part_i + part_j
                f.x[i] = f.x[i]/total
                part_i = f.y[i]*vi
                part_j = f.y[j]*vj
                f.y[i] = part_i + part_j
                f.y[i] = f.y[i]/total
                f.diam[i] = pow(total, 1.0/3)
                place(&f, i)

                # The merged crater against those near it: its closest crater of larger index, and the craters before
                #   it to which it is now closer than their closest one (those whose closest crater was one of the
                #   pair are looked at below)
                count = candidates(&f, i)
                best_ratio = INFINITY
                best = -1
                for q in range(count):
                    m = f.cand[q]
                    if m > i:
                        ratio = overlapRatio(f.x, f.y, f.diam, i, m)
                        if (ratio < best_ratio) or ((ratio == best_ratio) and (ratio < INFINITY) and (m < best)):
                            best_ratio = ratio
                            best = m
                    elif (f.partner[m] != i) and (f.partner[m] != j):
                        ratio = overlapRatio(f.x, f.y, f.diam, m, i)
                        if (ratio < f.closest[m]) or ((ratio == f.closest[m]) and (ratio < INFINITY)
                                and (i < f.partner[m])):
                            setPartner(&f, m, i, ratio)
                setPartner(&f, i, best, best_ratio)

                for q in range(n_j):
                    updateWatcher(&f, f.found_j[q], i)
                for q in range(n_i):
                    updateWatcher(&f, f.found_i[q], i)

        if f.failed:
            raise MemoryError()

    finally:
        free(f.hkey)
        free(f.hidx)
        free(f.hstamp)

    left = alive_arr.astype(bool)

    return x_arr[left], y_arr[left], diam_arr[left], np.nonzero(left)[0]



### MEDIAN OF THE DISTANCES ###

cdef inline uint64_t _distanceBits(double* x, double* y, Py_ssize_t i, Py_ssize_t j) noexcept nogil:
    """ Bits of the distance between craters i and j as np.hypot gives it (in the order of the distances, which are not
    negative). """

    cdef double dist = hypot(x[i] - x[j], y[i] - y[j])

    return (<uint64_t*>&dist)[0]


@cython.boundscheck(False)
@cython.wraparound(False)
def _pairBitsHistogram(double[::1] x, double[::1] y, uint64_t prefix, int shift, np.int64_t[::1] hist):
    """ Count the distances of all the pairs whose bits above bit shift + 16 are prefix, by their 16 bits from bit
    shift up. """

    cdef Py_ssize_t n = x.shape[0], i, j
    cdef uint64_t bits

    with nogil:
        for i in range(n):
            for j in range(i + 1, n):
                bits = _distanceBits(&x[0], &y[0], i, j)
                if (shift + 16 >= 64) or ((bits >> (shift + 16)) == prefix):
                    hist[(bits >> shift) & 0xFFFF] += 1


@cython.boundscheck(False)
@cython.wraparound(False)
def _pairCollect(double[::1] x, double[::1] y, uint64_t prefix, int shift, double[::1] out):
    """ The distances of all the pairs whose bits from bit shift up are prefix. """

    cdef Py_ssize_t n = x.shape[0], i, j, count = 0
    cdef uint64_t bits
    cdef double dist

    with nogil:
        for i in range(n):
            for j in range(i + 1, n):
                dist = hypot(x[i] - x[j], y[i] - y[j])
                bits = (<uint64_t*>&dist)[0]
                if (bits >> shift) == prefix:
                    out[count] = dist
                    count += 1

    return count


def _pairDistanceOfRank(x, y, rank, max_collect):
    """ The distance of the given rank (from 0, in increasing order) among those of all the pairs: the bins of their
    bits are narrowed 16 bits at a time until the bin of the rank holds at most max_collect distances, which are then
    sorted out. """

    prefix, shift = 0, 64
    while True:
        shift -= 16
        hist = np.zeros(1 << 16, dtype=np.int64)
        _pairBitsHistogram(x, y, prefix, shift, hist)
        cumulative = np.cumsum(hist)
        digit = int(np.searchsorted(cumulative, rank, side='right'))
        if digit > 0:
            rank -= int(cumulative[digit - 1])
        prefix = (prefix << 16) | digit
        if (hist[digit] <= max_collect) or (shift == 0):
            break

    out = np.empty(int(hist[digit]))
    count = _pairCollect(x, y, prefix, shift, out)
    if count != len(out):
        raise RuntimeError("The distances changed between two passes")

    return float(np.partition(out, rank)[rank])


def medianPairDistance(x_in, y_in, max_pairs=4000000, max_collect=4000000):
    """ Median of the distances between every two craters, which np.median of np.hypot(x[i] - x[j], y[i] - y[j]) over
    the pairs i < j gives (NaN for fewer than two craters). Up to max_pairs pairs, with numpy; with more, without
    keeping the distances: the distance of each middle rank is found from the bits of the distances (in the order of
    the distances, which are not negative), counted in passes over all the pairs in C, 16 bits at a time, until at
    most max_collect distances are left in its bin.

    Arguments:
        x_in, y_in: [array_like] Centres (m).

    Keyword arguments:
        max_pairs: [int] Largest number of pairs whose distances are kept.
        max_collect: [int] Largest number of distances of one bin sorted out.

    Return:
        [float] Median distance (m).

    """

    x = np.ascontiguousarray(x_in, dtype=np.float64).ravel()
    y = np.ascontiguousarray(y_in, dtype=np.float64).ravel()
    n = len(x)
    if len(y) != n:
        raise ValueError("The coordinates of the craters have different lengths")
    if n < 2:
        return np.nan

    n_pairs = n*(n - 1)//2
    if n_pairs <= max_pairs:
        i, j = np.triu_indices(n, 1)
        return float(np.median(np.hypot(x[i] - x[j], y[i] - y[j])))

    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("Craters need finite positions")

    # The middle distance, or the mean of the two middle ones (as np.median takes it)
    if n_pairs%2:
        return _pairDistanceOfRank(x, y, n_pairs//2, max_collect)

    middle = np.array([_pairDistanceOfRank(x, y, n_pairs//2 - 1, max_collect),
        _pairDistanceOfRank(x, y, n_pairs//2, max_collect)])

    return float(np.mean(middle))
