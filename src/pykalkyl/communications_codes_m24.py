"""Binary polynomial conversion and convolutional distance spectra."""

from collections import deque
from heapq import heappop, heappush
import re

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .catalog import _integer
from .communications_trellis import _trellis


def _bits(value, order, length=None):
    order = str(order).lower()
    if order not in {"ascending", "descending"}:
        raise ValueError("Power order must be ascending or descending")
    digits = format(value, "b").zfill(0 if length is None else length)
    if order == "ascending":
        digits = digits[::-1]
    return np.fromiter(map(int, digits), dtype=np.int8)


def hex2poly(hex, ord="descending"):
    """Convert hexadecimal text to binary polynomial coefficients.

    Example: hex2poly("1AF")
    """
    if not isinstance(hex, str) or not re.fullmatch(r"[0-9a-fA-F]+", hex.strip()):
        raise ValueError("Supply a hexadecimal character string")
    return _bits(int(hex, 16), ord)


def _octal_number(value):
    digits = str(_integer(value, 0, "Octal value"))
    if any(digit in "89" for digit in digits):
        raise ValueError("Octal digits must be between 0 and 7")
    return int(digits, 8)


def oct2dec(oct):
    """Convert numeric octal digits to decimal element by element.

    Example: oct2dec([[12, 144], [0, 25]])
    """
    data = np.asarray(oct)
    values = [_octal_number(value) for value in data.flat]
    result = np.asarray(values, dtype=float).reshape(data.shape)
    return result.item() if not data.ndim else result


def oct2poly(oct, ord="descending"):
    """Convert numeric octal digits to ascending or descending binary coefficients.

    Example: oct2poly(11, "ascending")
    """
    return _bits(_octal_number(oct), ord)


def _poly_value(values):
    if isinstance(values, str):
        exponents = []
        for term in values.replace(" ", "").lower().split("+"):
            match = re.fullmatch(r"x(?:\^?(\d+))?", term)
            if term == "1":
                exponents.append(0)
            elif match:
                exponents.append(int(match[1] or 1))
            else:
                raise ValueError("GF(2) polynomial such as x^4+x^3+1 is required")
        if max(exponents) > 32 or len(exponents) != len(set(exponents)):
            raise ValueError("Supply distinct terms of degree at most 32")
        return sum(1 << power for power in exponents)
    data = np.asarray(values)
    if data.ndim == 0:
        return _integer(data.item(), 0, "Polynomial")
    if data.ndim > 2 or (data.ndim == 2 and 1 not in data.shape) or not np.isin(data, [0, 1]).all():
        raise ValueError("Supply a vector of binary coefficients")
    return int("".join(str(int(v)) for v in data.reshape(-1)), 2)


def _mul_mod(first, second, polynomial, top):
    product = 0
    while second:
        if second & 1:
            product ^= first
        second >>= 1
        first <<= 1
        if first & top:
            first ^= polynomial
    return product


def _pow_mod(base, exponent, polynomial, top):
    result = 1
    if base & top:
        base ^= polynomial
    while exponent:
        if exponent & 1:
            result = _mul_mod(result, base, polynomial, top)
        exponent >>= 1
        base = _mul_mod(base, base, polynomial, top)
    return result


def _prime_factors(value):
    divisor = 2
    while divisor * divisor <= value:
        if value % divisor == 0:
            yield divisor
            while value % divisor == 0:
                value //= divisor
        divisor += 1
    if value > 1:
        yield value


def _primitive(value):
    polynomial = _poly_value(value)
    degree = polynomial.bit_length() - 1
    if not 1 <= degree <= 32 or polynomial % 2 != 1:
        raise ValueError("Supply a primitive binary polynomial of degree 1 through 32")
    top = 1 << degree
    period = top - 1
    if (_pow_mod(2, period, polynomial, top) != 1
            or any(_pow_mod(2, period // divisor, polynomial, top) == 1
                   for divisor in _prime_factors(period))):
        raise ValueError("Polynomial is not primitive")
    return polynomial, degree, top, period


def shift2mask(prpoly, shift):
    """Return the descending binary LFSR mask corresponding to a cyclic shift.

    Example: shift2mask([1, 1, 0, 0, 1], 5)
    """
    poly, degree, top, period = _primitive(prpoly)
    shift = _integer(shift, 0, "Shift") % period
    return _bits(_pow_mod(2, shift, poly, top), "descending", degree)


def mask2shift(prpoly, mask):
    """Return the cyclic shift for a nonzero descending binary LFSR mask.

    Example: mask2shift([1, 1, 0, 0, 1], [1, 0, 0, 1])
    """
    poly, degree, top, period = _primitive(prpoly)
    value = _poly_value(mask)
    if np.ndim(mask) and np.size(mask) != degree or not 0 < value < top:
        raise ValueError("Mask must be nonzero with one bit per polynomial degree")
    step = 1 << ((degree + 1) // 2)
    table = {}
    power = 1
    for i in range(min(step, period)):
        table[power] = i
        power = _mul_mod(power, 1 if degree == 1 else 2, poly, top)
    inverse = _pow_mod(2, -step % period, poly, top)
    for i in range((period + step - 1) // step):
        if value in table:
            return (i * step + table[value]) % period
        value = _mul_mod(value, inverse, poly, top)
    raise ValueError("Mask is outside the primitive cycle")


def _zero_graph(next_states, word, *, omit_zero_state=False):
    rows, inputs = np.nonzero(word == 0)
    cols = next_states[rows, inputs]
    if omit_zero_state:
        keep = (rows != 0) & (cols != 0)
        rows, inputs, cols = rows[keep], inputs[keep], cols[keep]
    n = len(next_states)
    edges = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return edges, rows, inputs, cols


def _catastrophic(next_states, words):
    edges, rows, inputs, cols = _zero_graph(next_states, words)
    _, labels = connected_components(edges, directed=True, connection="strong")
    return bool(np.any((inputs != 0) & (labels[rows] == labels[cols])))


def iscatastrophic(s):
    """Detect a zero-output cyclic trellis path with nonzero information bits.

    Example: iscatastrophic(poly2trellis(3, [6, 7]))
    """
    states, words, _, _ = _trellis(s)
    return _catastrophic(states, words)


def _zero_order(states, words, active):
    edges, rows, _, cols = _zero_graph(states, words, omit_zero_state=True)
    incoming = np.bincount(cols[active[rows] & active[cols]], minlength=len(states))
    # CSR coalesces repeated edges; their multiplicity is used to update indegrees.
    queue = deque(np.flatnonzero(active & (incoming == 0)))
    order = []
    while queue:
        state = queue.popleft()
        order.append(state)
        start, stop = edges.indptr[state:state + 2]
        for nxt, count in zip(edges.indices[start:stop], edges.data[start:stop]):
            if active[nxt]:
                incoming[nxt] -= int(count)
                if incoming[nxt] == 0:
                    queue.append(nxt)
    if len(order) != np.count_nonzero(active):
        raise ValueError("Distance spectrum is unbounded on a zero-weight trellis cycle")
    return order


def _return_costs(states, weights):
    reverse = [[] for _ in states]
    for state, (destinations, costs) in enumerate(zip(states, weights)):
        for nxt, cost in zip(destinations, costs):
            reverse[nxt].append((state, int(cost)))
    distances = np.full(len(states), np.inf)
    distances[0] = 0
    queue = [(0, 0)]
    while queue:
        distance, state = heappop(queue)
        if distance > distances[state]:
            continue
        for source, cost in reverse[state]:
            candidate = distance + cost
            if candidate < distances[source]:
                distances[source] = candidate
                heappush(queue, (candidate, source))
    return distances


def distspec(trellis, numcomp=1):
    """Count first-return error events and information-bit weights by distance.

    Example: distspec(poly2trellis(3, [6, 7]), 4)
    """
    states, words, input_bits, output_bits = _trellis(trellis)
    size = _integer(numcomp, 1, "Number of distance components")
    if _catastrophic(states, words):
        raise ValueError("Distance spectrum requires a noncatastrophic trellis")
    output_weights = np.fromiter((x.bit_count() for x in range(1 << output_bits)), dtype=np.intp)
    input_weights = [x.bit_count() for x in range(1 << input_bits)]
    weights = output_weights[words]
    distances = _return_costs(states, weights)
    starts = states[0, 1:]
    free = np.min(weights[0, 1:] + distances[starts])
    if not np.isfinite(free):
        raise ValueError("No nonzero input path remerges with state zero")
    free = int(free)
    maximum = free + size - 1
    active = (distances <= maximum) & (np.arange(len(states)) != 0)
    order = _zero_order(states, words, active)
    events = [0] * size
    information = [0] * size
    pending = [{} for _ in range(maximum + 1)]

    def propagate(distance, state, count, total):
        if distance + distances[state] > maximum:
            return
        if state == 0:
            events[distance - free] += count
            information[distance - free] += total
        else:
            current_count, current_weight = pending[distance].get(state, (0, 0))
            pending[distance][state] = current_count + count, current_weight + total

    for symbol, (state, weight) in enumerate(zip(starts, weights[0, 1:]), 1):
        propagate(int(weight), state, 1, input_weights[symbol])
    for distance, paths in enumerate(pending):
        for state in order:
            if state in paths:
                count, information_weight = paths[state]
                for symbol, (nxt, weight) in enumerate(zip(states[state], weights[state])):
                    propagate(distance + int(weight), nxt, count, information_weight + input_weights[symbol] * count)
    return {"dfree": free, "weight": np.asarray(information, dtype=float), "event": np.asarray(events, dtype=float)}
