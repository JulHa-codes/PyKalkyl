"""Session-local random numbers and replayable Mersenne Twister states."""

from contextlib import contextmanager
from contextvars import ContextVar
from math import prod

import numpy as np

from .array_tools import _entries, _signed_integer
from .catalog import _integer, _shape


class RandomStream:
    def __init__(self):
        self.seed = 0
        self._generator = None

    @property
    def generator(self):
        if self._generator is None:
            self._generator = _seeded_generator(self.seed)
        return self._generator

    def reset(self, seed):
        generator = _seeded_generator(seed)
        self.seed, self._generator = seed, generator

    def snapshot(self):
        _, key, position, gaussian, cached = self.generator.get_state()
        return {
            "Type": "twister", "Seed": self.seed,
            "State": {"Key": key, "Position": position, "HasGaussian": gaussian, "CachedGaussian": cached},
        }

    def restore(self, settings):
        if settings.keys() != {"Type", "Seed", "State"} or settings["Type"] != "twister":
            raise ValueError("Use a twister settings dict returned by rng")
        seed = None if settings["Seed"] is None else _seed(settings["Seed"])
        state = settings["State"]
        if not isinstance(state, dict) or state.keys() != {"Key", "Position", "HasGaussian", "CachedGaussian"}:
            raise ValueError("Invalid twister state")
        key = np.asarray(state["Key"])
        if (key.shape != (624,) or key.dtype.kind not in "iu" or np.any(key < 0)
                or np.any(key > 2**32 - 1) or not np.any(key)):
            raise ValueError("Twister key must contain 624 uint32 values and cannot be all zero")
        position = _integer(state["Position"], 0, "State position")
        cached = state["CachedGaussian"]
        gaussian = _integer(state["HasGaussian"], 0, "Gaussian cache flag")
        if position > 624 or gaussian > 1 or np.ndim(cached) != 0 or not np.isfinite(cached):
            raise ValueError("Invalid twister state")
        generator = _seeded_generator(0)
        generator.set_state(("MT19937", key.astype(np.uint32), position, gaussian, float(cached)))
        self.seed, self._generator = seed, generator


_stream = ContextVar("pykalkyl_random_stream", default=None)


@contextmanager
def using_random_stream(stream):
    token = _stream.set(stream)
    try:
        yield
    finally:
        _stream.reset(token)


def _current_stream():
    stream = _stream.get()
    if stream is None:
        stream = RandomStream()
        _stream.set(stream)
    return stream


def _seed(seed):
    seed = _integer(seed, 0, "Seed")
    if seed >= 2**32:
        raise ValueError("Seed must be smaller than 2^32")
    return seed


def _seeded_generator(seed):
    # Seed zero of the default twister uses the MT19937 reference state (seed 5489).
    return np.random.RandomState(5489 if seed == 0 else seed)


def _generator(seed):
    return _current_stream().generator if seed is None else _seeded_generator(_seed(seed))


def rng(setting=None, generator="twister"):
    """Inspect, seed, shuffle or restore the session's Mersenne Twister.

    Return the previous settings when changing the stream. A settings dict
    returned by PyKalkyl saves the MT state and cached normal draw.

    Example: previous = rng('default')
    """
    if generator != "twister":
        raise ValueError("The supported RNG algorithm is 'twister'")
    stream = _current_stream()
    previous = stream.snapshot()
    if isinstance(setting, dict):
        stream.restore(setting)
    elif isinstance(setting, str):
        if setting in {"default", "twister"}:
            stream.reset(0)
        elif setting == "shuffle":
            stream.reset(np.random.SeedSequence().generate_state(1).item())
        else:
            raise ValueError("Use 'default', 'shuffle', 'twister', a seed or saved settings")
    elif setting is not None:
        stream.reset(_seed(setting))
    return previous


def _dimensions(args, typename, like, *, integer=False):
    if args and isinstance(args[-1], str):
        if typename is not None:
            raise TypeError("Specify the output type once")
        args, typename = args[:-1], args[-1]
    if like is not None and typename is not None:
        raise TypeError("Choose typename or like")
    if like is not None:
        dtype = np.asarray(like).dtype
        formats = "iuf" if integer else "fc"
        if dtype.kind not in formats or (dtype.kind == "f" and dtype.itemsize not in (4, 8)):
            raise ValueError("Unsupported random output prototype")
    elif typename in (None, "double", "single"):
        dtype = np.dtype(np.float32 if typename == "single" else np.float64)
    elif integer and typename in {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"}:
        dtype = np.dtype(typename)
    else:
        raise ValueError("Unsupported random output type")
    shape = _shape(args[0], args[1:], square=True) if args else ()
    return shape, dtype


def _sample(args, typename, like, seed, kind):
    shape, dtype = _dimensions(args, typename, like)
    generator = _generator(seed)
    sample = getattr(generator, kind)
    count = prod(shape)
    samples = sample(count)
    if dtype.kind == "c":
        samples = samples + 1j * sample(count)
        if kind == "standard_normal":
            samples /= np.sqrt(2.0)
    return samples.astype(dtype, copy=False).reshape(shape, order="F")[()]


def rand(*size, typename=None, like=None, seed=None):
    """Draw uniform samples on the unit interval, filling positions in column-major order.

    A single dimension makes a square matrix. Choose 'single', 'double' or a
    floating-point prototype with like. The optional seed uses a local stream.

    Example: rand(2, 3, 'single', seed=42)
    """
    return _sample(size, typename, like, seed, "random_sample")


def randn(*size, typename=None, like=None, seed=None):
    """Draw standard normal samples, or unit-variance complex samples with a complex prototype.

    Example: randn(3, 2, seed=16)
    """
    return _sample(size, typename, like, seed, "standard_normal")


def randi(imax, *size, typename=None, like=None, seed=None):
    """Draw random integers from 1 through imax or from inclusive bounds [imin, imax].

    A single size creates a square matrix. Choose a floating-point or built-in integer type.

    Example: randi([-4, 4], 2, 5, 'int8', seed=27)
    """
    bounds = _entries(imax, "Range")
    if len(bounds) == 1:
        lower, upper = 1, _integer(bounds[0], 1, "Upper bound")
    elif len(bounds) == 2:
        lower, upper = (_signed_integer(x, "Bound") for x in bounds)
    else:
        raise ValueError("Use an upper bound or a pair of inclusive bounds")
    shape, dtype = _dimensions(size, typename, like, integer=True)
    if dtype.kind == "f":
        exact = 2**(np.finfo(dtype).nmant + 1)
        low_limit, high_limit = -exact, exact
    else:
        limits = np.iinfo(dtype)
        low_limit, high_limit = limits.min, limits.max
    # Use a signed sampling domain that admits an exclusive upper bound.
    if not max(-2**53, low_limit) <= lower <= upper <= min(2**53, high_limit):
        raise ValueError("Integer bounds must fit the supported exact range and output type")
    count = prod(shape)
    draws = _generator(seed).randint(lower, upper + 1, size=count, dtype=np.int64)
    return draws.astype(dtype, copy=False).reshape(shape, order="F")[()]


def randperm(n, k=None, *, seed=None):
    """Return a random row of k distinct 1-based integers from 1 through n.

    With no k, permute the entire range. The optional seed uses a local stream.

    Example: randperm(10, 4, seed=5)
    """
    n = _integer(n, 0, "Length")
    k = n if k is None else _integer(k, 0, "Count")
    if k > n or n > 2**53:
        raise ValueError("Count must not exceed length, and length must fit in flintmax")
    return _permutation(_generator(seed), n, k)


def _permutation(generator, n, k):
    if k * 3 >= n:
        return generator.permutation(n)[:k] + 1
    # Partial Fisher–Yates with a sparse map uses O(k) memory.
    swaps = {}
    result = np.empty(k, dtype=np.int64)
    for i in range(k):
        j = generator.randint(i, n)
        result[i] = swaps.get(j, j) + 1
        left = swaps.pop(i, i)
        if j != i:
            swaps[j] = left
    return result
