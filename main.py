"""Factor up to 128 integers (each <= 2^62 - 1) into sorted prime factors.

Strategy, tuned by local measurement:
  * strip prime factors <= 1000 with a single gcd against their primorial
    (one C-level gcd replaces up to 168 trial divisions per number);
  * deterministic Miller-Rabin (bases 2, 7, 61 below 2^32; Sinclair's
    7-base set, proven below 2^64, above that);
  * perfect-square check via isqrt, so prime squares never reach rho;
  * a Pollard p-1 stage (bound 8000) before rho: one C-level pow() modulo
    the group product catches the ~30% of hard semiprimes whose smaller
    factor p has 8000-smooth p-1, measured ~22% faster overall than rho
    alone on 200 hard/medium semiprimes;
  * Pollard-Brent for the remaining composites, run simultaneously on
    groups of up to 5 numbers through their product modulus (CRT packing):
    one big-int iteration advances the rho sequence modulo every number in
    the group at once, which measured ~15% faster than factoring the hard
    semiprimes one by one.  Batched gcd (batch 128) with the product of
    differences reduced modulo N only every 8 steps, and the Brent advance
    phase unrolled by 8.
  * repeated inputs are factored once and cached.
"""

import os
import sys
from math import gcd, isqrt, prod


def _primes_upto(limit):
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i :: i] = b"\x00" * len(sieve[i * i :: i])
    return [i for i in range(limit + 1) if sieve[i]]


_SMALL_PRIMES = _primes_upto(1000)
_PRIMORIAL = prod(_SMALL_PRIMES)

# Sinclair's bases: deterministic for n < 2^64.
_BASES_64 = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
# Bases 2, 7, 61 are deterministic for n < 2^32.
_BASES_32 = (2, 7, 61)


def is_prime(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in _BASES_32 if n < 4294967296 else _BASES_64:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def strip_small(n, out):
    """Append prime factors <= 1000 of n to out; return the remainder."""
    g = gcd(n, _PRIMORIAL)
    if g == 1:
        return n
    for p in _SMALL_PRIMES:
        if p * p > g:
            break
        if g % p == 0:
            while n % p == 0:
                n //= p
                out.append(p)
            while g % p == 0:
                g //= p
            if g == 1:
                return n
    if g > 1:
        # What is left of g is prime: every prime factor of g is <= 1000,
        # and any composite remainder would have a factor <= sqrt(g)
        # that the loop above would already have removed.
        while n % g == 0:
            n //= g
            out.append(g)
    return n


def combined_brent(vals):
    """Find one proper factor of each composite in vals.

    Runs a single Brent rho sequence modulo N = prod(vals); reducing the
    sequence modulo any one value gives exactly the sequence that value
    would have had on its own (same polynomial y -> y*y + 1, same start).
    When the batched gcd exposes a factor of some values, those values
    leave the group and the sequence continues modulo the smaller product
    (the new modulus divides the old one, so x and y just reduce).
    Returns a list parallel to vals: a proper factor, or None for a value
    this polynomial failed on (caller falls back to a fresh polynomial).
    """
    result = [None] * len(vals)
    alive = list(range(len(vals)))
    modulus = prod(vals)
    y = 2
    r = 1
    q = 1
    while alive and r <= 262144:
        x = y
        i = 0
        while i + 8 <= r:
            y = (y * y + 1) % modulus
            y = (y * y + 1) % modulus
            y = (y * y + 1) % modulus
            y = (y * y + 1) % modulus
            y = (y * y + 1) % modulus
            y = (y * y + 1) % modulus
            y = (y * y + 1) % modulus
            y = (y * y + 1) % modulus
            i += 8
        while i < r:
            y = (y * y + 1) % modulus
            i += 1
        k = 0
        while k < r and alive:
            ys = y
            lim = 128 if r - k > 128 else r - k
            i = 0
            while i + 8 <= lim:
                y = (y * y + 1) % modulus
                d1 = x - y
                y = (y * y + 1) % modulus
                d2 = x - y
                y = (y * y + 1) % modulus
                d3 = x - y
                y = (y * y + 1) % modulus
                d4 = x - y
                y = (y * y + 1) % modulus
                d5 = x - y
                y = (y * y + 1) % modulus
                d6 = x - y
                y = (y * y + 1) % modulus
                d7 = x - y
                y = (y * y + 1) % modulus
                q = q * d1 * d2 * d3 * d4 * d5 * d6 * d7 * (x - y) % modulus
                i += 8
            while i < lim:
                y = (y * y + 1) % modulus
                q = q * (x - y) % modulus
                i += 1
            g = gcd(q, modulus)
            k += 128
            if g > 1:
                remaining = []
                for idx in alive:
                    mod = vals[idx]
                    gi = gcd(g, mod)
                    if gi == 1:
                        remaining.append(idx)
                    elif gi < mod:
                        result[idx] = gi
                    else:
                        # The whole value divides the batch product; replay
                        # the batch modulo this value alone to isolate a
                        # proper factor (usually the two prime factors were
                        # hit at different steps of the same batch).
                        yy = ys % mod
                        xx = x % mod
                        for _ in range(lim):
                            yy = (yy * yy + 1) % mod
                            gg = gcd(xx - yy, mod)
                            if 1 < gg < mod:
                                result[idx] = gg
                                break
                            if gg == mod:
                                break
                alive = remaining
                q = 1
                if alive:
                    modulus = prod(vals[idx] for idx in alive)
                    x %= modulus
                    y %= modulus
        r <<= 1
    return result


_P_MINUS_1_EXPONENT = None


def p_minus_1_exponent():
    """lcm(1..8000), built lazily from prime powers (only if rho pool runs)."""
    global _P_MINUS_1_EXPONENT
    if _P_MINUS_1_EXPONENT is None:
        exponent = 1
        for p in _primes_upto(8000):
            power = p
            while power * p <= 8000:
                power *= p
            exponent *= power
        _P_MINUS_1_EXPONENT = exponent
    return _P_MINUS_1_EXPONENT


def brent_single(n):
    """Plain Pollard-Brent on one composite, retrying fresh polynomials.

    Only used when the combined run fails on a value, so clarity beats
    micro-optimisation here; the retry loop guarantees termination in
    practice for n <= 2^62.
    """
    c = 1
    while True:
        y = 2
        r = 1
        q = 1
        g = 1
        x = ys = 0
        while g == 1 and r <= 262144:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                lim = 128 if r - k > 128 else r - k
                for _ in range(lim):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += 128
            r <<= 1
        if g == n:
            while True:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
                if g > 1:
                    break
        if 1 < g < n:
            return g
        c += 1


def factorize_all(xs):
    """Return a list of sorted prime-factor lists, parallel to xs."""
    slot_of = {}
    uniq = []
    for value in xs:
        if value not in slot_of:
            slot_of[value] = len(uniq)
            uniq.append(value)
    factors = [[] for _ in uniq]
    pending = []  # (slot, composite remainder) waiting for rho

    def classify(slot, m):
        root = isqrt(m)
        if root * root == m:
            classify(slot, root)
            classify(slot, root)
        elif is_prime(m):
            factors[slot].append(m)
        else:
            pending.append((slot, m))

    for slot, value in enumerate(uniq):
        if value > 1:
            rest = strip_small(value, factors[slot])
            if rest > 1:
                classify(slot, rest)

    while pending:
        # Hardest-looking first, split into balanced groups of at most 5
        # so the combined-modulus packing stays in its measured sweet spot.
        pending.sort(key=lambda item: item[1], reverse=True)
        groups = (len(pending) + 4) // 5
        base, extra = divmod(len(pending), groups)
        round_pending = pending
        pending = []
        start = 0
        for gi in range(groups):
            size = base + (1 if gi < extra else 0)
            group = round_pending[start : start + size]
            start += size
            if group[0][1] > 1 << 46:
                # Pollard p-1 stage on the whole group at once: reducing
                # 2^E modulo any one value gives that value's own stage.
                stage = pow(2, p_minus_1_exponent(),
                            prod(value for _, value in group)) - 1
                rest = []
                for slot, value in group:
                    factor = gcd(stage, value)
                    if 1 < factor < value:
                        classify(slot, factor)
                        classify(slot, value // factor)
                    else:
                        rest.append((slot, value))
                group = rest
            if not group:
                continue
            found = combined_brent([value for _, value in group])
            for (slot, value), factor in zip(group, found):
                if factor is None:
                    factor = brent_single(value)
                classify(slot, factor)
                classify(slot, value // factor)

    for slot_factors in factors:
        slot_factors.sort()
    return [factors[slot_of[value]] for value in xs]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or os.environ.get("INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or os.environ.get("OUTPUT_DIR") or "/output"
    data = None
    stem = None
    try:
        names = sorted(name for name in os.listdir(in_dir) if name.endswith(".in"))
    except OSError:
        names = []
    if names:
        stem = names[0][:-3]
        with open(os.path.join(in_dir, names[0]), "rb") as handle:
            data = handle.read()
    else:
        data = sys.stdin.buffer.read()

    numbers = list(map(int, data.split()))
    if numbers:
        count = numbers[0]
        xs = numbers[1 : 1 + count]
    else:
        xs = []
    text = "".join(
        " ".join(map(str, factor_list)) + "\n" for factor_list in factorize_all(xs)
    )

    if stem is not None:
        try:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, stem + ".out"), "w") as handle:
                handle.write(text)
            return
        except OSError:
            pass
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
