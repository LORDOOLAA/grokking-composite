"""Song & Ye (arXiv 2605.09724 v3) fitted timescale laws and parameter counts.

Constants are the window-fit values quoted in Section 3.3 of this paper
(rounded as printed there). Nothing here is fitted by us.
  T_gen = A * n**a * P**(-b)
  T_mem = B * exp(gamma * f),   f = K / (C * P)
  K     = alpha * N_full * log2(n + 2)
  P     = 32 d^2 + (2 n + 9) d      (paper eq. 12, depth 2, 1 head)
N_full is n(n-1) for division (prime n) and n*n for multiplication.
"""
import math

A, a, b, B, GAMMA = 8.02e8, -0.452, 1.11, 2.94, 15.5
C = 0.784933          # bits per parameter (affine slope, paper A.4)
ALPHA = 0.5
PAPER_MEDIAN_LOG_RESIDUAL = -0.170   # median log10(P_onset / P_cross), Table 1


def n_full(n, op):
    return n * (n - 1) if op == '/' else n * n


def n_train(n, op, alpha=ALPHA):
    return int(alpha * n_full(n, op))          # matches repo compute_dataset_size_bits


def K_bits(n, op, alpha=ALPHA):
    return alpha * n_full(n, op) * math.log2(n + 2)


def params(d, n):
    return 32 * d * d + (2 * n + 9) * d


def width_for_params(P, n):
    """Real-valued width d with params(d, n) == P."""
    c = 2 * n + 9
    return (-c + math.sqrt(c * c + 128 * P)) / 64.0


def log10_cross_law(n, op='/', lo=3.0, hi=8.0, steps=5000):
    """Lower (smallest-P) intersection of the two fitted laws, log10 P.
    Returns None if the laws do not intersect."""
    k = K_bits(n, op)

    def h(lp10):
        P = 10 ** lp10
        lg = math.log(A) + a * math.log(n) - b * math.log(P)
        lm = math.log(B) + GAMMA * k / (C * P)
        return lg - lm        # >0: generalisation slower than memorisation

    prev_x, prev_h = lo, h(lo)
    for i in range(1, steps + 1):
        x = lo + (hi - lo) * i / steps
        hx = h(x)
        # lower root: h goes from negative (small P, mem slow) to positive? determine by sign change
        if prev_h * hx < 0:
            l, r = prev_x, x
            for _ in range(60):
                m = (l + r) / 2
                if h(l) * h(m) <= 0:
                    r = m
                else:
                    l = m
            return (l + r) / 2
        prev_x, prev_h = x, hx
    return None


def tmem_law(d, n, op='/'):
    """Fitted-law T_mem (epochs) at width d. Used only to decide which random-label runs are worth their cost."""
    P = params(d, n)
    return B * math.exp(GAMMA * K_bits(n, op) / (C * P))


def log10_onset_ref(n, op='/'):
    c = log10_cross_law(n, op)
    return None if c is None else c + PAPER_MEDIAN_LOG_RESIDUAL


if __name__ == '__main__':
    for n in (97, 113, 139, 149, 163):
        c = log10_cross_law(n)
        print(n, 'cross log10P %.3f' % c, 'ref onset %.3f' % (c + PAPER_MEDIAN_LOG_RESIDUAL),
              'd_cross %.1f d_onset %.1f' % (width_for_params(10 ** c, n),
                                              width_for_params(10 ** (c + PAPER_MEDIAN_LOG_RESIDUAL), n)))
