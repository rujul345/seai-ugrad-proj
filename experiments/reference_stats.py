from math import sqrt
import numpy as np

# Check if two groups have similar means
def cohen(xs, ys, d=0.35):
    a = np.array(xs)
    b = np.array(ys)

    mean_diff = abs(a.mean() - b.mean())

    pooled = ((len(a)-1)*a.var(ddof=1) +
              (len(b)-1)*b.var(ddof=1)) / (len(a)+len(b)-2)

    return mean_diff <= d * sqrt(pooled)


# Check if values in one group tend to be larger
def cliffs(xs, ys, d=0.197):
    gt = 0
    lt = 0

    for x in xs:
        for y in ys:
            if x > y:
                gt += 1
            elif x < y:
                lt += 1

    return abs(gt - lt) / (len(xs) * len(ys)) <= d


# Compare the distributions of two groups
def ks(xs, ys, a=1.36):
    xs = sorted(xs)
    ys = sorted(ys)

    n = len(xs)
    m = len(ys)

    i = 0
    j = 0
    d = 0

    while i < n and j < m:
        v = min(xs[i], ys[j])

        while i < n and xs[i] <= v:
            i += 1

        while j < m and ys[j] <= v:
            j += 1

        d = max(d, abs(i/n - j/m))

    return d <= a * sqrt((n+m)/(n*m))


# Return True if the groups are similar
def same(xs, ys, eps=0.35):
    xs = sorted(xs)
    ys = sorted(ys)

    return (
        cliffs(xs, ys)
        and ks(xs, ys)
        and cohen(xs, ys, d=eps)
    )