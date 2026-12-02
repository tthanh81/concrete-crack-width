"""Unchanged summary and CCR functions from supplied analyze.py."""
import numpy as np
def summary(x):
    x = np.asarray(x, float)
    return dict(n=len(x), mean=x.mean(), median=np.median(x), sd=x.std(ddof=1) if len(x) > 1 else np.nan, q05=np.quantile(x, 0.05), q25=np.quantile(x, 0.25), q75=np.quantile(x, 0.75), q95=np.quantile(x, 0.95), q99=np.quantile(x, 0.99), min=x.min(), max=x.max())

def ccr(w0, wt):
    a, b = np.broadcast_arrays(np.asarray(w0, float), np.asarray(wt, float))
    out = np.full(a.shape, np.nan)
    np.divide(100 * (a - b), a, out=out, where=a > 0)
    return out
