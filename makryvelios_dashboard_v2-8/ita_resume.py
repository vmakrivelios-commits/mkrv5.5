"""Private per-solve checkpoints for the explicitly scoped ITA-RW candidate.

Only successful, numerically checked optima are persisted. A replay must match
the exact numerical problem, method and ordinal, and pass the same checks.
No fallback solver, tolerance changes, or inferred projects are introduced.
"""
import hashlib
import math
import numpy as np


class SlicePaused(Exception):
    """The next uncached solve would exceed the current execution slice."""


def supported_plan(plan):
    """Limit the new path to a single native RW analysis, not other articles."""
    analyses = plan.get('analyses', [])
    if len(analyses) != 1 or analyses[0].get('method') != 'ita_advanced':
        return False
    methods = analyses[0].get('params', {}).get('methods', {})
    return (isinstance(methods, dict) and set(methods) == {'S1', 'S8', 'S9', 'H'}
            and all(isinstance(v,dict) for v in methods.values())
            and 'alternative_optima_project_ids' not in methods['S1'])


def problem_signature(c, M, L, U, lb, ub, ints, seconds):
    h = hashlib.sha256(b'ITA-RW-solve-v1')
    for arr in (c, np.asarray(M.shape), M.data, M.indices, M.indptr,
                L, U, lb, ub, ints, np.asarray([seconds, 0.])):
        a = np.ascontiguousarray(arr)
        h.update(str(a.shape).encode()+b'|'+a.dtype.str.encode()+b'|')
        h.update(a.tobytes())
    return h.hexdigest()


class SolveJournal:
    """One budget per batch, shared across method models and permutations."""
    def __init__(self, storage, max_new):
        if type(max_new) is not int or max_new not in (1, 5, 10):
            raise ValueError('Slice must contain 1, 5 or 10 newly verified solves')
        self.storage = storage
        self.limit = max_new
        self.new = 0

    def method(self, key):
        ordinal = 0
        def step(signature, compute, verify):
            nonlocal ordinal
            ordinal += 1
            name = f'{key}_solve_{ordinal:06d}'
            receipt = self.storage(name, None)
            if receipt is not None:
                if (receipt.get('signature') != signature or
                    receipt.get('method') != key or receipt.get('ordinal') != ordinal):
                    raise ValueError('Cached solve problem/order mismatch')
                x, rec = verify(receipt['x'], receipt['log'])
                return x, rec
            if self.new >= self.limit:
                raise SlicePaused('Execution slice complete; download private checkpoint')
            raw, rec = compute()
            x, rec = verify(raw, rec)
            self.storage(name, {'signature': signature, 'method': key,
                                'ordinal': ordinal, 'x': x.tolist(), 'log': rec})
            self.new += 1
            return x, rec
        return step


def verify_optimum(raw, log, c, M, L, U, lb, ub, ints):
    """Replay checks exact input fingerprint plus optimal status and feasibility.

    The stored solver certificate is trusted only as a result from this private
    run, not a proof independent of HiGHS or protection against forgery.
    """
    if log.get('status') != 0:
        raise ValueError('Solver not verified optimal: '+str(log.get('message')))
    gap = log.get('gap')
    if gap is not None and (not math.isfinite(gap) or not 0 <= gap <= 1e-8):
        raise ValueError('Solver gap not verified')
    x = np.asarray(raw, dtype=float).copy()
    if x.shape != c.shape or not np.isfinite(x).all():
        raise ValueError('Invalid optimum vector')
    binary = ints == 1
    if np.any(np.abs(x[binary]-np.rint(x[binary])) > 1e-6):
        raise ValueError('Independent integrality check failed')
    x[binary] = np.rint(x[binary])
    y = M @ x
    if not (np.all(y >= L-1e-7) and np.all(y <= U+1e-7)
            and np.all(x >= lb-1e-7) and np.all(x <= ub+1e-7)):
        raise ValueError('Independent feasibility check failed')
    value = float(c @ x)
    obj = log.get('objective')
    dual = log.get('dual_bound')
    if obj is None or not math.isfinite(obj) or not math.isclose(value, obj, rel_tol=1e-8, abs_tol=1e-7):
        raise ValueError('Independent objective check failed')
    if dual is not None and (not math.isfinite(dual) or not math.isclose(value, dual, rel_tol=1e-8, abs_tol=1e-7)):
        raise ValueError('Dual bound does not reconcile with optimum')
    return x, dict(log)
