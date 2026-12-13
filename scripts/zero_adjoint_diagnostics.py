"""Serial, opt-in instrumentation; no counters or policy switches in production.

Disabling the exact-zero predicate recovers the original reverse implementation
on the very same retained forward graph. Native entry points are counted, not
individual internal CUDA launches. K2 and Kf share one native VJP entry point.
"""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from nlo_torch.bk import autograd_kernels
from nlo_torch.bk import differentiable as bk


@contextmanager
def reverse_counts(skip_zero=True):
    counters = dict(
        visited=0,
        executed=0,
        skipped=0,
        rhs_recomputations=0,
        k1_forward=0,
        shared_forward=0,
        k1_vjp=0,
        shared_k2_kf_vjp=0,
    )
    predicate, rhs = bk._is_zero_adjoint, bk.derivative_components

    def decide(seed):
        take = predicate(seed) if skip_zero else False
        counters["visited"] += 1
        counters["skipped" if take else "executed"] += 1
        return take

    def recompute(*a, **kw):
        counters["rhs_recomputations"] += 1
        return rhs(*a, **kw)

    def wrap(function, key):
        def counted(*a, **kw):
            counters[key] += 1
            return function(*a, **kw)

        return counted

    # Diagnostic patches are serial and restored even if a measurement fails.
    with ExitStack() as stack:
        stack.enter_context(patch.object(bk, "_is_zero_adjoint", decide))
        stack.enter_context(patch.object(bk, "derivative_components", recompute))
        one, shared = autograd_kernels.modules()
        for module, name, key in (
            (one, "integrals", "k1_forward"),
            (shared, "estimate", "shared_forward"),
            (one, "vjp", "k1_vjp"),
            (shared, "vjp", "shared_k2_kf_vjp"),
        ):
            stack.enter_context(patch.object(module, name, wrap(getattr(module, name), key)))
        yield counters
