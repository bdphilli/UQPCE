from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator

import om4.api as om


def _quantile_weights(samps, q):
    """
    Linear-interpolation quantile of each row of ``samps`` and its gradient.

    Matches ``numpy.quantile(..., method='linear')``. Rows are ordered by their real
    part, so the value (and therefore complex step) passes through the two samples
    that bracket the quantile. Returns ``(values, lo_idx, hi_idx, w_lo, w_hi)`` with
    indices into each row: ``value = w_lo * row[lo_idx] + w_hi * row[hi_idx]``.
    """
    n = samps.shape[1]
    order = np.argsort(samps.real, axis=1)
    h = (n - 1) * q
    lo = int(np.floor(h))
    hi = min(lo + 1, n - 1)
    frac = h - lo
    lo_idx = order[:, lo]
    hi_idx = order[:, hi]
    rows = np.arange(samps.shape[0])
    values = (1.0 - frac) * samps[rows, lo_idx] + frac * samps[rows, hi_idx]
    return values, lo_idx, hi_idx, 1.0 - frac, frac


class CDFComp(om.ExplicitComponent):
    """
    Component class to calculate the differentiable confidence interval.

    The interval end is the ``1 - alpha/2`` (upper tail) or ``alpha/2`` (lower tail)
    quantile (linear interpolation, as ``numpy.quantile``) of each epistemic curve of
    ``f_sampled``; with epistemic uncertainty the max (upper) or min (lower) over the
    curves is taken. With one aleatory sample per curve it is the max or min sample.

    The OpenMDAO 3 version was a JAX component. Its Jacobian is one dense row, and
    OM4's JAX sparsity detection (asdex greedy coloring) scales with the square of the
    row length, which takes minutes at the 1e5-1e6 resampled points UQPCE uses. The
    gradient of a quantile is two interpolation weights, so it is written out here.
    """

    vec_size: int | None = Field(default=None, description='Number of resampled points.')
    # The probability of the response is greater than the 1-alpha value
    # i.e. alpha=0.05 corresponds to the cumulative probability of 95%
    alpha: float = Field(
        default=0.05, description='Single-sided upper confidence interval of (1-alpha)'
    )
    aleatory_cnt: int = Field(description='Number of aleatory samples.')
    epistemic_cnt: int = Field(description='Number of epistemic samples.')
    tail: Literal['lower', 'upper'] = Field(description='Which tail of the interval.')

    @model_validator(mode='before')
    @classmethod
    def _build_vars(cls, data: Any) -> Any:
        if not isinstance(data, dict) or 'aleatory_cnt' not in data:
            return data

        total = int(data['epistemic_cnt']) * int(data['aleatory_cnt'])
        data['inputs'] = {'f_sampled': om.InputVar(shape=(total,))}
        data['outputs'] = {'f_ci': om.OutputVar(shape=(1,))}
        data['partials'] = [om.PartialsSpec(of='f_ci', wrt='f_sampled')]
        return data

    @property
    def sig(self) -> float:
        """The cumulative probability of the interval end."""
        return (1 - self.alpha / 2) if self.tail == 'upper' else self.alpha / 2

    def _ci(self, f_sampled):
        """Return the interval end and its gradient with respect to ``f_sampled``."""
        aleat_cnt = self.aleatory_cnt
        samps = np.reshape(f_sampled, (-1, aleat_cnt))
        pick = np.argmax if self.tail == 'upper' else np.argmin
        deriv = np.zeros(f_sampled.size)

        if aleat_cnt != 1:
            cis, lo_idx, hi_idx, w_lo, w_hi = _quantile_weights(samps, self.sig)
            # Pure aleatory has one curve; mixed takes the max/min over the curves.
            curve = int(pick(cis.real))
            offset = curve * aleat_cnt
            deriv[offset + lo_idx[curve]] += w_lo
            deriv[offset + hi_idx[curve]] += w_hi
            return cis[curve], deriv
        else:  # Pure epistemic
            idx = int(pick(f_sampled.real))
            deriv[idx] = 1.0
            return f_sampled[idx], deriv

    def compute_outputs(self, inputs, outputs):
        outputs['f_ci'] = self._ci(inputs['f_sampled'])[0]

    def compute_partials(self, inputs, partials):
        partials['f_ci', 'f_sampled'] = self._ci(inputs['f_sampled'].real)[1][np.newaxis, :]
