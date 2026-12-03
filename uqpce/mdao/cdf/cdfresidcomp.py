from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator

import om4.api as om


def act_tanh(x, mu=1.0e-2, z=0.0, a=-1.0, b=1.0):
    """
    Smooth step from ``a`` (x << z) to ``b`` (x >> z) of width ``mu``.

    Same definition as ``openmdao.jax_funcs.act_tanh`` in OpenMDAO 3, in numpy
    (complex-step safe).
    """
    dy = b - a
    tanh_term = np.tanh((x - z) / mu)
    return 0.5 * dy * (1.0 + tanh_term) + a


class CDFResidComp(om.ExplicitComponent):
    """
    Component class to calculate the residual between the current tanh function
    evaluation sum and the confidence-interval-based value that it is desired
    to be.

    ``ci_resid[j] = mean_i act_tanh(x_ij; z=f_ci[j]) - sig`` over the aleatory samples
    ``i`` of epistemic curve ``j``, with ``a=1, b=0`` so the tanh counts the samples
    below ``f_ci`` (a smoothed empirical CDF). Samples and ``f_ci`` are scaled by
    ``(v - sample_ref0) / sample_ref`` first.

    Written with numpy and analytic partials rather than as a JAX component, for the
    same reason as ``CDFComp``: OM4's JAX sparsity detection is too slow at UQPCE's
    resample sizes.
    """

    vec_size: int | None = Field(default=None, description='Number of resampled points.')
    # The probability of the response is greater than the 1-alpha value
    # i.e. alpha=0.05 corresponds to the cumulative probability of 95%
    alpha: float = Field(
        default=0.05, description='Single-sided upper confidence interval of (1-alpha)'
    )
    tanh_omega: float = Field(default=1e-6, description='Width of the tanh step.')
    aleatory_cnt: int = Field(description='Number of aleatory samples.')
    epistemic_cnt: int = Field(description='Number of epistemic samples.')
    tail: Literal['lower', 'upper'] = Field(description='Which tail of the interval.')
    sample_ref0: float = Field(default=0.0, description='Reference scale for 0 of the sample data')
    sample_ref: float = Field(default=1.0, description='Reference scale for 1 of the sample data')

    @model_validator(mode='before')
    @classmethod
    def _build_vars(cls, data: Any) -> Any:
        if not isinstance(data, dict) or 'aleatory_cnt' not in data:
            return data

        epist_cnt = int(data['epistemic_cnt'])
        aleat_cnt = int(data['aleatory_cnt'])
        total = epist_cnt * aleat_cnt
        data['inputs'] = {
            'samples': om.InputVar(shape=(total,)),
            'f_ci': om.InputVar(shape=(epist_cnt,)),
        }
        data['outputs'] = {'ci_resid': om.OutputVar(shape=(epist_cnt,))}
        # Residual j depends on the samples of curve j and on f_ci[j] only.
        data['partials'] = [
            om.PartialsSpec(
                of='ci_resid', wrt='samples',
                rows=np.repeat(np.arange(epist_cnt), aleat_cnt), cols=np.arange(total),
            ),
            om.PartialsSpec(
                of='ci_resid', wrt='f_ci',
                rows=np.arange(epist_cnt), cols=np.arange(epist_cnt),
            ),
        ]
        return data

    @property
    def sig(self) -> float:
        """The cumulative probability of the interval end."""
        return (1 - self.alpha / 2) if self.tail == 'upper' else self.alpha / 2

    def _scaled(self, inputs):
        ref0, ref = self.sample_ref0, self.sample_ref
        x = np.reshape((inputs['samples'] - ref0) / ref, (-1, self.aleatory_cnt))
        z = (inputs['f_ci'] - ref0) / ref
        return x, z

    def compute_outputs(self, inputs, outputs):
        x, z = self._scaled(inputs)
        dlt = act_tanh(x, mu=self.tanh_omega, z=z[:, np.newaxis], a=1, b=0)
        outputs['ci_resid'] = (np.sum(dlt, axis=1) / self.aleatory_cnt) - self.sig

    def compute_partials(self, inputs, partials):
        x, z = self._scaled(inputs)
        mu = self.tanh_omega
        # d act_tanh / dx with a=1, b=0 is -0.5 * sech^2((x - z) / mu) / mu
        sech2 = 1.0 - np.tanh((x - z[:, np.newaxis]) / mu) ** 2
        d_dx = -0.5 * sech2 / mu / self.aleatory_cnt / self.sample_ref
        partials['ci_resid', 'samples'] = d_dx.ravel()
        partials['ci_resid', 'f_ci'] = -np.sum(d_dx, axis=1)
