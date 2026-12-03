from typing import Any, Literal

import jax.numpy as jnp
from pydantic import Field, model_validator

import om4.api as om


class CDFComp(om.JaxExplicitComp):
    """
    Component class to calculate the differentiable confidence interval.

    The interval end is the ``1 - alpha/2`` (upper tail) or ``alpha/2`` (lower tail)
    quantile of each epistemic curve of ``f_sampled``; with epistemic uncertainty the
    max (upper) or min (lower) over the curves is taken.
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
        return data

    @property
    def sig(self) -> float:
        """The cumulative probability of the interval end."""
        return (1 - self.alpha / 2) if self.tail == 'upper' else self.alpha / 2

    def get_self_statics(self):
        return {
            'sig': self.sig, 'tail': self.tail,
            'epistemic_cnt': self.epistemic_cnt, 'aleatory_cnt': self.aleatory_cnt,
        }

    def compute_outputs(self, inputs, outputs, discrete_inputs=None,
                        discrete_outputs=None, statics=None):
        aleat_cnt = statics['aleatory_cnt']
        epist_cnt = statics['epistemic_cnt']
        tail = statics['tail']

        samps = jnp.reshape(inputs['f_sampled'], (-1, aleat_cnt))

        if aleat_cnt != 1:
            cis = jnp.quantile(samps, statics['sig'], axis=1)

            # Mixed uncertainty
            if epist_cnt != 1:
                if tail == 'upper':
                    f_ci = jnp.atleast_1d(jnp.max(cis))
                else:
                    f_ci = jnp.atleast_1d(jnp.min(cis))
            else:  # Pure aleatory
                f_ci = jnp.atleast_1d(cis)
        else:  # Pure epistemic
            if tail == 'upper':
                f_ci = jnp.atleast_1d(jnp.max(samps))
            else:
                f_ci = jnp.atleast_1d(jnp.min(samps))

        outputs['f_ci'] = f_ci
