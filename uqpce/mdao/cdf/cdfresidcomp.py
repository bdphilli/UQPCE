from typing import Any, Literal

import jax.numpy as jnp
from pydantic import Field, model_validator

import om4.api as om


def act_tanh(x, mu=1.0e-2, z=0.0, a=-1.0, b=1.0):
    """
    Smooth step from ``a`` (x << z) to ``b`` (x >> z) of width ``mu``.

    Same definition as ``openmdao.jax_funcs.act_tanh`` in OpenMDAO 3, which OM4 does
    not provide.
    """
    dy = b - a
    tanh_term = jnp.tanh((x - z) / mu)
    return 0.5 * dy * (1.0 + tanh_term) + a


class CDFResidComp(om.JaxExplicitComp):
    """
    Component class to calculate the residual between the current tanh function
    evaluation sum and the confidence-interval-based value that it is desired
    to be.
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
        total = epist_cnt * int(data['aleatory_cnt'])
        data['inputs'] = {
            'samples': om.InputVar(shape=(total,)),
            'f_ci': om.InputVar(shape=(epist_cnt,)),
        }
        data['outputs'] = {'ci_resid': om.OutputVar(shape=(epist_cnt,))}
        return data

    @property
    def sig(self) -> float:
        """The cumulative probability of the interval end."""
        return (1 - self.alpha / 2) if self.tail == 'upper' else self.alpha / 2

    def get_self_statics(self):
        return {
            'sig': self.sig, 'tanh_omega': self.tanh_omega,
            'aleatory_cnt': self.aleatory_cnt, 'sample_ref0': self.sample_ref0,
            'sample_ref': self.sample_ref,
        }

    def compute_outputs(self, inputs, outputs, discrete_inputs=None,
                        discrete_outputs=None, statics=None):
        sample_ref0 = statics['sample_ref0']
        sample_ref = statics['sample_ref']
        aleat_cnt = statics['aleatory_cnt']

        f_sampled = (inputs['samples'] - sample_ref0) / sample_ref
        f_ci = (inputs['f_ci'] - sample_ref0) / sample_ref

        x = jnp.transpose(jnp.reshape(f_sampled, (-1, aleat_cnt)))
        dlt = jnp.transpose(act_tanh(x, mu=statics['tanh_omega'], z=f_ci, a=1, b=0))

        outputs['ci_resid'] = (jnp.sum(dlt, axis=1) / aleat_cnt) - statics['sig']
