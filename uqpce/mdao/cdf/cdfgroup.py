from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator

import om4.api as om

from uqpce.mdao.cdf.cdfresidcomp import CDFResidComp


class CDFGroup(om.Group):
    """
    Confidence interval from a smooth (tanh) CDF, solved for with Newton.

    ``f_ci`` is the value at which the smoothed empirical CDF of each epistemic curve
    of ``f_sampled`` equals the target probability. With epistemic uncertainty the
    per-curve values are aggregated with a KS max (upper) or min (lower) into ``ci``.
    """

    vec_size: int = Field(description='Number of resampled points.')
    alpha: float = Field(
        default=0.05, description='Single-sided upper confidence interval of (1-alpha)'
    )
    tanh_omega: float = Field(default=1e-6, description='Width of the tanh step.')
    tail: Literal['lower', 'upper'] = Field(description='Which tail of the interval.')
    aleatory_cnt: int = Field(description='Number of aleatory samples.')
    epistemic_cnt: int = Field(description='Number of epistemic samples.')
    sample_ref0: float = Field(
        default=0.0,
        description='Scaling parameter. The value in the user-defined units of '
        'this output variable when the scaled value is 0. Default is 0.'
    )
    sample_ref: float = Field(
        default=1.0,
        description='Scaling parameter. The value in the user-defined units of '
        'this output variable when the scaled value is 1. Default is 1.'
    )

    @model_validator(mode='before')
    @classmethod
    def _build_subsystems(cls, data: Any) -> Any:
        if not isinstance(data, dict) or data.get('subsystems'):
            return data

        vec_size = int(data['vec_size'])
        tail = data['tail']
        aleat_cnt = int(data['aleatory_cnt'])
        epist_cnt = int(data['epistemic_cnt'])

        subsystems = {
            'cdf': CDFResidComp(
                vec_size=vec_size, alpha=data.get('alpha', 0.05),
                tanh_omega=data.get('tanh_omega', 1e-6), tail=tail,
                aleatory_cnt=aleat_cnt, epistemic_cnt=epist_cnt,
                sample_ref0=data.get('sample_ref0', 0.0),
                sample_ref=data.get('sample_ref', 1.0),
                promotes_inputs=[('samples', 'f_sampled'), 'f_ci'],
                promotes_outputs=['ci_resid'],
            ),
            'bal': om.BalanceComp(
                balances=[
                    om.BalanceEq(name='f_ci', lhs_name='ci_resid', val=np.ones(epist_cnt))
                ],
                promotes_inputs=['ci_resid'], promotes_outputs=['f_ci'],
            ),
        }
        connections = []

        if vec_size != aleat_cnt:  # epistemic curves: aggregate with KS
            subsystems['ks'] = om.KSComp(
                width=epist_cnt, minimum=(tail == 'lower'), rho=1000.0,
                promotes_outputs=[('KS', 'ci')],
            )
            connections.append(om.Connection(src='f_ci', tgt='ks.g'))

        data['subsystems'] = subsystems
        data['connections'] = connections + list(data.get('connections', []))
        data.setdefault('nonlinear_solver', om.NewtonSolver())
        data.setdefault('linear_solver', om.DirectSolver())
        return data

    def guess_nonlinear(self, inputs, outputs, residuals):
        sig = (1 - self.alpha / 2) if self.tail == 'upper' else self.alpha / 2
        x = np.reshape(inputs['f_sampled'], (-1, self.aleatory_cnt))
        outputs['f_ci'] = np.percentile(x, sig * 100, axis=1)  # find CI of curves
