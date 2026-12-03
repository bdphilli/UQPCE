from typing import Any

import numpy as np
from pydantic import Field, model_validator

import om4.api as om


class Paraboloid(om.ExplicitComponent):
    """
    Evaluates the equation f(a,b,x,y) = (a*x-3)**2 + a*b*x*y + (b*y+4)**2 - 3
    """

    vec_size: int = Field(description='Number of samples of the uncertain inputs.')

    @model_validator(mode='before')
    @classmethod
    def _build_vars(cls, data: Any) -> Any:
        if not isinstance(data, dict) or 'vec_size' not in data:
            return data

        n = int(data['vec_size'])
        incr = np.arange(n)

        data['inputs'] = {
            # Two uncertain variables of length n
            'uncerta': om.InputVar(val=1.0, shape=(n,)),
            'uncertb': om.InputVar(val=1.0, shape=(n,)),
            # Two design variables
            'desx': om.InputVar(val=1.0, shape=(1,)),
            'desy': om.InputVar(val=1.0, shape=(1,)),
        }
        data['outputs'] = {'f_abxy': om.OutputVar(shape=(n,))}
        data['partials'] = [
            om.PartialsSpec(of='f_abxy', wrt=['desx', 'desy']),
            om.PartialsSpec(of='f_abxy', wrt='uncerta', rows=incr, cols=incr),
            om.PartialsSpec(of='f_abxy', wrt='uncertb', rows=incr, cols=incr),
        ]
        return data

    def compute_outputs(self, inputs, outputs):
        a = inputs['uncerta']
        b = inputs['uncertb']
        x = inputs['desx']
        y = inputs['desy']

        outputs['f_abxy'] = (a*x-3)**2 + a*b*x*y + (b*y+4)**2 - 3

    def compute_partials(self, inputs, partials):
        a = inputs['uncerta']
        b = inputs['uncertb']
        x = inputs['desx']
        y = inputs['desy']

        partials['f_abxy', 'desx'] = 2*a**2*x + a*(-6 + b*y)
        partials['f_abxy', 'desy'] = 8*b + a*b*x + 2*b**2*y
        partials['f_abxy', 'uncerta'] = -6*x + 2*a*x**2 + b*x*y
        partials['f_abxy', 'uncertb'] = 8*y + a*x*y + 2*b*y**2
