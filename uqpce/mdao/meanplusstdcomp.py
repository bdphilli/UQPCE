import numpy as np
from pydantic import Field

import om4.api as om


class MeanPlusStdComp(om.ExplicitComponent):
    """``std = variance**0.5`` and ``mean_plus_std = mean + std_factor * std``."""

    std_factor: float = Field(
        default=1.0, description='The multiplier on the standard deviation.'
    )

    inputs: dict[str, om.InputVar] = {
        'mean': om.InputVar(shape=(1,)),
        'variance': om.InputVar(shape=(1,)),
    }
    outputs: dict[str, om.OutputVar] = {
        'std': om.OutputVar(shape=(1,)),
        'mean_plus_std': om.OutputVar(shape=(1,)),
    }
    partials: list[om.PartialsSpec] = [
        om.PartialsSpec(of='mean_plus_std', wrt='mean', val=1.0),
        om.PartialsSpec(of=['std', 'mean_plus_std'], wrt='variance'),
    ]

    def compute_outputs(self, inputs, outputs):
        std = np.sqrt(inputs['variance'])
        outputs['std'] = std
        outputs['mean_plus_std'] = inputs['mean'] + self.std_factor * std

    def compute_partials(self, inputs, partials):
        dstd_dvar = 0.5 / np.sqrt(inputs['variance'])
        partials['std', 'variance'] = dstd_dvar
        partials['mean_plus_std', 'variance'] = self.std_factor * dstd_dvar
