import om4.api as om


class MeanPlusVarComp(om.ExplicitComponent):
    """``mean_plus_var = mean + variance`` (the variance, not the standard deviation)."""

    inputs: dict[str, om.InputVar] = {
        'mean': om.InputVar(shape=(1,)),
        'variance': om.InputVar(shape=(1,)),
    }
    outputs: dict[str, om.OutputVar] = {
        'mean_plus_var': om.OutputVar(shape=(1,)),
    }
    partials: list[om.PartialsSpec] = [
        om.PartialsSpec(of='mean_plus_var', wrt='mean', val=1.0),
        om.PartialsSpec(of='mean_plus_var', wrt='variance', val=1.0),
    ]

    def compute_outputs(self, inputs, outputs):
        outputs['mean_plus_var'] = inputs['mean'] + inputs['variance']
