from typing import Any

import numpy as np
from pydantic import Field, model_validator

import om4.api as om
from om4.utils.types import FloatNpArray


class ResampleComp(om.ExplicitComponent):
    """Evaluate the PCE surrogate at the resampled points: ``resampled_var_basis @ coeffs``."""

    resampled_var_basis: FloatNpArray = Field(
        description='The evaluated resampled variable basis, shape (resamp_cnt, term_cnt).'
    )

    @model_validator(mode='before')
    @classmethod
    def _build_vars(cls, data: Any) -> Any:
        if not isinstance(data, dict) or 'resampled_var_basis' not in data:
            return data

        basis = np.asarray(data['resampled_var_basis'], dtype=float)
        resamp_cnt, term_cnt = basis.shape

        data['inputs'] = {'matrix_coeffs': om.InputVar(shape=(term_cnt,))}
        data['outputs'] = {'resampled_responses': om.OutputVar(shape=(resamp_cnt,))}
        data['partials'] = [
            om.PartialsSpec(of='resampled_responses', wrt='matrix_coeffs', val=basis)
        ]
        return data

    def compute_outputs(self, inputs, outputs):
        outputs['resampled_responses'] = self.resampled_var_basis @ inputs['matrix_coeffs']
