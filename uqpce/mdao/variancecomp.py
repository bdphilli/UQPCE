from typing import Any

import numpy as np
from pydantic import Field, model_validator

import om4.api as om
from om4.utils.types import FloatNpArray


class VarianceComp(om.ExplicitComponent):
    """PCE variance: ``sum_{i>0} norm_sq[i] * matrix_coeffs[i]**2``."""

    norm_sq: FloatNpArray = Field(
        description='The norm squared of each PCE term, shape (term_cnt,) or (term_cnt, 1).'
    )

    @model_validator(mode='before')
    @classmethod
    def _build_vars(cls, data: Any) -> Any:
        if not isinstance(data, dict) or 'norm_sq' not in data:
            return data

        term_cnt = np.asarray(data['norm_sq']).size

        data['inputs'] = {'matrix_coeffs': om.InputVar(shape=(term_cnt,))}
        data['outputs'] = {'variance': om.OutputVar(shape=(1,))}
        data['partials'] = [om.PartialsSpec(of='variance', wrt='matrix_coeffs')]
        return data

    def compute_outputs(self, inputs, outputs):
        coeffs = inputs['matrix_coeffs']
        norm_sq = self.norm_sq.ravel()
        outputs['variance'] = np.sum(norm_sq[1:] * coeffs[1:] ** 2)

    def compute_partials(self, inputs, partials):
        coeffs = inputs['matrix_coeffs']
        norm_sq = self.norm_sq.ravel()
        deriv = np.zeros((1, coeffs.size), dtype=coeffs.dtype)
        deriv[0, 1:] = 2.0 * coeffs[1:] * norm_sq[1:]
        partials['variance', 'matrix_coeffs'] = deriv
