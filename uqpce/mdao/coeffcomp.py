from typing import Any

import numpy as np
from numpy.linalg import solve
from pydantic import Field, model_validator

import om4.api as om
from om4.utils.types import FloatNpArray


class CoefficientsComp(om.ExplicitComponent):
    """
    Least-squares PCE coefficients of a response vector.

    ``matrix_coeffs = (Psi^T Psi)^-1 Psi^T responses`` and ``mean = matrix_coeffs[0]``,
    where ``Psi`` is ``var_basis``. Both outputs are linear in ``responses``, so the
    partials are constant and declared once.
    """

    var_basis: FloatNpArray = Field(
        description='The evaluated variable basis, shape (resp_cnt, term_cnt).'
    )

    @model_validator(mode='before')
    @classmethod
    def _build_vars(cls, data: Any) -> Any:
        if not isinstance(data, dict) or 'var_basis' not in data:
            return data

        var_basis = np.asarray(data['var_basis'], dtype=float)
        resp_cnt, term_cnt = var_basis.shape
        dcoeff = np.linalg.solve(var_basis.T @ var_basis, var_basis.T)

        data['inputs'] = {'responses': om.InputVar(shape=(resp_cnt,))}
        data['outputs'] = {
            'matrix_coeffs': om.OutputVar(shape=(term_cnt,)),
            'mean': om.OutputVar(shape=(1,)),
        }
        data['partials'] = [
            om.PartialsSpec(of='matrix_coeffs', wrt='responses', val=dcoeff),
            om.PartialsSpec(of='mean', wrt='responses', val=dcoeff[0:1, :]),
        ]
        return data

    def compute_outputs(self, inputs, outputs):
        var_basis = self.var_basis
        coeffs = solve(var_basis.T @ var_basis, var_basis.T @ inputs['responses'])
        outputs['matrix_coeffs'] = coeffs
        outputs['mean'] = coeffs[0]
