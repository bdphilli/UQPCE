"""OpenMDAO component for computing Sobol sensitivity indices."""
from typing import Any

import numpy as np
from pydantic import Field, model_validator

import om4.api as om
from om4.utils.types import FloatNpArray
from uqpce.pce._helpers import calc_sobols, create_total_sobols


class SobolComp(om.ExplicitComponent):
    """
    Computes Sobol sensitivity indices using existing UQPCE functions.

    This component wraps uqpce.pce._helpers.calc_sobols() and
    create_total_sobols() to expose Sobol indices as OpenMDAO outputs.

    Individual Sobol indices show the variance contribution of each PCE term.
    Total Sobol indices show the variance contribution of each uncertain variable
    (including interaction effects).

    Mathematical formulation:
        variance = Σ(coeff[i]² × norm_sq[i]) for i > 0
        sobol[i-1] = (coeff[i]² × norm_sq[i]) / variance
        total_sobol[j] = Σ sobol[i-1] where variable j appears in term i
    """

    norm_sq: FloatNpArray = Field(description='Norm squared for PCE terms')
    model_matrix: FloatNpArray = Field(
        description='Interaction matrix for computing total Sobols. '
                    'Shape: (n_terms, n_vars). Entry [i,j] indicates if variable j '
                    'appears in PCE term i.'
    )

    @model_validator(mode='before')
    @classmethod
    def _build_vars(cls, data: Any) -> Any:
        """Declare inputs, outputs and (dense, exact) partials from the option sizes."""
        if not isinstance(data, dict) or 'norm_sq' not in data or 'model_matrix' not in data:
            return data

        n_terms = np.asarray(data['norm_sq']).size
        n_vars = np.asarray(data['model_matrix']).shape[1]
        n_sobols = n_terms - 1  # Exclude intercept

        data['inputs'] = {
            # Input: PCE coefficients from CoefficientsComp
            'matrix_coeffs': om.InputVar(
                shape=(n_terms,), desc='PCE coefficients from CoefficientsComp'
            ),
        }
        data['outputs'] = {
            # Individual Sobol indices (one per PCE term, excluding intercept)
            'sobols': om.OutputVar(
                shape=(n_sobols,),
                desc='Individual Sobol indices (variance contribution per PCE term)'
            ),
            # Total Sobol indices (one per uncertain variable)
            'total_sobols': om.OutputVar(
                shape=(n_vars,),
                desc='Total Sobol indices (variance contribution per variable, '
                     'including interactions)'
            ),
        }
        # Individual Sobols depend on all coefficients (through variance in the
        # denominator); total Sobols are linear combinations of them. Declared dense.
        data['partials'] = [
            om.PartialsSpec(of='sobols', wrt='matrix_coeffs'),
            om.PartialsSpec(of='total_sobols', wrt='matrix_coeffs'),
        ]
        return data

    def compute_outputs(self, inputs, outputs):
        """
        Compute Sobols using existing UQPCE functions.

        Uses:
        - uqpce.pce._helpers.calc_sobols() for individual Sobols
        - uqpce.pce._helpers.create_total_sobols() for total Sobols

        Supports complex step by taking real part of complex inputs.
        """
        matrix_coeffs = inputs['matrix_coeffs']
        norm_sq = self.norm_sq
        model_matrix = self.model_matrix

        # Handle complex step: UQPCE functions don't support complex,
        # but Sobols are real-valued functions of real coefficients
        if np.iscomplexobj(matrix_coeffs):
            matrix_coeffs = matrix_coeffs.real

        # Compute individual Sobols using existing tested UQPCE function
        sobols = calc_sobols(matrix_coeffs, norm_sq)
        outputs['sobols'] = sobols

        # Compute total Sobols using existing tested UQPCE function
        var_count = model_matrix.shape[1]

        # create_total_sobols expects sobols to be 2D: (n_terms, n_responses)
        # Reshape 1D sobols to 2D (n_terms, 1) for single response
        sobols_2d = sobols.reshape(-1, 1)
        total_sobols = create_total_sobols(var_count, model_matrix, sobols_2d)

        # Flatten to 1D array for output
        outputs['total_sobols'] = total_sobols.flatten()

    def compute_partials(self, inputs, partials):
        """
        Compute analytic derivatives of Sobols with respect to coefficients.

        For sobol[i-1] = (coeff[i]² × norm_sq[i]) / variance:

        ∂sobol[i-1]/∂coeff[i] = 2×coeff[i]×norm_sq[i]/variance
                                 - sobol[i-1]×2×coeff[i]×norm_sq[i]/variance
                               = 2×coeff[i]×norm_sq[i]/variance × (1 - sobol[i-1])

        ∂sobol[i-1]/∂coeff[j] (j≠i) = -sobol[i-1]×2×coeff[j]×norm_sq[j]/variance
                                      = -2×coeff[j]×norm_sq[j]×sobol[i-1]/variance

        For total_sobol[var] = Σ sobol[i] where model_matrix[i, var] != 0:

        ∂total_sobol[var]/∂coeff[j] = Σ ∂sobol[i]/∂coeff[j] for relevant i
        """
        matrix_coeffs = inputs['matrix_coeffs']
        norm_sq = self.norm_sq.ravel()
        model_matrix = self.model_matrix

        n_terms = len(matrix_coeffs)
        n_sobols = n_terms - 1

        # Handle complex step: take real part
        if np.iscomplexobj(matrix_coeffs):
            matrix_coeffs = matrix_coeffs.real

        # Compute variance (denominator of Sobol formula)
        # variance = Σ(coeff[i]² × norm_sq[i]) for i > 0
        # norm_sq is 2D (n_terms, 1), extract scalar values
        variance = 0.0
        for i in range(1, n_terms):
            variance += matrix_coeffs[i]**2 * norm_sq[i]

        # Compute individual Sobols for derivative calculation
        sobols = np.zeros(n_sobols)
        for i in range(1, n_terms):
            sobols[i-1] = (matrix_coeffs[i]**2 * norm_sq[i]) / variance

        # Initialize Jacobian matrix for d(sobols)/d(matrix_coeffs)
        jac_sobols = np.zeros((n_sobols, n_terms))

        # Derivatives of individual Sobols
        for i in range(1, n_terms):  # For each Sobol index
            sobol_idx = i - 1

            for j in range(n_terms):  # For each coefficient
                if j == 0:
                    # Intercept doesn't affect Sobols
                    jac_sobols[sobol_idx, j] = 0.0
                elif j == i:
                    # Derivative with respect to own coefficient
                    # ∂sobol[i]/∂coeff[i] = 2×coeff[i]×norm_sq[i]/variance × (1 - sobol[i])
                    jac_sobols[sobol_idx, j] = (
                        2.0 * matrix_coeffs[i] * norm_sq[i] / variance * (1.0 - sobols[sobol_idx])
                    )
                else:
                    # Derivative with respect to other coefficients (through variance)
                    # ∂sobol[i]/∂coeff[j] = -2×coeff[j]×norm_sq[j]×sobol[i]/variance
                    jac_sobols[sobol_idx, j] = (
                        -2.0 * matrix_coeffs[j] * norm_sq[j] * sobols[sobol_idx] / variance
                    )

        partials['sobols', 'matrix_coeffs'] = jac_sobols

        # Derivatives of total Sobols
        # total_sobol[var] = Σ sobol[i-1] where model_matrix[i, var] != 0
        # ∂total_sobol[var]/∂coeff[j] = Σ ∂sobol[i-1]/∂coeff[j] for relevant i

        n_vars = model_matrix.shape[1]
        jac_total = np.zeros((n_vars, n_terms))

        for var_idx in range(n_vars):  # For each variable
            for term_idx in range(1, n_terms):  # For each PCE term (excluding intercept)
                if model_matrix[term_idx, var_idx] != 0:
                    # This term contributes to this variable's total Sobol
                    # Add the derivatives from individual Sobol
                    jac_total[var_idx, :] += jac_sobols[term_idx-1, :]

        partials['total_sobols', 'matrix_coeffs'] = jac_total
