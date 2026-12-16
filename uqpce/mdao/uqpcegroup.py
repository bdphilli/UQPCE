from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator

import om4.api as om
from om4.utils.types import FloatNpArray

from uqpce.mdao.cdf.cdfcomp import CDFComp
from uqpce.mdao.cdf.cdfgroup import CDFGroup
from uqpce.mdao.coeffcomp import CoefficientsComp
from uqpce.mdao.meanplusstdcomp import MeanPlusStdComp
from uqpce.mdao.meanplusvarcomp import MeanPlusVarComp
from uqpce.mdao.resamplecomp import ResampleComp
from uqpce.mdao.sobolcomp import SobolComp
from uqpce.mdao.variancecomp import VarianceComp


class UQPCEGroup(om.Group):
    """
    Class definition for the UQPCEGroup.

    A UQPCEGroup object builds a Polynomial Chaos Expansion (PCE) model for
    `one` arbitrary response. This object outputs statistics for the mean,
    variance, and confidence interval on a given response.

    Input: ``responses`` (one value per run-matrix sample). Outputs: ``matrix_coeffs``,
    ``mean``, ``variance``, ``std``, ``mean_plus_var``, ``mean_plus_std``
    (``mean + std_factor * std``), ``resampled_responses``,
    ``ci_lower`` and/or ``ci_upper``, and optionally ``sobols`` and ``total_sobols``.

    The subsystems are built from the fields when the group is constructed, so pass
    every field (and any ``promotes_inputs`` / ``promotes_outputs``) to the constructor.
    """

    var_basis: FloatNpArray = Field(
        description='The evaluated variable basis of the PCE model.'
    )
    resampled_var_basis: FloatNpArray = Field(
        description='The evaluated resampled variable basis of the PCE model.'
    )
    norm_sq: FloatNpArray = Field(
        description='The norm squared for the user\'s PCE model.'
    )
    tail: Literal['lower', 'upper', 'both'] = Field(
        description='The tail from the two-sided uncertainty bound to be calculated.'
    )
    significance: float = Field(
        default=0.05,
        description='The significance level of the uncertain problem (i.e. '
        'significance=0.05 corresponds to a 95% confidence interval).'
    )
    aleatory_cnt: int = Field(
        description='The number of aleatory samples used to resample the surrogate'
    )
    epistemic_cnt: int = Field(
        description='The number of epistemic samples used to resample the surrogate'
    )
    # Sobol parameters
    compute_sobols: bool = Field(
        default=False,
        description='Whether to compute Sobol sensitivity indices. '
                    'If True, model_matrix must be provided.'
    )
    model_matrix: FloatNpArray | None = Field(
        default=None,
        description='Interaction matrix for computing Sobol indices. '
                    'Shape: (n_terms, n_vars). Entry [i,j] indicates if variable j '
                    'appears in PCE term i. Required if compute_sobols=True.'
    )
    # Activation function parameters
    use_tanh_ci: bool = Field(
        default=False,
        description='A flag for if the former complex-safe tanh method for '
        'calculating the confidence interval should be used.'
    )
    std_factor: float = Field(
        default=1.0, description='The multiplier on the standard deviation in mean_plus_std.'
    )
    tanh_omega: float = Field(default=1e-6)
    sample_ref0: float = Field(
        default=0, description='Reference scale for 0 of the sample data'
    )
    sample_ref: float = Field(
        default=1, description='Reference scale for 1 of the sample data'
    )

    @model_validator(mode='before')
    @classmethod
    def _build_subsystems(cls, data: Any) -> Any:
        # A spec that already carries its subsystems (e.g. one loaded from JSON) is kept.
        if not isinstance(data, dict) or data.get('subsystems'):
            return data

        opts = {
            name: data.get(name, field.default)
            for name, field in cls.model_fields.items()
            if name in data or not field.is_required()
        }
        data['subsystems'] = cls._make_subsystems(opts)
        return data

    @classmethod
    def _make_subsystems(cls, opts: dict) -> dict:
        """Build the PCE subsystems from the (raw) field values in ``opts``."""
        var_basis = np.asarray(opts['var_basis'], dtype=float)
        resampled_var_basis = np.asarray(opts['resampled_var_basis'], dtype=float)
        norm_sq = np.asarray(opts['norm_sq'], dtype=float)
        tail = opts['tail']
        tails = [tail] if tail != 'both' else ['lower', 'upper']
        aleatory_cnt = int(opts['aleatory_cnt'])
        epistemic_cnt = int(opts['epistemic_cnt'])
        vec_size = resampled_var_basis.shape[0]
        use_tanh_ci = opts['use_tanh_ci']

        if vec_size != aleatory_cnt and vec_size != (epistemic_cnt * aleatory_cnt):
            raise ValueError(
                'The length of your `resampled_var_basis` should equal either '
                'the aleatory count or the aleatory count times the epistemic '
                'count.'
            )

        subsystems = {
            # The system which outputs the matrix coefficients
            'coeff_comp': CoefficientsComp(
                var_basis=var_basis,
                promotes_inputs=['responses'],
                promotes_outputs=['matrix_coeffs', 'mean'],
            ),
            # The system which outputs resampled responses
            'resamp_comp': ResampleComp(
                resampled_var_basis=resampled_var_basis,
                promotes_inputs=['matrix_coeffs'],
                promotes_outputs=['resampled_responses'],
            ),
            # The system which outputs variance
            'var_comp': VarianceComp(
                norm_sq=norm_sq,
                promotes_inputs=['matrix_coeffs'], promotes_outputs=['variance'],
            ),
            'mean_plus_var_comp': MeanPlusVarComp(
                promotes_inputs=['mean', 'variance'],
                promotes_outputs=['mean_plus_var'],
            ),
            'mean_plus_std_comp': MeanPlusStdComp(
                std_factor=float(opts['std_factor']),
                promotes_inputs=['mean', 'variance'],
                promotes_outputs=['std', 'mean_plus_std'],
            ),
        }

        # Sobol sensitivity component if requested
        if opts['compute_sobols']:
            model_matrix = opts['model_matrix']
            if model_matrix is None:
                raise ValueError(
                    'model_matrix must be provided when compute_sobols=True'
                )
            subsystems['sobol_comp'] = SobolComp(
                norm_sq=norm_sq, model_matrix=np.asarray(model_matrix, dtype=float),
                promotes_inputs=['matrix_coeffs'],
                promotes_outputs=['sobols', 'total_sobols'],
            )

        ci_kwargs = {
            'alpha': float(opts['significance']), 'aleatory_cnt': aleatory_cnt,
            'epistemic_cnt': epistemic_cnt, 'vec_size': vec_size,
        }
        if not use_tanh_ci:
            ci_calc = CDFComp
            out_ci = 'f_ci'
        else:
            ci_calc = CDFGroup
            out_ci = 'f_ci' if vec_size == aleatory_cnt else 'ci'
            ci_kwargs.update({
                'sample_ref0': float(opts['sample_ref0']),
                'sample_ref': float(opts['sample_ref']),
                'tanh_omega': float(opts['tanh_omega']),
            })

        for curr_tail in tails:
            subsystems[f'{curr_tail}_cdf_group'] = ci_calc(
                tail=curr_tail, **ci_kwargs,
                promotes_inputs=[('f_sampled', 'resampled_responses')],
                promotes_outputs=[(out_ci, f'ci_{curr_tail}')],
            )

        return subsystems


class MultiUQPCEGroup(UQPCEGroup):
    """
    Class definition for the MultiUQPCEGroup.

    A MultiUQPCEGroup object builds a Polynomial Chaos Expansion (PCE) model for an
    arbitrary response. This object outputs statistics for the mean, variance,
    and confidence interval on a given response.

    One UQPCEGroup is added per name in ``uncert_list``; its input is promoted as that
    name and its outputs as ``<name>:<stat>`` (``:`` in the name becomes ``_``).
    """

    uncert_list: list[str] = Field(
        description='The string names of the uncertain outputs for the user\'s problem.'
    )
    tanh_omega: list[float] | float = Field(default=1e-6)
    sample_ref0: list[float] | float = Field(
        default=0, description='Reference scale for 0 of the sample data'
    )
    sample_ref: list[float] | float = Field(
        default=1, description='Reference scale for 1 of the sample data'
    )

    @staticmethod
    def _update_tanh_option(option, iter_cnt):
        """
        Ensures the tanh-specific options is a numpy array.
        """
        if isinstance(option, (list, tuple, np.ndarray)):
            if len(option) == 1:
                return np.ones(iter_cnt, dtype=float) * option[0]
            if len(option) == iter_cnt:
                return np.array(option, dtype=float)
        elif isinstance(option, (float, int, np.floating, np.integer)):
            return np.ones(iter_cnt, dtype=float) * option

        raise ValueError(f'The tanh input {option} should be reformatted.')

    @classmethod
    def _make_subsystems(cls, opts: dict) -> dict:
        uncert_list = opts['uncert_list']
        tail = opts['tail']
        iter_cnt = len(uncert_list)

        tanh_omega = cls._update_tanh_option(opts['tanh_omega'], iter_cnt)
        sample_ref0 = cls._update_tanh_option(opts['sample_ref0'], iter_cnt)
        sample_ref = cls._update_tanh_option(opts['sample_ref'], iter_cnt)

        pce_outputs = ['variance', 'mean', 'resampled_responses',
                       'matrix_coeffs', 'mean_plus_var', 'std', 'mean_plus_std']

        if tail == 'lower' or tail == 'both':
            pce_outputs.append('ci_lower')
        if tail == 'upper' or tail == 'both':
            pce_outputs.append('ci_upper')
        if opts['compute_sobols']:
            pce_outputs.append('sobols')
            pce_outputs.append('total_sobols')

        shared = {
            name: opts[name] for name in (
                'var_basis', 'norm_sq', 'significance', 'resampled_var_basis', 'tail',
                'aleatory_cnt', 'epistemic_cnt', 'compute_sobols', 'model_matrix',
                'use_tanh_ci', 'std_factor',
            ) if name in opts
        }

        subsystems = {}
        for cnt, resp in enumerate(uncert_list):
            resp_name = resp.replace(':', '_')
            outputs = [(op, f'{resp_name}:{op}') for op in pce_outputs]

            subsystems[f'{resp_name}_pce'] = UQPCEGroup(
                **shared,
                sample_ref0=float(sample_ref0[cnt]), sample_ref=float(sample_ref[cnt]),
                tanh_omega=float(tanh_omega[cnt]),
                promotes_inputs=[('responses', resp)], promotes_outputs=outputs,
            )

        return subsystems
