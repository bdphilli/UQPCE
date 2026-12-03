import os

import om4.api as om

from uqpce.examples.paraboloid.paraboloid.paraboloid import Paraboloid
from uqpce.mdao import interface
from uqpce.mdao.uqpcegroup import UQPCEGroup


def build_problem(input_file, matrix_file):
    """Minimize the upper 95% confidence bound of the paraboloid over (desx, desy)."""
    (
        var_basis, norm_sq, resampled_var_basis,
        aleatory_cnt, epistemic_cnt, resp_cnt, order, variables,
        sig, run_matrix
    ) = interface.initialize(input_file, matrix_file)

    prob = om.Problem(model=om.Group(
        subsystems={
            'parab': Paraboloid(
                vec_size=resp_cnt,
                promotes_inputs=['uncerta', 'uncertb', 'desx', 'desy'],
                promotes_outputs=['f_abxy'],
            ),
            'func': UQPCEGroup(
                significance=sig, var_basis=var_basis, norm_sq=norm_sq,
                resampled_var_basis=resampled_var_basis, tail='upper',
                epistemic_cnt=epistemic_cnt, aleatory_cnt=aleatory_cnt,
                promotes_inputs=[('responses', 'f_abxy')], promotes_outputs=['ci_upper'],
            ),
        },
        # Design variables and objective
        design_vars={
            'desx': om.DesignVar(lower=-10, upper=10),
            'desy': om.DesignVar(lower=-10, upper=10),
        },
        objectives={'ci_upper': om.Objective()},
        optimizer=om.ScipyMinimizeOptimizer(method='SLSQP', tol=1e-9, iprint=1),
    ))

    interface.set_vals(prob, variables, run_matrix)

    prob.set_val('desx', 7)
    prob.set_val('desy', -9)

    return prob


if __name__ == '__main__':

    #---------------------------------------------------------------------------
    #                               Input Files
    #---------------------------------------------------------------------------
    here = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(here, 'input_paraboloid.yaml') # The UQPCE input file; see UQPCE docs
    matrix_file = os.path.join(here, 'run_matrix_paraboloid.dat') # The UQPCE run matrix file; see UQPCE docs

    prob = build_problem(input_file, matrix_file)
    prob.run_optimizer()

    prob.list_vars(val=True)

    print('Design Variable desx is ', prob.get_val('desx'))
    print('Design Variable desy is ', prob.get_val('desy'))
    print('ci_upper is ', prob.get_val('ci_upper'))
