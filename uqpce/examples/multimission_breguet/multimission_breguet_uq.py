import os

if __name__ == '__main__':
    # The samples run in parallel worker processes, one per CPU core. Each process
    # (this one and every worker) uses one numpy/BLAS thread so they do not compete
    # for cores. This must be set before numpy is imported.
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(var, '1')

import om4.api as om
from om4.examples.multimission_breguet.multimission_breguet import (
    AR_BOUNDS,
    FREQUENCIES,
    RANGES_KM,
    S_BOUNDS,
    SIZING_RANGE_KM,
    F_SL_BOUNDS,
    build_mission,
    mission_name,
)
from om4.transforms import AffineTransform

from uqpce.mdao import interface
from uqpce.mdao.uqpcegroup import UQPCEGroup

# Units of the uncertain coefficients as they are given in the UQPCE input file.
UNITS = {'e': None, 'c2': '1/h', 'p_AR': None, 'mu_e': 'kg/N', 'CDA_fus': 'm**2'}


def sample_name(j):
    """Path of the aircraft and missions for run-matrix sample j."""
    return f'samples.sample_{j}'


def build_sample():
    """The aircraft and its five mission subproblems for one sample of the uncertain
    coefficients.

    The 5000 km mission sizes the aircraft (its takeoff mass is MTOW), so every sample is
    an aircraft that is consistent with its own coefficients, and every mission optimizes
    its own h and M for that aircraft.
    """
    missions = {
        mission_name(R): build_mission(R, sizing=(R == SIZING_RANGE_KM)) for R in RANGES_KM
    }
    sizing = mission_name(SIZING_RANGE_KM)
    return om.Group(
        subsystems={
            # The sizing mission runs first: it computes the weights.
            sizing: missions.pop(sizing),
            **missions,
            # Fleet cost: the mission costs weighted by how often each mission is flown.
            'fleet': om.AddSubtractComp(
                output_name='obj',
                input_names=[f'cost_{R:.0f}km' for R in RANGES_KM],
                scaling_factors=list(FREQUENCIES),
            ),
        },
        connections=[
            om.Connection(src=f'{mission_name(R)}.cost', tgt=f'fleet.cost_{R:.0f}km')
            for R in RANGES_KM
        ],
        promotes_inputs=['S', 'AR', 'F_SL'],
    )


def build_problem(input_file, matrix_file, std_factor=1.0, optimizer=True, nworkers=0):
    """Minimize mean + std_factor * std of the fleet cost over S, AR and F_SL.

    The fleet cost is evaluated at every sample of the run matrix, each sample with its
    own aircraft and missions, and UQPCE turns the samples into its mean and standard
    deviation. With ``nworkers`` > 1 the samples run in that many worker processes.
    """
    (
        var_basis, norm_sq, resampled_var_basis,
        aleatory_cnt, epistemic_cnt, resp_cnt, order, variables,
        sig, run_matrix
    ) = interface.initialize(input_file, matrix_file)

    samples = {f'sample_{j}': build_sample() for j in range(resp_cnt)}

    prob = om.Problem(model=om.Group(
        subsystems={
            # The samples are independent of each other, so they can run in parallel.
            'samples': om.Group(
                subsystems=samples, nworkers=nworkers, promotes_inputs=['S', 'AR', 'F_SL']
            ),
            'collect': om.MuxComp(
                vec_size=resp_cnt, vars=[om.MuxVar(name='fleet_cost', shape=())]
            ),
            'uq': UQPCEGroup(
                significance=sig, var_basis=var_basis, norm_sq=norm_sq,
                resampled_var_basis=resampled_var_basis, tail='upper',
                epistemic_cnt=epistemic_cnt, aleatory_cnt=aleatory_cnt,
                std_factor=std_factor,
                promotes_inputs=[('responses', 'fleet_cost')],
                promotes_outputs=['mean', 'std', 'mean_plus_std'],
            ),
        },
        connections=[
            *(
                om.Connection(src=f'samples.{name}.fleet.obj', tgt=f'collect.fleet_cost_{j}')
                for j, name in enumerate(samples)
            ),
            om.Connection(src='collect.fleet_cost', tgt='fleet_cost'),
        ],
        # Design variables and objective
        design_vars={
            'S': om.DesignVar(
                lower=S_BOUNDS[0], upper=S_BOUNDS[1],
                transform=AffineTransform.from_ref_ref0(ref=100.0),
            ),
            'AR': om.DesignVar(
                lower=AR_BOUNDS[0], upper=AR_BOUNDS[1],
                transform=AffineTransform.from_ref_ref0(ref=10.0),
            ),
            'F_SL': om.DesignVar(
                lower=F_SL_BOUNDS[0], upper=F_SL_BOUNDS[1],
                transform=AffineTransform.from_ref_ref0(ref=1e5),
            ),
        },
        objectives={
            'mean_plus_std': om.Objective(transform=AffineTransform.from_ref_ref0(ref=5.0))
        },
        optimizer=om.ScipyMinimizeOptimizer(
            optimizer='SLSQP', tol=1e-9, maxiter=200, iprint=0
        ) if optimizer else None,
    ))

    # Each sample's coefficients go to that sample's aircraft and missions.
    for j in range(resp_cnt):
        for i, var in enumerate(variables):
            prob.set_val(
                f'{sample_name(j)}.{var.name}', run_matrix[j, i], units=UNITS[var.name]
            )

    # Deterministic optimum of the multi-mission example.
    prob.set_val('S', 98.92)
    prob.set_val('AR', 9.501)
    prob.set_val('F_SL', 211.7e3)

    return prob


if __name__ == '__main__':

    #---------------------------------------------------------------------------
    #                               Input Files
    #---------------------------------------------------------------------------
    here = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(here, 'input.yaml') # The UQPCE input file; see UQPCE docs
    matrix_file = os.path.join(here, 'run_matrix.dat') # The UQPCE run matrix file; see UQPCE docs

    # The 42 samples run in parallel worker processes, one per CPU core by default.
    nworkers = os.cpu_count() or 1
    prob = build_problem(input_file, matrix_file, nworkers=nworkers if nworkers > 1 else 0)
    with prob.workers():
        prob.run_optimizer()

    print('Design Variable S is ', prob.get_val('S'))
    print('Design Variable AR is ', prob.get_val('AR'))
    print('Design Variable F_SL is ', prob.get_val('F_SL'))
    print('Mean of fleet cost is ', prob.get_val('mean'))
    print('Standard deviation of fleet cost is ', prob.get_val('std'))
    print('mean_plus_std is ', prob.get_val('mean_plus_std'))
