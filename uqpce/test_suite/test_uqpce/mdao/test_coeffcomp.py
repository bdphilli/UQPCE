import unittest

import numpy as np
import om4.api as om

from uqpce.mdao.coeffcomp import CoefficientsComp
from uqpce.test_suite.test_uqpce.mdao.partials_utils import assert_check_partials


class TestCoefficientsComp(unittest.TestCase):
    def setUp(self):
        var_basis = np.array([
                [1.00000000e+00, -1.69821781e+00, 9.67008130e-01],
                [ 1.00000000e+00, 2.64654707e-01, -5.54940304e-01],
                [ 1.00000000e+00, 9.04884946e-02, -9.27743660e-01],
                [ 1.00000000e+00, -1.27260262e+00, -3.13090952e-02],
                [ 1.00000000e+00, -7.19942644e-01, 4.53624248e-01,]
            ])

        prob = om.Problem(model=om.Group(subsystems={
            'comp': CoefficientsComp(
                var_basis=var_basis, promotes_inputs=['*'], promotes_outputs=['*']
            ),
        }))
        prob.set_val(
            'responses', np.array([
                12.16415154, 9.01613385, 7.20322875, 8.36029185, 8.540021
            ])
        )

        prob.run_model()
        self.partials = prob.check_partials(differentiator='cs')
        self.prob = prob

    def test_partials(self):
        assert_check_partials(self.partials, atol=1e-10, rtol=1e-10)

    def test_coeffs(self):
        act_coeffs = np.array([9.24875496, 0.22670994, 2.18217806])
        calc_coeffs = self.prob.get_val('matrix_coeffs')
        self.assertTrue(
            np.isclose(calc_coeffs, act_coeffs).all(),
            msg='CoefficientsComp is not calculating coefficients correctly'
        )
        self.assertTrue(np.isclose(self.prob.get_val('mean'), act_coeffs[0]).all())


if __name__ == '__main__':
    unittest.main()
