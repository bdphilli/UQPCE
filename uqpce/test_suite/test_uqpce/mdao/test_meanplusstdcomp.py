import unittest

import numpy as np
import om4.api as om

from uqpce.mdao.meanplusstdcomp import MeanPlusStdComp
from uqpce.test_suite.test_uqpce.mdao.partials_utils import assert_check_partials


class TestMeanPlusStdComp(unittest.TestCase):
    def setUp(self):
        prob = om.Problem(model=om.Group(subsystems={
            'comp': MeanPlusStdComp(
                std_factor=2.0, promotes_inputs=['*'], promotes_outputs=['*']
            ),
        }))
        prob.set_val('mean', 4.7)
        prob.set_val('variance', 2.25)

        prob.run_model()
        self.partials = prob.check_partials(differentiator='cs')
        self.prob = prob

    def test_partials(self):
        assert_check_partials(self.partials, atol=1e-10, rtol=1e-10)

    def test_std(self):
        self.assertTrue(
            np.isclose(self.prob.get_val('std'), 1.5).all(),
            msg='MeanPlusStdComp is not calculating the standard deviation correctly'
        )
        self.assertTrue(np.isclose(self.prob.get_val('mean_plus_std'), 7.7).all())


if __name__ == '__main__':
    unittest.main()
