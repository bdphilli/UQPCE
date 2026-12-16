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

    def test_partials_values(self):
        comp_partials = self.partials['comp']
        act_partials = {
            ('std', 'variance'): 1 / 3,
            ('mean_plus_std', 'mean'): 1.0,
            ('mean_plus_std', 'variance'): 2 / 3,
        }
        for key, act in act_partials.items():
            self.assertTrue(
                np.isclose(comp_partials[key]['J'], act).all(),
                msg=f'MeanPlusStdComp derivative {key} is not correct'
            )

    def test_std(self):
        self.assertTrue(
            np.isclose(self.prob.get_val('std'), 1.5).all(),
            msg='MeanPlusStdComp is not calculating the standard deviation correctly'
        )

    def test_mean_plus_std(self):
        self.assertTrue(
            np.isclose(self.prob.get_val('mean_plus_std'), 7.7).all(),
            msg='MeanPlusStdComp is not calculating mean_plus_std correctly'
        )


class TestMeanPlusStdCompDefault(unittest.TestCase):
    def setUp(self):
        prob = om.Problem(model=om.Group(subsystems={
            'comp': MeanPlusStdComp(promotes_inputs=['*'], promotes_outputs=['*']),
        }))
        prob.set_val('mean', 4.7)
        prob.set_val('variance', 2.25)

        prob.run_model()
        self.partials = prob.check_partials(differentiator='cs')
        self.prob = prob

    def test_partials(self):
        assert_check_partials(self.partials, atol=1e-10, rtol=1e-10)

    def test_mean_plus_std(self):
        self.assertTrue(
            np.isclose(self.prob.get_val('mean_plus_std'), 6.2).all(),
            msg='MeanPlusStdComp is not using std_factor=1 by default'
        )


class TestMeanPlusStdCompZeroFactor(unittest.TestCase):
    def setUp(self):
        prob = om.Problem(model=om.Group(subsystems={
            'comp': MeanPlusStdComp(
                std_factor=0.0, promotes_inputs=['*'], promotes_outputs=['*']
            ),
        }))
        prob.set_val('mean', 4.7)
        prob.set_val('variance', 2.25)

        prob.run_model()
        self.partials = prob.check_partials(differentiator='cs')
        self.prob = prob

    def test_partials(self):
        assert_check_partials(self.partials, atol=1e-10, rtol=1e-10)

    def test_mean_plus_std(self):
        self.assertTrue(
            np.isclose(self.prob.get_val('mean_plus_std'), 4.7).all(),
            msg='MeanPlusStdComp with std_factor=0 is not returning the mean'
        )
        self.assertTrue(
            np.isclose(self.prob.get_val('std'), 1.5).all(),
            msg='MeanPlusStdComp std output depends on std_factor'
        )


if __name__ == '__main__':
    unittest.main()
