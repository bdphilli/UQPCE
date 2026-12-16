import unittest
import warnings
from pathlib import Path

import numpy as np

from uqpce.examples.multimission_breguet import multimission_breguet_uq
from uqpce.examples.multimission_breguet.multimission_breguet_uq import build_problem
from uqpce.pce.pce import PCE
from uqpce.pce.io import read_input_file


class TestMultimissionBreguetUQ(unittest.TestCase):
    def setUp(self):
        example_dir = Path(multimission_breguet_uq.__file__).parent
        self.input_file = str(example_dir / 'input.yaml')
        self.matrix_file = str(example_dir / 'run_matrix.dat')

        prob = build_problem(self.input_file, self.matrix_file, optimizer=False)
        prob.run_model()
        self.prob = prob

    def test_statistics(self):
        """The mean and standard deviation match a UQPCE fit of the same fleet costs."""
        var_dict, settings = read_input_file(self.input_file)
        for key in ('plot', 'verbose'):
            settings.pop(key, None)

        with warnings.catch_warnings():
            warnings.filterwarnings('ignore')
            pce = PCE(outputs=False, plot=False, verbose=False, **settings)
            for value in var_dict.values():
                pce.add_variable(**value)
            X = np.loadtxt(self.matrix_file, ndmin=2)
            pce.fit(X, self.prob.get_val('fleet_cost'))

        mean = pce.mean
        std = np.sqrt(pce.variance)

        self.assertTrue(np.isclose(self.prob.get_val('mean'), mean, rtol=1e-10).all())
        self.assertTrue(np.isclose(self.prob.get_val('std'), std, rtol=1e-8).all())
        self.assertTrue(
            np.isclose(self.prob.get_val('mean_plus_std'), mean + std, rtol=1e-8).all()
        )

    def test_totals(self):
        """The totals of mean_plus_std match central finite differences away from the
        optimum, where they are not small."""
        prob = self.prob
        steps = {'S': 1e-2, 'AR': 1e-3, 'F_SL': 1.0}
        point = {'S': 105.0, 'AR': 9.0, 'F_SL': 220e3}
        for name, val in point.items():
            prob.set_val(name, val)
        prob.run_model()

        totals = prob.compute_totals(of=['mean_plus_std'], wrt=list(steps))

        for name, step in steps.items():
            vals = []
            for sign in (1.0, -1.0):
                prob.set_val(name, point[name] + sign * step)
                prob.run_model()
                vals.append(float(np.ravel(prob.get_val('mean_plus_std'))[0]))
            prob.set_val(name, point[name])

            fd = (vals[0] - vals[1]) / (2 * step)
            analytic = float(np.ravel(totals.todense(('mean_plus_std', name)))[0])
            self.assertTrue(
                np.isclose(analytic, fd, rtol=1e-5, atol=1e-10),
                msg=f'd(mean_plus_std)/d({name}): analytic {analytic}, fd {fd}'
            )


if __name__ == '__main__':
    unittest.main()
