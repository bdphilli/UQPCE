"""Helpers for checking OM4 ``Problem.check_partials`` results in tests."""

import numpy as np


def assert_check_partials(data, atol=1e-6, rtol=1e-6):
    """
    Fail if any checked partial differs from its reference by more than atol + rtol*|ref|.

    ``data`` is the dict returned by ``om4`` ``Problem.check_partials``:
    ``{component path: {(of, wrt): result}}`` with 'J' and 'Jref' arrays.
    """
    bad = []
    for comp, pairs in data.items():
        for (of, wrt), res in pairs.items():
            J, Jref = res.get('J'), res.get('Jref')
            if J is None or Jref is None:
                continue
            J = np.asarray(J)
            Jref = np.asarray(Jref)
            err = np.abs(J - Jref)
            tol = atol + rtol * np.abs(Jref)
            if np.any(err > tol):
                bad.append(f'{comp}: d({of})/d({wrt}) max abs error {err.max():.3e}')
    assert not bad, 'Incorrect partials:\n  ' + '\n  '.join(bad)
