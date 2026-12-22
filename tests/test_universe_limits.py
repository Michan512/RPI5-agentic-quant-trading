"""Tests for leveraged ETF universe helpers and weight caps."""

import unittest

import pandas as pd

from shared.limits import MAX_WEIGHT_LEVERAGED_ETF
from shared.strategy import InvalidWeights, validate_weights
from shared.universe import (
    ALL_SYMBOLS,
    ETF_ROLES,
    ETFS,
    LEVERAGED_ETF_ROLES,
    LEVERAGED_ETFS,
    TRADABLE,
    etf,
    is_leveraged_etf,
    leveraged_etf,
)


class TestLeveragedUniverseAndLimits(unittest.TestCase):
    def test_universe_membership(self):
        sso = leveraged_etf("broad_index_2x")
        self.assertEqual(sso, "SSO")
        self.assertIn(sso, LEVERAGED_ETFS)
        self.assertEqual(LEVERAGED_ETF_ROLES["broad_index_2x"], "SSO")
        self.assertIn(sso, ETFS)
        self.assertIn(sso, TRADABLE)
        self.assertIn(sso, ALL_SYMBOLS)
        self.assertNotIn(sso, ETF_ROLES.values())
        self.assertNotIn("broad_index_2x", ETF_ROLES)
        self.assertTrue(is_leveraged_etf(sso))
        self.assertFalse(is_leveraged_etf(etf("broad_index")))

    def test_validate_weights_cap(self):
        self.assertEqual(MAX_WEIGHT_LEVERAGED_ETF, 0.50)
        sso = leveraged_etf("broad_index_2x")
        spy = etf("broad_index")

        ok = validate_weights(pd.Series({sso: 0.50, spy: 0.50}))
        self.assertAlmostEqual(ok[sso], 0.50)
        self.assertAlmostEqual(ok[spy], 0.50)

        with self.assertRaises(InvalidWeights):
            validate_weights(pd.Series({sso: 0.51, spy: 0.49}))


if __name__ == "__main__":
    unittest.main()
