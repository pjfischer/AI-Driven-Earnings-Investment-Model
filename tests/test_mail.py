"""Trade numbers in the daily email are rounded to two decimal places."""

import pandas as pd

from aim.monitor.mail import round_trades


def test_trades_are_rounded_to_two_decimal_places():
    frame = pd.DataFrame(
        {
            "symbol": ["CRL", "FTNT"],
            "current_weight": [0.0, 0.0],
            "target_weight": [0.04000000000000001, 0.11999999999999995],
            "delta": [0.04000000000000001, 0.11999999999999995],
            "side": ["buy", "buy"],
        }
    )
    rounded = round_trades(frame)
    assert list(rounded["target_weight"]) == ["0.04", "0.12"]
    assert list(rounded["delta"]) == ["0.04", "0.12"]
    assert list(rounded["side"]) == ["buy", "buy"]
