import pandas as pd

from tradearena.features import rsi

UP = pd.Series([100.0 + i for i in range(40)])


def test_rsi_is_100_when_price_only_rises():
    out = rsi(UP)
    # zero average loss means RSI 100, not NaN (NaN would drop the row from training)
    assert out.iloc[:14].isna().all()
    assert (out.iloc[14:] == 100.0).all()


def test_rsi_all_down_window_is_zero():
    assert rsi(200.0 - UP).iloc[-1] == 0.0
