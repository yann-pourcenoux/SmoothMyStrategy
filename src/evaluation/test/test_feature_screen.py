"""Unit tests for src/evaluation/feature_screen.py."""

import numpy as np
import pandas as pd

from evaluation.feature_screen import forward_excess_return, purged_train_dates, rank_ic


def test_rank_ic_finds_signal_not_noise() -> None:
    """A noisy copy of the target has a clearly positive IC; pure noise has none."""
    rng = np.random.default_rng(0)
    shape = (300, 30)
    target = pd.DataFrame(rng.normal(size=shape))
    signal = target + 2 * pd.DataFrame(rng.normal(size=shape))
    noise = pd.DataFrame(rng.normal(size=shape))

    assert rank_ic(signal, target).mean() > 0.3
    assert abs(rank_ic(noise, target).mean()) < 0.03


def test_rank_ic_drops_thin_dates() -> None:
    """Dates with fewer than MIN_XS ETFs having both values are not scored."""
    values = pd.DataFrame(np.arange(40.0).reshape(2, 20))
    feature = values.copy()
    feature.iloc[1, 5:] = np.nan

    ic = rank_ic(feature, values)

    assert list(ic.index) == [0]
    assert np.isclose(ic.iloc[0], 1.0)


def test_forward_excess_return_uses_only_later_prices() -> None:
    """The target at t is log P_(t+h) - log P_t minus the mean, and ignores prices
    before t and after t+h."""
    rng = np.random.default_rng(0)
    log_price = pd.DataFrame(rng.normal(size=(10, 3)).cumsum(axis=0))
    h, t = 2, 5
    target = forward_excess_return(log_price, h)

    forward = log_price.iloc[t + h] - log_price.iloc[t]
    assert np.allclose(target.iloc[t], forward - forward.mean())
    assert target.iloc[-h:].isna().all().all()

    changed = log_price.copy()
    changed.iloc[:t] += rng.normal(size=(t, 3))
    changed.iloc[t + h + 1 :] += 1.0
    assert np.allclose(forward_excess_return(changed, h).iloc[t], target.iloc[t])

    changed.iloc[t + h, 0] += 1.0
    assert not np.allclose(forward_excess_return(changed, h).iloc[t], target.iloc[t])


def test_purged_train_dates_drop_targets_reaching_the_test_fold() -> None:
    """Training dates end h + embargo dates before the fold, so no target window
    overlaps it."""
    h, embargo, test_start = 5, 5, 50
    train = purged_train_dates(100, test_start, h, embargo)

    dates = np.flatnonzero(train)
    assert (dates + h < test_start).all()
    assert dates.max() == test_start - h - embargo - 1
    assert not train[test_start - h :].any()
