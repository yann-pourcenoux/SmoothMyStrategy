"""Data preprocessing module."""

from collections.abc import Iterable

import pandas as pd

from config.data import DataPreprocessingConfigSchema
from data.features import FeatureGenerator


def preprocess_data(
    stock_df_iterator: Iterable[pd.DataFrame],
    config: DataPreprocessingConfigSchema,
) -> pd.DataFrame:
    """Preprocess the data.

    Args:
        stock_df_iterator (Iterable[pd.DataFrame]): Iterable of pd.DataFrame.
        config (DataPreprocessingConfigSchema): Configuration for preprocessing.

    Returns:
        pd.DataFrame: Preprocessed dataframe.
    """
    dataframe_iterator = _add_technical_indicators(stock_df_iterator, config.technical_indicators)

    dataframe = merge_dataframes(dataframe_iterator)
    dataframe = _add_date_features(dataframe)

    dataframe = select_time_range(dataframe, config.start_date, config.end_date)
    dataframe = clean_data(dataframe)

    return dataframe


def _add_technical_indicators(
    stock_df_iterator: Iterable[pd.DataFrame],
    technical_indicators: list[str],
) -> Iterable[pd.DataFrame]:
    """Add technical indicators to dataframe.

    Args:
        stock_df_iterator (Iterable[pd.DataFrame]): Iterable of pd.DataFrame.
        technical_indicators (dict[str, dict[str, Any]]): dictionary of technical
            indicators to add.

    Returns:
        Iterable[pd.DataFrame]: Iterable of pd.DataFrame.
    """
    stock_dfs = list(stock_df_iterator)
    # The equal-weight portfolio of the whole pool, for beta_ew and corr_ew
    feature_generator = FeatureGenerator(FeatureGenerator.equal_weight_returns(stock_dfs))
    for stock_df in stock_dfs:
        df = feature_generator.generate_features(stock_df, technical_indicators)

        df.reset_index(inplace=True)
        df.dropna(inplace=True)

        yield df


def _add_date_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Generate the date features, the same for every ticker on a date.

    Args:
        data: DataFrame containing price data

    Returns:
        DataFrame containing the date features
    """
    dates = pd.Series(dataframe["date"].unique()).sort_values()
    first_days = dates[dates.dt.month != dates.dt.month.shift(1)]
    dataframe["is_first_day_of_month"] = dataframe["date"].isin(first_days)

    return dataframe


def merge_dataframes(dataframe_iterator: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Merge dataframes onto the full date x ticker grid, sorted by date then ticker.

    A ticker has NaN rows on the dates it has no prices or features: before its
    listing or its feature warm-up.

    Args:
        dataframe_iterator (Iterable[pd.DataFrame]): Iterable of pd.DataFrame.

    Returns:
        pd.DataFrame: Merged dataframe.
    """
    dataframe = pd.concat(dataframe_iterator, ignore_index=True)
    grid = pd.MultiIndex.from_product(
        [sorted(dataframe["date"].unique()), sorted(dataframe["ticker"].unique())],
        names=["date", "ticker"],
    )
    return dataframe.set_index(["date", "ticker"]).reindex(grid).reset_index()


def select_time_range(dataframe: pd.DataFrame, start: str | None, end: str | None) -> pd.DataFrame:
    """Select time range of dataframe.

    Args:
        dataframe (pd.DataFrame): dataframe to select time range for.
        start (str | None, optional): start date of dataframe. Defaults to None.
        end (str | None, optional): max date of dataframe. Defaults to None.

    Returns:
        pd.DataFrame: dataframe with selected time range.
    """
    if start is not None:
        dataframe = dataframe[dataframe.date.dt.date >= pd.to_datetime(start).date()]

    if end is not None:
        dataframe = dataframe[dataframe.date.dt.date < pd.to_datetime(end).date()]

    return dataframe


def clean_data(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Clean the data.

    Tickers keep their NaN rows on dates without prices; the environment decides
    whether it can trade them.

    Args:
        dataframe (pd.DataFrame): Dataframe to clean.

    Returns:
        pd.DataFrame: Cleaned dataframe, indexed by day number.
    """
    df = dataframe.copy()
    df.sort_values(["date", "ticker"], ignore_index=True, inplace=True)
    df.index = df.date.factorize()[0]
    return df
