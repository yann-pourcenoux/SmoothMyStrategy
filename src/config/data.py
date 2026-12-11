"""Module to hold the config for the data."""

from dataclasses import field

import omegaconf
import pydantic

from data.universe import universe_pool, universe_tickers

# Lets configs list a pool's tickers: `tickers: ${universe_pool:etfs_eur,train}`
omegaconf.OmegaConf.register_new_resolver("universe_pool", universe_pool)


@pydantic.dataclasses.dataclass
class DataPreprocessingConfigSchema:
    """Configuration for DataPreprocessing.

    Attributes:
        technical_indicators (list[str]): list of technical indicators to use.
        start_date (str): start date to use for the data.
        end_date (str): end date to use for the data.
    """

    technical_indicators: list[str] = field(default_factory=list)
    start_date: str = field(default_factory=str)
    end_date: str = field(default_factory=str)


@pydantic.dataclasses.dataclass
class DataLoaderConfigSchema:
    """Configuration for DataLoader.

    Attributes:
        universe (str): universe the tickers belong to (src/data/universes/<universe>.yaml).
        tickers (list[str]): list of tickers to load data for, all in the universe.
    """

    universe: str = "etfs_eur"
    tickers: list[str] = field(default_factory=list)

    @pydantic.model_validator(mode="after")
    def check_and_sort_tickers(self) -> "DataLoaderConfigSchema":
        """Reject tickers outside the universe and sort the tickers."""
        unknown = sorted(set(self.tickers) - set(universe_tickers(self.universe)))
        if unknown:
            raise ValueError(f"Tickers not in universe {self.universe!r}: {unknown}")
        self.tickers = sorted(self.tickers)
        return self
