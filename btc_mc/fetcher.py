"""BTC OHLC data fetching from exchange APIs."""

from typing import List

import pandas as pd
import requests


class FetchError(Exception):
    """Error raised during data fetching."""

    pass


class BinanceFetcher:
    """Fetch OHLC data from Binance public API."""

    BASE_URL = "https://api.binance.com/api/v3"

    def __init__(self, symbol: str, interval: str):
        """
        Initialize Binance fetcher.

        Args:
            symbol: Trading pair symbol (e.g., BTCUSDT)
            interval: Candle interval (e.g., 1d, 1h, 1m)
        """
        self.symbol = symbol
        self.interval = interval

    def fetch_ohlc(self, start_time: int, end_time: int) -> pd.DataFrame:
        """
        Fetch OHLC klines data from Binance API.

        Args:
            start_time: Start timestamp in milliseconds
            end_time: End timestamp in milliseconds

        Returns:
            DataFrame with columns [timestamp, open, high, low, close, volume]

        Raises:
            FetchError: If API request fails or data is invalid
        """
        all_data: List[List] = []
        current_start = start_time

        # Binance returns max 1000 candles per request - paginate if needed
        while current_start < end_time:
            params = {
                "symbol": self.symbol,
                "interval": self.interval,
                "startTime": current_start,
                "endTime": end_time,
                "limit": 1000,
            }

            try:
                response = requests.get(f"{self.BASE_URL}/klines", params=params, timeout=30)
                response.raise_for_status()
            except requests.ConnectionError as e:
                raise FetchError(
                    "[ERROR] Fetcher: Failed to connect to Binance API\n"
                    "  Error: Network connection failed\n"
                    "  Fix: Check internet connection or try again later"
                ) from e
            except requests.Timeout as e:
                raise FetchError(
                    "[ERROR] Fetcher: Request timed out\n"
                    "  Error: API did not respond within 30 seconds\n"
                    "  Fix: Try again later or check network connection"
                ) from e
            except requests.HTTPError as e:
                if response.status_code == 404 or response.status_code == 400:
                    raise FetchError(
                        f"[ERROR] Fetcher: Invalid symbol '{self.symbol}'\n"
                        f"  Error: Symbol not found on Binance\n"
                        f"  Fix: Check symbol spelling (e.g., BTCUSDT, ETHUSDT)"
                    ) from e
                raise FetchError(
                    f"[ERROR] Fetcher: HTTP error {response.status_code}\n"
                    f"  Error: {e}\n"
                    f"  Fix: Check Binance API status or try again later"
                ) from e

            data = response.json()

            if not data:
                break

            all_data.extend(data)

            # Move to next batch
            current_start = data[-1][0] + 1

        if not all_data:
            raise FetchError(
                f"[ERROR] Fetcher: No data returned from Binance\n"
                f"  Symbol: {self.symbol}\n"
                f"  Interval: {self.interval}\n"
                f"  Fix: Check symbol and date range"
            )

        # Parse data into DataFrame
        # Binance klines format: [timestamp, open, high, low, close, volume, ...]
        df = pd.DataFrame(
            all_data,
            columns=[
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "close_time",
                "quote_volume",
                "trades",
                "taker_buy_base",
                "taker_buy_quote",
                "ignore",
            ],
        )

        # Convert to proper types
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df["open"] = df["open"].astype(float)
        df["high"] = df["high"].astype(float)
        df["low"] = df["low"].astype(float)
        df["close"] = df["close"].astype(float)
        df["volume"] = df["volume"].astype(float)

        # Keep only relevant columns
        df = df[["timestamp", "open", "high", "low", "close", "volume"]]
        df.set_index("timestamp", inplace=True)

        return df

    def validate_data(self, df: pd.DataFrame, min_data_points: int = 30) -> None:
        """
        Validate fetched data quality.

        Args:
            df: DataFrame to validate
            min_data_points: Minimum required data points

        Raises:
            FetchError: If data quality issues detected
        """
        if len(df) < min_data_points:
            raise FetchError(
                f"[ERROR] Fetcher: Insufficient historical data\n"
                f"  Got: {len(df)} data points\n"
                f"  Need: At least {min_data_points} data points for Monte Carlo simulation\n"
                f"  Fix: Increase lookback_days or adjust date range in config"
            )

        # Check for NaN values
        if df[["open", "high", "low", "close"]].isna().any().any():
            raise FetchError(
                "[ERROR] Fetcher: Data quality issue - found NaN values in price fields\n"
                "  Fix: Try different date range or symbol"
            )


class ExchangeFactory:
    """Factory for creating exchange fetchers."""

    @staticmethod
    def create(source: str, symbol: str, interval: str):
        """
        Create exchange fetcher based on source.

        Args:
            source: Exchange name (e.g., 'binance')
            symbol: Trading pair symbol
            interval: Candle interval

        Returns:
            Fetcher instance

        Raises:
            ValueError: If unsupported exchange
        """
        if source.lower() == "binance":
            return BinanceFetcher(symbol, interval)
        raise ValueError(
            f"[ERROR] Config: Unsupported exchange '{source}'\n"
            f"  Supported: binance\n"
            f"  Fix: Set data_source to 'binance' in config.yaml"
        )
