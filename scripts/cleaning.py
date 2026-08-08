"""Reusable cleaning functions for the Online Retail II transaction data.

The functions in this module intentionally preserve the analytical decisions
made in ``01_data_discovery.ipynb``. Each function returns a new DataFrame so
callers can inspect a stage without unexpectedly mutating the source data.
"""

from __future__ import annotations

import pandas as pd


def build_description_lookup(df: pd.DataFrame) -> pd.Series:
    """Build a StockCode-to-Description lookup from non-missing values.

    If a stock code has multiple descriptions, the first description in input
    row order is retained, matching the notebook's original behavior.

    Args:
        df: Transaction data containing ``StockCode`` and ``Description``.

    Returns:
        A Series indexed by ``StockCode`` with the corresponding description.
    """
    return (
        df[df["Description"].notna()]
        .drop_duplicates(subset=["StockCode"])
        .set_index("StockCode")["Description"]
    )


def recover_missing_descriptions(df: pd.DataFrame) -> pd.DataFrame:
    """Fill recoverable missing descriptions using the stock code.

    Rows that still have no description are left unchanged for the cleaning
    pipeline to handle explicitly.

    Args:
        df: Transaction data containing ``StockCode`` and ``Description``.

    Returns:
        A copy of ``df`` with recoverable descriptions filled.
    """
    cleaned = df.copy()
    description_lookup = build_description_lookup(cleaned)
    cleaned["Description"] = cleaned["Description"].fillna(
        cleaned["StockCode"].map(description_lookup)
    )
    return cleaned


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the notebook's core transaction-cleaning decisions.

    The sequence is unchanged: copy the source, remove exact duplicates,
    convert ``InvoiceDate``, recover descriptions, remove unrecoverable
    missing descriptions, and add the negative-quantity return flag.

    Args:
        df: Raw transaction data.

    Returns:
        The cleaned transaction data.
    """
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates()
    cleaned["InvoiceDate"] = pd.to_datetime(cleaned["InvoiceDate"])
    cleaned = recover_missing_descriptions(cleaned)
    cleaned = cleaned.dropna(subset=["Description"])
    cleaned["IsNegativeQuantity"] = cleaned["Quantity"] < 0
    return cleaned


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the revenue and calendar features used by the analysis.

    ``Revenue`` includes negative quantities, matching the notebook's
    existing net-revenue calculation.

    Args:
        df: Cleaned data with ``Quantity``, ``Price``, and ``InvoiceDate``.

    Returns:
        A copy of ``df`` with the derived features added.
    """
    enriched = df.copy()
    enriched["Revenue"] = enriched["Quantity"] * enriched["Price"]
    enriched["Year"] = enriched["InvoiceDate"].dt.year
    enriched["Month"] = enriched["InvoiceDate"].dt.month
    enriched["MonthName"] = enriched["InvoiceDate"].dt.month_name()
    enriched["Weekday"] = enriched["InvoiceDate"].dt.day_name()
    return enriched


def add_gross_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Add gross revenue, excluding negative-quantity transactions.

    The calculation matches the notebook's existing
    ``Quantity.clip(lower=0) * Price`` formula.

    Args:
        df: Transaction data containing ``Quantity`` and ``Price``.

    Returns:
        A copy of ``df`` with ``GrossRevenue`` added.
    """
    enriched = df.copy()
    enriched["GrossRevenue"] = (
        enriched["Quantity"].clip(lower=0) * enriched["Price"]
    )
    return enriched
