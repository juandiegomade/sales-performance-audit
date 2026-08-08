"""Reusable business-analysis functions for the cleaned sales data.

This module intentionally contains no plotting, printing, or data-cleaning
logic. Functions aggregate or summarize the data and return their results for
the notebook or another presentation layer to display.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd


def _require_columns(
    df: pd.DataFrame,
    required_columns: Iterable[str],
    function_name: str,
) -> None:
    """Validate that a DataFrame contains the required analysis columns."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{function_name} requires a pandas DataFrame.")

    missing_columns = sorted(set(required_columns).difference(df.columns))
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(
            f"{function_name} is missing required columns: {missing}."
        )


def _validate_limit(n: int, function_name: str) -> None:
    """Validate a positive integer result limit."""
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError(
            f"{function_name} requires n to be a positive integer."
        )


def _add_average_order_value(summary: pd.DataFrame) -> pd.DataFrame:
    """Add order-level average order value to an aggregate DataFrame."""
    summary["Avg_Order_Value"] = summary["Revenue"].div(summary["Orders"])
    return summary


def executive_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Calculate high-level metrics for the executive overview.

    Missing customer IDs are excluded by pandas' default ``nunique``
    behavior, matching the customer-level analytical convention used in the
    project. Negative transactions are identified by ``Quantity < 0``.

    Args:
        df: Cleaned transaction data.

    Returns:
        A dictionary containing transaction, customer, product, geography,
        date-range, revenue, and negative-transaction metrics.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
        ValueError: If required columns are missing.
    """
    required_columns = {
        "Invoice",
        "Customer ID",
        "StockCode",
        "Country",
        "InvoiceDate",
        "Revenue",
        "Quantity",
    }
    _require_columns(df, required_columns, "executive_summary")

    return {
        "total_transactions": int(len(df)),
        "unique_invoices": int(df["Invoice"].nunique()),
        "unique_customers": int(df["Customer ID"].nunique()),
        "unique_products": int(df["StockCode"].nunique()),
        "countries": int(df["Country"].nunique()),
        "date_range": {
            "start": df["InvoiceDate"].min(),
            "end": df["InvoiceDate"].max(),
        },
        "total_revenue": df["Revenue"].sum(),
        "negative_transactions": int(df["Quantity"].lt(0).sum()),
    }


def monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize revenue, orders, customers, and AOV by month.

    Average order value is calculated at the order level as monthly revenue
    divided by the number of distinct invoices. Customer counts exclude rows
    with missing customer IDs.

    Args:
        df: Cleaned transaction data containing a numeric ``Month`` column.

    Returns:
        A DataFrame with one row per month, sorted in ascending month order.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
        ValueError: If required columns are missing.
    """
    required_columns = {"Month", "Revenue", "Invoice", "Customer ID"}
    _require_columns(df, required_columns, "monthly_summary")

    summary = (
        df.groupby("Month", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Orders=("Invoice", "nunique"),
        )
    )
    customer_counts = (
        df.loc[df["Customer ID"].notna()]
        .groupby("Month", as_index=False)
        .agg(UniqueCustomers=("Customer ID", "nunique"))
    )
    summary = summary.merge(customer_counts, on="Month", how="left")
    summary["UniqueCustomers"] = (
        summary["UniqueCustomers"].fillna(0).astype(int)
    )
    return _add_average_order_value(summary)


def country_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize revenue, orders, customers, and AOV by country.

    Customer counts exclude missing customer IDs. The result is sorted from
    highest to lowest revenue.

    Args:
        df: Cleaned transaction data.

    Returns:
        A revenue-sorted DataFrame with one row per country.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
        ValueError: If required columns are missing.
    """
    required_columns = {"Country", "Revenue", "Invoice", "Customer ID"}
    _require_columns(df, required_columns, "country_summary")

    summary = (
        df.groupby("Country", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Orders=("Invoice", "nunique"),
            Customers=("Customer ID", "nunique"),
        )
    )
    summary = _add_average_order_value(summary)
    return summary.sort_values(
        "Revenue", ascending=False, kind="stable"
    ).reset_index(drop=True)


def product_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize revenue, quantity, and orders by stock code.

    When a stock code has multiple descriptions, the first non-missing
    description in input order is retained for display. Quantity sold keeps
    the sign of the source data, so returns reduce the total quantity.

    Args:
        df: Cleaned transaction data.

    Returns:
        A revenue-sorted DataFrame with one row per stock code.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
        ValueError: If required columns are missing.
    """
    required_columns = {
        "StockCode",
        "Description",
        "Revenue",
        "Quantity",
        "Invoice",
    }
    _require_columns(df, required_columns, "product_summary")

    summary = (
        df.groupby("StockCode", as_index=False, dropna=False)
        .agg(
            Description=("Description", "first"),
            Revenue=("Revenue", "sum"),
            QuantitySold=("Quantity", "sum"),
            Orders=("Invoice", "nunique"),
        )
        .sort_values("Revenue", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    return summary


def top_products(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return the highest-revenue products.

    Args:
        df: Cleaned transaction data.
        n: Number of products to return. Must be a positive integer.

    Returns:
        The top ``n`` rows from :func:`product_summary`.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
        ValueError: If required columns are missing or ``n`` is invalid.
    """
    _validate_limit(n, "top_products")
    return product_summary(df).head(n).copy()


def customer_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize revenue, orders, and AOV for each identified customer.

    Rows with missing customer IDs are excluded because they cannot support
    customer-level analysis.

    Args:
        df: Cleaned transaction data.

    Returns:
        A revenue-sorted DataFrame with one row per identified customer.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
        ValueError: If required columns are missing.
    """
    required_columns = {"Customer ID", "Revenue", "Invoice"}
    _require_columns(df, required_columns, "customer_summary")

    identified_customers = df.loc[df["Customer ID"].notna()]
    summary = (
        identified_customers.groupby("Customer ID", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Orders=("Invoice", "nunique"),
        )
    )
    summary = _add_average_order_value(summary)
    return summary.sort_values(
        "Revenue", ascending=False, kind="stable"
    ).reset_index(drop=True)


def top_customers(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Return the highest-revenue identified customers.

    Args:
        df: Cleaned transaction data.
        n: Number of customers to return. Must be a positive integer.

    Returns:
        The top ``n`` rows from :func:`customer_summary`.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
        ValueError: If required columns are missing or ``n`` is invalid.
    """
    _validate_limit(n, "top_customers")
    return customer_summary(df).head(n).copy()


def negative_transaction_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize the volume and revenue impact of negative transactions.

    A negative transaction is a row where ``Quantity < 0``. The percentage is
    calculated against all rows in ``df``. Products are ranked by the most
    negative revenue impact first, so the largest absolute impact appears at
    the top of the returned product DataFrame.

    Args:
        df: Cleaned transaction data.

    Returns:
        A dictionary containing ``count``, ``percentage``, ``revenue_impact``,
        and a ``products_most_affected`` DataFrame.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
        ValueError: If required columns are missing.
    """
    required_columns = {"Quantity", "Revenue", "StockCode", "Description"}
    _require_columns(df, required_columns, "negative_transaction_summary")

    negative_transactions = df.loc[df["Quantity"] < 0]
    negative_count = int(len(negative_transactions))
    total_transactions = len(df)
    percentage = (
        negative_count / total_transactions * 100
        if total_transactions
        else 0.0
    )
    products_most_affected = (
        negative_transactions.groupby(
            ["StockCode", "Description"],
            as_index=False,
            dropna=False,
        )
        .agg(
            NegativeTransactionCount=("Quantity", "size"),
            NegativeQuantity=("Quantity", "sum"),
            RevenueImpact=("Revenue", "sum"),
        )
        .sort_values("RevenueImpact", ascending=True, kind="stable")
        .reset_index(drop=True)
    )

    return {
        "count": negative_count,
        "percentage": percentage,
        "revenue_impact": negative_transactions["Revenue"].sum(),
        "products_most_affected": products_most_affected,
    }
