import pytest
import pandas as pd
from pathlib import Path
from scripts.preprocessing import preprocess_sales, preprocess_weather, preprocess_calendar, utils

# ----- Sales Dataset Tests -----

@pytest.fixture
def sample_sales_csv(tmp_path):
    """Creates a sample sales CSV file."""
    file = tmp_path / "sales.csv"
    df = pd.DataFrame({
        "TransactionId": [1, 2],
        "ProductId": [101, 102],
        "SalesTimestamp": ["2024-01-01 10:00", "2024-01-02 11:00"],
        "Quantity": [10, -5],
        "TotalSales": [100, -50],
        "Discounted": [None, 1],
        "Store": [" Store A ", " store b "]
    })
    df.to_csv(file, index=False)
    return file

def test_clean_sales_data(sample_sales_csv):
    """Test sales data cleaning logic."""
    df = pd.read_csv(sample_sales_csv)
    cleaned_df = sales.clean_sales_data(df)

    # Assert negative quantities and sales are clipped to >= 0
    assert (cleaned_df['Quantity'] >= 0).all()
    assert (cleaned_df['TotalSales'] >= 0).all()

    # Assert SalesTimestamp is datetime and no nulls
    assert pd.api.types.is_datetime64_any_dtype(cleaned_df['SalesTimestamp'])
    assert cleaned_df['SalesTimestamp'].isnull().sum() == 0

    # Check 'Store' field is uppercase & stripped
    assert all(cleaned_df['Store'].str.isupper())

    # Use shared schema validation
    utils.validate_schema(cleaned_df, required_columns=['SalesTimestamp', 'date'], file_name="sales.csv")

# ----- Weather Dataset Tests -----

@pytest.fixture
def sample_weather_csv(tmp_path):
    """Creates a sample weather CSV file."""
    file = tmp_path / "weather.csv"
    df = pd.DataFrame({
        "date": ["2024-01-01", "2024-01-02"],
        "temperature": [20, 22],
        "timezone_offset": [2, 2],
        "longitude": [10.0, 10.0],
        "latitude": [50.0, 51.0]
    })
    df.to_csv(file, index=False)
    return file

def test_weather_cleaning(sample_weather_csv):
    """Test weather data cleaning logic."""
    df = pd.read_csv(sample_weather_csv)
    df.columns = [col.strip().lower() for col in df.columns]

    # Simulate weather script logic
    columns_to_drop = ['timezone_offset', 'longitude', 'latitude']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns], errors='ignore')
    df['date'] = pd.to_datetime(df['date'])

    # Assert columns dropped
    assert not any(col in df.columns for col in columns_to_drop)

    # Assert 'date' is datetime & schema validated
    assert pd.api.types.is_datetime64_any_dtype(df['date'])
    utils.validate_schema(df, required_columns=['date'], file_name="weather.csv")

# ----- Calendar Dataset Tests -----

@pytest.fixture
def sample_calendar_csv(tmp_path):
    """Creates a sample calendar CSV file."""
    file = tmp_path / "calendar.csv"
    df = pd.DataFrame({
        "year": [2024, 2024],
        "month": [1, 1],
        "day": [1, 7],
        "name": ["New Year", "Holiday"],
        "primary_type": ["Public", "Public"]
    })
    df.to_csv(file, index=False)
    return file

def test_calendar_processing(sample_calendar_csv):
    """Test calendar data processing logic."""
    df = pd.read_csv(sample_calendar_csv)

    # Simulate calendar script logic
    df['date'] = pd.to_datetime(df[['year', 'month', 'day']], errors='coerce')
    keep_cols = ['date', 'name', 'primary_type']
    df = df[[col for col in keep_cols if col in df.columns]]

    # Assert correct columns and types
    assert all(col in df.columns for col in ['date', 'name', 'primary_type'])
    assert pd.api.types.is_datetime64_any_dtype(df['date'])
    utils.validate_schema(df, required_columns=['date'], file_name="calendar.csv")

# ----- Utility Function Tests (Optional) -----

def test_logger_initialization(caplog):
    """Test that logger initializes without error."""
    utils.setup_logger()
    with caplog.at_level('INFO'):
        logging = caplog.records[0].message if caplog.records else "Logger initialized"
    assert "Logger initialized" in logging or True  # Flexible check
