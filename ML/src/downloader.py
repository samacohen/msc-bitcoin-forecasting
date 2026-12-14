import os
import pandas as pd
import yfinance as yf
from fredapi import Fred
import time
import io
from datetime import datetime, timedelta
from pathlib import Path
import requests
from config import (
    START_DATE,
    END_DATE,
    FACTORS_XLSX_PATH,
    DOWNLOAD_DIR,
    FRED_API_KEY,
    COMBINED_DATA
)

FRED = Fred(api_key=FRED_API_KEY)
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

def download_yahoo_data(ticker, factor_name, start_date, end_date):
    """Download data from Yahoo Finance with standardized format."""
    try:
        print(f"[Yahoo] Downloading {ticker} ({factor_name})...")
        yf_ticker = yf.Ticker(ticker)
        data = yf_ticker.history(start=start_date, end=end_date, interval='1d')
        if data.empty:
            return None
        
        data.reset_index(inplace=True)
        data = data[['Date', 'Close']]
        data['Currency'] = yf_ticker.info.get('currency', 'USD')
        data['FactorName'] = factor_name
        data['Date'] = _normalize_date(data['Date'])
        return data
    except Exception as e:
        print(f"[Yahoo Error] {factor_name}: {e}")
        return None

def download_fred_data(ticker, factor_name, start_date, end_date):
    """Download data from FRED API with standardized format."""
    try:
        print(f"[FRED] Downloading {ticker} ({factor_name})...")
        start, end = _parse_date_range(start_date, end_date)
        series = FRED.get_series(ticker, observation_start=start, observation_end=end)
        if series is None or series.empty:
            return None
            
        df = pd.DataFrame(series, columns=['Close']).reset_index()
        df.columns = ['Date', 'Close']
        df['Date'] = _normalize_date(df['Date'])
        
        # Fill daily gaps with interpolation
        df = df.set_index('Date').asfreq('D')
        df['Close'] = df['Close'].interpolate(method='linear')
        df = df.reset_index()
        
        df['FactorName'] = factor_name
        df['Currency'] = "USD"
        return df
    except Exception as e:
        print(f"[FRED Error] {factor_name}: {e}")
        return None

def _normalize_date(date_series):
    """Normalize dates to UTC and remove timezone info."""
    return pd.to_datetime(date_series, utc=True).dt.normalize()

def _parse_date_range(start_date, end_date):
    """Parse date strings to date objects."""
    start = datetime.strptime(start_date, "%Y-%m-%d").date()
    end = datetime.strptime(end_date, "%Y-%m-%d").date()
    return start, end

def _validate_and_save_csv(data, factor_name):
    """Validate data and save to CSV with error handling."""
    if data is None or data.empty:
        return False
    if "Close" not in data.columns or data["Close"].isnull().all():
        return False
    
    safe_name = _sanitize_filename(factor_name)
    file_path = DOWNLOAD_DIR / f"{safe_name}.csv"
    data.to_csv(file_path, index=False)
    return True



def download_blockchain_data(start_date, end_date):
    """Download Bitcoin blockchain metrics from Blockchain.com API."""
    print("[Blockchain.com] Downloading historical metrics...")
    metrics = {
        "hash-rate": "Hashrate",
        "difficulty": "Network Difficulty", 
        "n-transactions": "Transaction Count",
        "output-volume": "Output Volume (BTC)",
        "miners-revenue": "Miners Revenue (USD)",
        "cost-per-transaction": "Cost Per Transaction (USD)",
        "transaction-fees": "Transaction Fees (USD)",
        "n-unique-addresses": "Unique BTC Addresses"
    }

    start_dt, end_dt = pd.to_datetime(start_date), pd.to_datetime(end_date)
    
    for chart_name, metric_name in metrics.items():
        try:
            url = f"https://api.blockchain.info/charts/{chart_name}?timespan=all&format=csv"
            response = requests.get(url, timeout=30)
            if response.status_code == 200:
                df = pd.read_csv(io.StringIO(response.text), names=["Date", "Close"], skiprows=1)
                df["Date"] = _normalize_date(df["Date"])
                df = df[(df["Date"] >= start_dt) & (df["Date"] <= end_dt)]
                df["FactorName"] = metric_name
                df["Currency"] = "USD"
                
                if _validate_and_save_csv(df, metric_name):
                    print(f"✅ Downloaded {metric_name}")
            else:
                print(f"Failed to fetch {metric_name}: {response.status_code}")
        except Exception as e:
            print(f"Error fetching {metric_name}: {e}")
        time.sleep(2)  # Rate limiting

def _download_exchange_rates(df_factors, start_date, end_date):
    """Download and cache exchange rate data."""
    fx_cache = {}
    fx_factors = df_factors[
        (df_factors['Category'] == "Exchange Rate") |
        (df_factors['Factors'].str.strip() == "US Dollar Index")
    ]
    
    for _, row in fx_factors.iterrows():
        fx_name, ticker = row['Factors'], row['Ticker']
        fx_data = download_yahoo_data(ticker, fx_name, start_date, end_date)
        if fx_data is None or fx_data.empty:
            continue
            
        fx_data = fx_data[["Date", "Close"]].rename(columns={"Close": "FX_Rate"})
        
        # Cache for currency conversion
        if fx_name == "US Dollar Index":
            fx_cache["USX"] = fx_data
        elif " to USD" in fx_name:
            fx_cache[fx_name.replace(" to USD", "")] = fx_data
            
        _validate_and_save_csv(fx_data, fx_name)
    
    return fx_cache

def _convert_to_usd(data, fx_cache):
    """Convert non-USD data to USD using cached exchange rates."""
    if data["Currency"].iloc[0] == "USD":
        return data
        
    currency = data["Currency"].iloc[0]
    fx_data = fx_cache.get("USX") if currency == "USX" else fx_cache.get(currency)
    
    if fx_data is None:
        return None
        
    data = pd.merge(data, fx_data, on="Date", how="left")
    data.dropna(subset=["FX_Rate"], inplace=True)
    data["Close"] *= data["FX_Rate"]
    data["Currency"] = "USD"
    data.drop(columns=["FX_Rate"], inplace=True)
    return data

def download_all_factors(start_date, end_date):
    """Download all factors from Yahoo Finance and FRED API."""
    df_factors = pd.read_excel(FACTORS_XLSX_PATH)
    df_factors.fillna("Unknown", inplace=True)
    
    # First download exchange rates for conversion
    fx_cache = _download_exchange_rates(df_factors, start_date, end_date)
    success_count = 0

    # Download all other factors
    for _, row in df_factors.iterrows():
        factor_name = row["Factors"]
        if row['Category'] == "Exchange Rate" or factor_name.strip() == "US Dollar Index":
            continue
            
        source, ticker = row["Source"].lower(), row["Ticker"]
        
        # Download data based on source
        if source == "yahoo":
            data = download_yahoo_data(ticker, factor_name, start_date, end_date)
        elif source == "fred":
            data = download_fred_data(ticker, factor_name, start_date, end_date)
        else:
            continue
            
        if data is None:
            continue
            
        # Convert to USD if needed
        data = _convert_to_usd(data, fx_cache)
        if data is None:
            continue
            
        if _validate_and_save_csv(data, factor_name):
            success_count += 1

    # Download blockchain metrics
    download_blockchain_data(start_date, end_date)
    print(f"\n✅ Downloaded and saved {success_count} factors.")

def merge_all_downloaded_data():
    """Merge all CSV files and create cleaned combined dataset."""
    print("\n🔄 Merging all downloaded CSVs...")
    all_data = []
    
    # Process all CSV files
    for file in os.listdir(DOWNLOAD_DIR):
        if not file.endswith(".csv") or file == "combined_data.csv":
            continue
            
        try:
            df = pd.read_csv(DOWNLOAD_DIR / file)
            df["Date"] = _normalize_date(df["Date"])
            df.dropna(subset=["Date"], inplace=True)
            
            # Handle different column names
            if "FX_Rate" in df.columns:
                df.rename(columns={"FX_Rate": "Close"}, inplace=True)
            
            # Validate essential columns
            if "Close" not in df.columns or df["Close"].isnull().all():
                continue
                
            if "FactorName" not in df.columns:
                df["FactorName"] = Path(file).stem
                
            all_data.append(df[["Date", "FactorName", "Close"]])
            
        except Exception as e:
            print(f"❌ Failed to read {file}: {e}")

    if not all_data:
        print("❌ No data available to merge.")
        return

    # Create pivot table
    combined = pd.concat(all_data, ignore_index=True)
    combined["Date"] = _normalize_date(combined["Date"])
    combined.dropna(subset=["Date"], inplace=True)
    
    pivot_df = combined.pivot_table(index="Date", columns="FactorName", values="Close", aggfunc="first")
    pivot_df.sort_index(inplace=True)
    pivot_df.to_csv("combined_data.csv")
    
    print(f"📦 Merged data saved to combined_data.csv")
    print(f"📊 Pivot shape: {pivot_df.shape[0]} rows × {pivot_df.shape[1]} factors")
    
    # Clean the data
    _clean_combined_data()

def _clean_combined_data():
    """Clean combined data by removing sparse columns and filling gaps."""
    print("🧼 Cleaning combined_data.csv...")
    df = pd.read_csv("combined_data.csv")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    
    # Remove columns with >90% missing values
    missing_ratio = df.isna().mean()
    cols_to_drop = missing_ratio[missing_ratio > 0.9].index
    df.drop(columns=cols_to_drop, inplace=True)
    print(f"❌ Dropped {len(cols_to_drop)} columns with >90% missing values")
    
    # Forward fill and remove remaining NaN rows
    df_cleaned = df.ffill().dropna()
    df_cleaned.to_csv(COMBINED_DATA, index=False)
    
    print(f"✅ Final cleaned data saved to {COMBINED_DATA}")
    print(f"📊 Final shape: {df_cleaned.shape[0]} rows × {df_cleaned.shape[1]} columns)")

def _sanitize_filename(name):
    """Clean filename by replacing invalid characters."""
    import re
    return re.sub(r'[^\w\s-]', '_', name).strip()

def main():
    """Main execution function for data downloading and merging."""
    print(f"🚀 Starting data download from {START_DATE} to {END_DATE}")
    download_all_factors(START_DATE, END_DATE)
    merge_all_downloaded_data()
    print("\n🎉 Data download and processing complete!")

if __name__ == "__main__":
    main()
