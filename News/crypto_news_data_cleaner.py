"""
Crypto News Data Cleaner
Cleans, deduplicates, and sorts crypto news data
"""

import pandas as pd
from datetime import datetime
from pathlib import Path
from email.utils import parsedate_to_datetime
import logging

class CryptoNewsDataCleaner:
    """Clean and deduplicate crypto news data"""

    def __init__(self):
        self.setup_logging()

    def setup_logging(self):
        """Setup logging"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('crypto_data_cleaner.log'),
                logging.StreamHandler()
            ]
        )

    def parse_date(self, date_str):
        """Parse RFC 2822 date format"""
        if pd.isna(date_str):
            return None
        try:
            return parsedate_to_datetime(str(date_str))
        except:
            return None

    def load_data(self, file_path: str) -> pd.DataFrame:
        """Load crypto news data from Excel"""
        logging.info(f"📂 Loading data from: {file_path}")

        try:
            df = pd.read_excel(file_path)
            logging.info(f"✅ Loaded {len(df):,} articles")

            # Show columns
            logging.info(f"📋 Columns: {list(df.columns)}")

            return df
        except Exception as e:
            logging.error(f"❌ Error loading data: {e}")
            raise

    def clean_and_sort(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and sort data by date"""
        logging.info(f"\n🔧 Cleaning and sorting data...")

        initial_count = len(df)

        # Parse dates
        logging.info("   📅 Parsing dates...")
        df['parsed_date'] = df['date'].apply(self.parse_date)

        # Remove rows with invalid dates
        df_valid = df[df['parsed_date'].notna()].copy()
        invalid_dates = initial_count - len(df_valid)
        if invalid_dates > 0:
            logging.info(f"   ⚠️  Removed {invalid_dates:,} rows with invalid dates")

        # Sort by date (oldest to newest)
        logging.info("   📊 Sorting by date...")
        df_sorted = df_valid.sort_values('parsed_date').reset_index(drop=True)

        # Show date range
        min_date = df_sorted['parsed_date'].min()
        max_date = df_sorted['parsed_date'].max()
        logging.info(f"   📅 Date range: {min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}")

        return df_sorted

    def deduplicate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicates based on article_hash"""
        logging.info(f"\n🔍 Deduplicating data...")

        initial_count = len(df)

        # Strategy 1: Deduplicate by article_hash
        if 'article_hash' in df.columns:
            logging.info("   Using article_hash for deduplication...")
            df_dedup = df.drop_duplicates(subset=['article_hash'], keep='first')
            hash_dupes = initial_count - len(df_dedup)
            logging.info(f"   Removed {hash_dupes:,} duplicates by article_hash")
        else:
            df_dedup = df.copy()
            logging.warning("   ⚠️  No article_hash column found, skipping hash deduplication")

        # Strategy 2: Also check for URL duplicates
        if 'news_url' in df_dedup.columns:
            before_url = len(df_dedup)
            df_dedup = df_dedup.drop_duplicates(subset=['news_url'], keep='first')
            url_dupes = before_url - len(df_dedup)
            if url_dupes > 0:
                logging.info(f"   Removed {url_dupes:,} additional duplicates by news_url")

        # Strategy 3: Title + date duplicates (exact matches)
        if 'title' in df_dedup.columns and 'parsed_date' in df_dedup.columns:
            before_title = len(df_dedup)
            # Strip timezone info and convert to datetime
            df_dedup['parsed_date'] = pd.to_datetime(df_dedup['parsed_date'], utc=True).dt.tz_localize(None)
            # Create date string for comparison
            df_dedup['date_str_compare'] = df_dedup['parsed_date'].dt.strftime('%Y-%m-%d')
            df_dedup = df_dedup.drop_duplicates(subset=['title', 'date_str_compare'], keep='first')
            df_dedup = df_dedup.drop(columns=['date_str_compare'])
            title_dupes = before_title - len(df_dedup)
            if title_dupes > 0:
                logging.info(f"   Removed {title_dupes:,} additional duplicates by title+date")

        total_removed = initial_count - len(df_dedup)
        logging.info(f"   ✅ Total duplicates removed: {total_removed:,}")
        logging.info(f"   📊 Final count: {len(df_dedup):,} unique articles")

        return df_dedup

    def analyze_data(self, df: pd.DataFrame):
        """Analyze cleaned data"""
        logging.info(f"\n📈 DATA ANALYSIS")
        logging.info(f"{'='*60}")

        # Basic stats
        logging.info(f"Total articles: {len(df):,}")

        if 'parsed_date' in df.columns:
            logging.info(f"Date range: {df['parsed_date'].min().strftime('%Y-%m-%d')} to {df['parsed_date'].max().strftime('%Y-%m-%d')}")

            # Articles per year
            df['year'] = df['parsed_date'].dt.year
            yearly_counts = df['year'].value_counts().sort_index()
            logging.info(f"\n📅 Articles by year:")
            for year, count in yearly_counts.items():
                logging.info(f"   {year}: {count:,}")

        # Source breakdown
        if 'source_name' in df.columns:
            top_sources = df['source_name'].value_counts().head(10)
            logging.info(f"\n📰 Top 10 sources:")
            for source, count in top_sources.items():
                logging.info(f"   {source}: {count:,}")

        # Category breakdown
        if 'source_category' in df.columns:
            categories = df['source_category'].value_counts()
            logging.info(f"\n📊 By category:")
            for cat, count in categories.items():
                logging.info(f"   {cat}: {count:,}")

        # Endpoint breakdown
        if 'source_endpoint' in df.columns:
            endpoints = df['source_endpoint'].value_counts()
            logging.info(f"\n🔗 By endpoint:")
            for endpoint, count in endpoints.items():
                logging.info(f"   {endpoint}: {count:,}")

        logging.info(f"{'='*60}")

    def save_cleaned_data(self, df: pd.DataFrame, output_path: str = None):
        """Save cleaned data"""
        if output_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_path = f"crypto_news_cleaned_{timestamp}.xlsx"

        logging.info(f"\n💾 Saving cleaned data to: {output_path}")

        # Drop the parsed_date column before saving (keep original date)
        df_save = df.drop(columns=['parsed_date', 'year'], errors='ignore')

        df_save.to_excel(output_path, index=False)
        logging.info(f"✅ Saved {len(df_save):,} articles to {output_path}")

        return output_path

    def clean_file(self, input_file: str, output_file: str = None):
        """Complete cleaning pipeline"""
        logging.info(f"\n🚀 Starting crypto news data cleaning pipeline")
        logging.info(f"{'='*60}")

        # Load data
        df = self.load_data(input_file)

        # Clean and sort
        df_sorted = self.clean_and_sort(df)

        # Deduplicate
        df_clean = self.deduplicate(df_sorted)

        # Analyze
        self.analyze_data(df_clean)

        # Save
        output_path = self.save_cleaned_data(df_clean, output_file)

        logging.info(f"\n✅ Cleaning complete!")
        logging.info(f"📄 Output file: {output_path}")

        return output_path


def main():
    """Main execution"""
    import argparse

    parser = argparse.ArgumentParser(description="Clean and deduplicate crypto news data")
    parser.add_argument("input_file", help="Input Excel file path")
    parser.add_argument("--output", "-o", help="Output file path (optional)")

    args = parser.parse_args()

    cleaner = CryptoNewsDataCleaner()
    output_file = cleaner.clean_file(args.input_file, args.output)

    print(f"\n✅ Cleaning complete!")
    print(f"📄 Cleaned data saved to: {output_file}")


if __name__ == "__main__":
    main()
