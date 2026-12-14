"""
CryptoNews API Downloader
Comprehensive news data downloader for cryptonews-api.com with progress tracking
Supports historical data back to 2020
"""

import requests
import pandas as pd
import json
import time
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import os
import sys
import hashlib
from pathlib import Path
from email.utils import parsedate_to_datetime


class RateLimiter:
    """Simple rate limiter with 1-second delay between requests"""

    def __init__(self, delay_seconds=1.0):
        self.delay_seconds = delay_seconds
        self.last_call_time = None

        logging.info(f"Rate limiter: {delay_seconds}s delay between requests")

    def wait_if_needed(self):
        """Wait if necessary to maintain delay between requests"""
        if self.last_call_time is not None:
            elapsed = time.time() - self.last_call_time
            if elapsed < self.delay_seconds:
                sleep_time = self.delay_seconds - elapsed
                time.sleep(sleep_time)

        self.last_call_time = time.time()


class ProgressTracker:
    """Track progress and save state for recovery"""

    def __init__(self, progress_file="crypto_download_progress.json"):
        self.progress_file = progress_file
        self.state = self.load_progress()

    def load_progress(self) -> Dict:
        """Load progress from file"""
        if os.path.exists(self.progress_file):
            try:
                with open(self.progress_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logging.warning(f"Could not load progress file: {e}")

        return {
            'last_run': None,
            'completed_date_ranges': {},
            'failed_requests': [],
            'total_articles_collected': 0
        }

    def save_progress(self):
        """Save current progress to file"""
        try:
            with open(self.progress_file, 'w') as f:
                json.dump(self.state, f, indent=2, default=str)
        except Exception as e:
            logging.error(f"Could not save progress: {e}")

    def mark_date_range_progress(self, endpoint: str, date_range: str, page: int, articles_count: int):
        """Mark progress for a date range"""
        if endpoint not in self.state['completed_date_ranges']:
            self.state['completed_date_ranges'][endpoint] = {}

        if date_range not in self.state['completed_date_ranges'][endpoint]:
            self.state['completed_date_ranges'][endpoint][date_range] = {'max_page': -1, 'articles': 0}

        self.state['completed_date_ranges'][endpoint][date_range]['max_page'] = max(
            self.state['completed_date_ranges'][endpoint][date_range]['max_page'], page
        )
        self.state['completed_date_ranges'][endpoint][date_range]['articles'] += articles_count
        self.state['total_articles_collected'] += articles_count
        self.save_progress()

    def should_skip(self, endpoint: str, date_range: str, page: int) -> bool:
        """Check if this request should be skipped (already completed)"""
        if endpoint in self.state['completed_date_ranges']:
            if date_range in self.state['completed_date_ranges'][endpoint]:
                return page <= self.state['completed_date_ranges'][endpoint][date_range]['max_page']
        return False


class CryptoNewsDownloader:
    """Main news downloader class for cryptonews-api.com"""

    def __init__(self, api_token: str, output_dir: str = str(Path(__file__).resolve().parent / "crypto_news_data")):
        self.api_token = api_token
        self.base_url = "https://cryptonews-api.com/api/v1"
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        # Initialize components
        self.rate_limiter = RateLimiter(delay_seconds=1.0)
        self.progress = ProgressTracker()

        # Setup logging
        self.setup_logging()

        # Data storage
        self.all_articles = []
        self.failed_requests = []

        logging.info(f"CryptoNews API Downloader initialized")
        logging.info(f"Output directory: {self.output_dir}")
        logging.info(f"Previously collected: {self.progress.state.get('total_articles_collected', 0)} articles")

    def setup_logging(self):
        """Setup logging configuration"""
        log_file = self.output_dir / "download.log"

        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )

    def make_request(self, endpoint: str, params: Dict) -> Tuple[bool, Dict]:
        """Make API request with error handling and retries"""
        params['token'] = self.api_token
        url = f"{self.base_url}{endpoint}"

        max_retries = 3
        for attempt in range(max_retries):
            try:
                # Rate limiting
                self.rate_limiter.wait_if_needed()

                # Make request
                response = requests.get(url, params=params, timeout=30)

                if response.status_code == 200:
                    data = response.json()
                    logging.debug(f"Success: {endpoint} -> Response received")
                    return True, data

                elif response.status_code == 429:  # Rate limit
                    wait_time = 60 * (attempt + 1)
                    logging.warning(f"Rate limited, waiting {wait_time}s (attempt {attempt+1})")
                    time.sleep(wait_time)
                    continue

                elif response.status_code == 401:  # Authentication error
                    logging.error(f"Authentication failed - check API token")
                    return False, {}

                else:
                    logging.warning(f"HTTP {response.status_code}: {response.text[:200]}")
                    if attempt == max_retries - 1:
                        return False, {}

            except requests.exceptions.Timeout:
                logging.warning(f"Request timeout (attempt {attempt+1})")
                time.sleep(5)

            except Exception as e:
                logging.error(f"Request exception: {e} (attempt {attempt+1})")
                time.sleep(5)

        # Record failed request
        self.failed_requests.append({
            'endpoint': endpoint,
            'params': params,
            'timestamp': datetime.now().isoformat(),
            'error': 'Max retries exceeded'
        })

        return False, {}

    def format_date_range(self, start_date: datetime, end_date: datetime) -> str:
        """Format date range for API (MMDDYYYY-MMDDYYYY)"""
        start_str = start_date.strftime('%m%d%Y')
        end_str = end_date.strftime('%m%d%Y')
        return f"{start_str}-{end_str}"

    def split_date_range(self, start_date: datetime, end_date: datetime, days: int = 14) -> List[Tuple[datetime, datetime]]:
        """Split date range into smaller chunks"""
        ranges = []
        current_start = start_date

        while current_start < end_date:
            current_end = min(current_start + timedelta(days=days-1), end_date)
            ranges.append((current_start, current_end))
            current_start = current_end + timedelta(days=1)

        return ranges

    def generate_article_hash(self, article: Dict) -> str:
        """Generate unique hash for article deduplication"""
        content = ""
        for field in ['title', 'news_url', 'text', 'source_name']:
            if field in article and article[field]:
                content += str(article[field])

        return hashlib.md5(content.encode()).hexdigest()

    def load_existing_temp_file(self) -> Optional[datetime]:
        """Load existing temp file and return the latest date"""
        temp_file = self.output_dir / "temp_crypto_news.xlsx"

        if not temp_file.exists():
            print("No existing temp file found. Starting from scratch.")
            return None

        try:
            print(f"📂 Found existing temp file: {temp_file}")
            df = pd.read_excel(temp_file)

            if df.empty:
                print("   Temp file is empty. Starting from scratch.")
                return None

            print(f"   Loaded {len(df)} existing articles")

            # Convert DataFrame back to list of dictionaries
            self.all_articles = df.to_dict('records')

            # Find the latest date in the file
            date_column = None
            for col in ['date', 'Date', 'published_date', 'publishedDate']:
                if col in df.columns:
                    date_column = col
                    break

            if not date_column:
                print("   ⚠️  Could not find date column. Starting from scratch.")
                return None

            # Parse dates and find the latest
            latest_date = None
            for date_str in df[date_column].dropna():
                try:
                    # Try parsing RFC 2822 format (e.g., "Fri, 30 Oct 2020 13:16:33 -0400")
                    parsed_date = parsedate_to_datetime(str(date_str))
                    if latest_date is None or parsed_date > latest_date:
                        latest_date = parsed_date
                except Exception as e:
                    # Try ISO format
                    try:
                        parsed_date = datetime.fromisoformat(str(date_str).replace('Z', '+00:00'))
                        if latest_date is None or parsed_date > latest_date:
                            latest_date = parsed_date
                    except:
                        continue

            if latest_date:
                # Add one day to start from the day after the last downloaded date
                # Remove timezone info to make it comparable with naive datetime
                latest_date_naive = latest_date.replace(tzinfo=None)
                resume_date = latest_date_naive + timedelta(days=1)
                print(f"   📅 Latest article date: {latest_date_naive.strftime('%Y-%m-%d')}")
                print(f"   ▶️  Will resume from: {resume_date.strftime('%Y-%m-%d')}")
                return resume_date
            else:
                print("   ⚠️  Could not parse any dates. Starting from scratch.")
                return None

        except Exception as e:
            print(f"   ⚠️  Error loading temp file: {e}")
            print("   Starting from scratch.")
            return None

    def download_alltickers_news(self, start_date: datetime, end_date: datetime,
                                 items_per_page: int = 100) -> List[Dict]:
        """Download all cryptocurrency news for date range"""
        print(f"\n{'='*60}")
        print(f"📥 DOWNLOADING ALL TICKERS NEWS")
        print(f"{'='*60}")
        print(f"Date range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
        logging.info(f"Downloading all tickers news from {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}...")

        articles = []
        date_ranges = self.split_date_range(start_date, end_date, days=14)

        print(f"Split into {len(date_ranges)} date ranges (14 days each)")
        logging.info(f"Split into {len(date_ranges)} date ranges")

        for idx, (range_start, range_end) in enumerate(date_ranges, 1):
            date_range_str = self.format_date_range(range_start, range_end)
            date_key = f"{range_start.strftime('%Y-%m-%d')}_{range_end.strftime('%Y-%m-%d')}"

            print(f"\n📅 Date Range {idx}/{len(date_ranges)}: {range_start.strftime('%Y-%m-%d')} to {range_end.strftime('%Y-%m-%d')}")
            logging.info(f"  Processing date range: {date_key}")

            page = 1
            max_pages = 50  # Safety limit

            while page <= max_pages:
                # Skip if already completed
                if self.progress.should_skip('alltickers', date_key, page):
                    print(f"   ⏭️  Skipping page {page} (already completed)")
                    logging.debug(f"    Skipping page {page} (already completed)")
                    page += 1
                    continue

                print(f"   🔄 Fetching page {page}... (requesting {items_per_page} items)", end='', flush=True)

                params = {
                    'section': 'alltickers',
                    'items': items_per_page,
                    'page': page,
                    'date': date_range_str
                }

                success, data = self.make_request('/category', params)

                if not success:
                    print(f" ❌ FAILED")
                    logging.warning(f"    Failed to fetch page {page} for {date_key}")
                    break

                # Extract articles from response
                if 'data' in data and isinstance(data['data'], list):
                    page_articles = data['data']
                elif isinstance(data, list):
                    page_articles = data
                else:
                    print(f" ⚠️  Unexpected response format")
                    logging.warning(f"    Unexpected response format for page {page}")
                    break

                if not page_articles:
                    print(f" ✅ No more articles")
                    logging.info(f"    No more articles at page {page}")
                    break

                # Add metadata to articles
                for article in page_articles:
                    article.update({
                        'source_endpoint': 'alltickers',
                        'source_category': 'crypto',
                        'date_range_queried': date_key,
                        'download_timestamp': datetime.now().isoformat(),
                        'article_hash': self.generate_article_hash(article)
                    })

                articles.extend(page_articles)
                self.all_articles.extend(page_articles)  # Add to main list immediately

                # Update progress
                self.progress.mark_date_range_progress('alltickers', date_key, page, len(page_articles))

                print(f" ✅ Got {len(page_articles)} articles (Total: {len(self.all_articles)})")
                logging.info(f"    Page {page}: {len(page_articles)} articles (Total so far: {len(self.all_articles)})")


                # Stop if we get fewer articles than requested
                if len(page_articles) < items_per_page:
                    print(f"   ℹ️  Received fewer articles than requested, moving to next date range")
                    logging.info(f"    Received fewer articles than requested, moving to next date range")
                    break

                page += 1

            # Update single temp file after each date range completes
            if self.all_articles:
                try:
                    df = pd.DataFrame(self.all_articles)
                    temp_file = self.output_dir / "temp_crypto_news.xlsx"
                    df.to_excel(temp_file, index=False)
                    print(f"   💾 Updated temp file: {len(self.all_articles)} total articles")
                except Exception as e:
                    print(f"   ⚠️  Could not save temp file: {e}")

        print(f"\n✅ All tickers news complete: {len(articles)} articles")
        logging.info(f"All tickers news complete: {len(articles)} articles")
        return articles

    def download_general_news(self, start_date: datetime, end_date: datetime,
                             items_per_page: int = 100) -> List[Dict]:
        """Download general crypto market news"""
        print(f"\n{'='*60}")
        print(f"📥 DOWNLOADING GENERAL CRYPTO NEWS")
        print(f"{'='*60}")
        print(f"Date range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
        logging.info(f"Downloading general crypto news from {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}...")

        articles = []
        date_ranges = self.split_date_range(start_date, end_date, days=14)

        print(f"Split into {len(date_ranges)} date ranges (14 days each)")

        for idx, (range_start, range_end) in enumerate(date_ranges, 1):
            date_range_str = self.format_date_range(range_start, range_end)
            date_key = f"{range_start.strftime('%Y-%m-%d')}_{range_end.strftime('%Y-%m-%d')}"

            print(f"\n📅 Date Range {idx}/{len(date_ranges)}: {range_start.strftime('%Y-%m-%d')} to {range_end.strftime('%Y-%m-%d')}")
            logging.info(f"  Processing date range: {date_key}")

            page = 1
            max_pages = 50

            while page <= max_pages:
                if self.progress.should_skip('general', date_key, page):
                    print(f"   ⏭️  Skipping page {page} (already completed)")
                    page += 1
                    continue

                print(f"   🔄 Fetching page {page}... (requesting {items_per_page} items)", end='', flush=True)

                params = {
                    'section': 'general',
                    'items': items_per_page,
                    'page': page,
                    'date': date_range_str
                }

                success, data = self.make_request('/category', params)

                if not success:
                    print(f" ❌ FAILED")
                    break

                # Extract articles
                if 'data' in data and isinstance(data['data'], list):
                    page_articles = data['data']
                elif isinstance(data, list):
                    page_articles = data
                else:
                    print(f" ⚠️  Unexpected response format")
                    break

                if not page_articles:
                    print(f" ✅ No more articles")
                    break

                # Add metadata
                for article in page_articles:
                    article.update({
                        'source_endpoint': 'general',
                        'source_category': 'crypto_general',
                        'date_range_queried': date_key,
                        'download_timestamp': datetime.now().isoformat(),
                        'article_hash': self.generate_article_hash(article)
                    })

                articles.extend(page_articles)
                self.all_articles.extend(page_articles)  # Add to main list immediately
                self.progress.mark_date_range_progress('general', date_key, page, len(page_articles))

                print(f" ✅ Got {len(page_articles)} articles (Total: {len(self.all_articles)})")
                logging.info(f"    Page {page}: {len(page_articles)} articles")

                if len(page_articles) < items_per_page:
                    print(f"   ℹ️  Received fewer articles than requested, moving to next date range")
                    break

                page += 1

            # Update single temp file after each date range completes
            if self.all_articles:
                try:
                    df = pd.DataFrame(self.all_articles)
                    temp_file = self.output_dir / "temp_crypto_news.xlsx"
                    df.to_excel(temp_file, index=False)
                    print(f"   💾 Updated temp file: {len(self.all_articles)} total articles")
                except Exception as e:
                    print(f"   ⚠️  Could not save temp file: {e}")

        print(f"\n✅ General crypto news complete: {len(articles)} articles")
        logging.info(f"General crypto news complete: {len(articles)} articles")
        return articles


    def save_data(self, filename: str = None):
        """Save collected data to Excel file"""
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'crypto_news_data_{timestamp}'

        # Save as Excel only
        if self.all_articles:
            try:
                df = pd.DataFrame(self.all_articles)
                excel_file = self.output_dir / f"{filename}.xlsx"
                df.to_excel(excel_file, index=False)
                logging.info(f"Data saved to Excel: {excel_file}")
                return excel_file
            except Exception as e:
                logging.error(f"Error saving Excel file: {e}")
                return None

        return None

    def download_all(self, start_date: str = "2020-01-01", end_date: str = None,
                    include_general: bool = True) -> Optional[str]:
        """Download news from all endpoints"""

        # Parse dates
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        if end_date is None:
            end_dt = datetime.now()
        else:
            end_dt = datetime.strptime(end_date, '%Y-%m-%d')

        print(f"\n{'='*70}")
        print(f"🚀 STARTING COMPREHENSIVE CRYPTO NEWS DOWNLOAD")
        print(f"{'='*70}")

        # Check for existing temp file and resume if possible
        resume_date = self.load_existing_temp_file()
        if resume_date and resume_date > start_dt:
            original_start = start_dt
            start_dt = resume_date
            print(f"✅ Resuming download from {start_dt.strftime('%Y-%m-%d')} (was {original_start.strftime('%Y-%m-%d')})")

        print(f"📅 Date range: {start_dt.strftime('%Y-%m-%d')} to {end_dt.strftime('%Y-%m-%d')}")
        print(f"📊 Output directory: {self.output_dir}")
        print(f"⏱️  Rate limit: 1 second delay between requests")
        print(f"{'='*70}")

        logging.info(f"Starting comprehensive crypto news download")
        logging.info(f"Date range: {start_date} to {end_dt.strftime('%Y-%m-%d')}")

        # Download all tickers news
        try:
            articles = self.download_alltickers_news(start_dt, end_dt)
            # Articles already added to self.all_articles during download
            print(f"✅ All Tickers: {len(articles)} articles collected")
            logging.info(f"All Tickers: {len(articles)} articles collected")
        except Exception as e:
            print(f"❌ Error downloading all tickers news: {e}")
            logging.error(f"Error downloading all tickers news: {e}")
            self.failed_requests.append({
                'endpoint': 'alltickers',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            })

        # Download general news (optional)
        if include_general:
            try:
                articles = self.download_general_news(start_dt, end_dt)
                # Articles already added to self.all_articles during download
                print(f"✅ General News: {len(articles)} articles collected")
                logging.info(f"General News: {len(articles)} articles collected")
            except Exception as e:
                print(f"❌ Error downloading general news: {e}")
                logging.error(f"Error downloading general news: {e}")
                self.failed_requests.append({
                    'endpoint': 'general',
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                })

        # Final save
        print(f"\n💾 Saving final results...")
        excel_file = self.save_data()

        # Summary
        print(f"\n{'='*70}")
        print(f"🎉 DOWNLOAD COMPLETE!")
        print(f"{'='*70}")
        print(f"📊 Total articles collected: {len(self.all_articles):,}")
        print(f"❌ Failed requests: {len(self.failed_requests)}")

        logging.info(f"\n{'='*50}")
        logging.info(f"DOWNLOAD COMPLETE")
        logging.info(f"{'='*50}")
        logging.info(f"Total articles collected: {len(self.all_articles)}")
        logging.info(f"Failed requests: {len(self.failed_requests)}")

        # Category breakdown
        categories = {}
        for article in self.all_articles:
            cat = article.get('source_endpoint', 'unknown')
            categories[cat] = categories.get(cat, 0) + 1

        print(f"\n📈 By endpoint:")
        for cat, count in sorted(categories.items()):
            print(f"   {cat}: {count:,} articles")

        logging.info(f"By endpoint:")
        for cat, count in sorted(categories.items()):
            logging.info(f"  {cat}: {count:,} articles")

        print(f"\n📄 Final file saved:")
        if excel_file:
            print(f"   Excel: {excel_file}")
        print(f"{'='*70}\n")

        return excel_file


def main():
    """Main function for command-line usage"""
    # API token is read from the environment (never hard-coded)
    API_TOKEN = os.environ.get("CRYPTONEWS_API_KEY")
    if not API_TOKEN:
        sys.exit("Error: set the CRYPTONEWS_API_KEY environment variable "
                 "(your cryptonews-api.com token) before running this script.")

    # Usage: python crypto_news_downloader.py [START_DATE [END_DATE]]
    start_date = sys.argv[1] if len(sys.argv) > 1 else "2020-01-01"
    end_date = sys.argv[2] if len(sys.argv) > 2 else None
    api_token = API_TOKEN

    print(f"\n📋 Configuration:")
    print(f"   Start date: {start_date}")
    print(f"   End date: {end_date if end_date else 'today'}")
    print()

    downloader = CryptoNewsDownloader(api_token)
    excel_file = downloader.download_all(start_date, end_date)

    print(f"\n✅ Download complete!")
    if excel_file:
        print(f"📄 Excel: {excel_file}")


if __name__ == "__main__":
    main()
