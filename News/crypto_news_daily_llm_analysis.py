"""
Crypto News Daily LLM Analysis
Aggregates crypto news articles by day and uses LLM to analyze overall daily sentiment and impact
Supports configurable coin targeting (BTC-only or multi-coin analysis)
"""

import os
import pandas as pd
import json
import re
import math
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple, Set
import logging
from pathlib import Path
import time
import sys
import requests
from dataclasses import dataclass
from email.utils import parsedate_to_datetime

# Local Ollama server; override with the OLLAMA_URL environment variable
DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")

@dataclass
class DailyCryptoNewsAnalysis:
    """Daily crypto news analysis result structure - configurable for BTC or multi-coin"""
    date: str = ""
    total_articles: int = 0
    target_coins: str = ""  # e.g., "BTC" or "BTC,ETH,XRP"

    # IMPACT SCOPE (Binary)
    impact_scope_target: int = 0        # 0/1 - Directly mentions/affects target coin(s)
    impact_scope_crypto: int = 0        # 0/1 - Affects broader crypto market
    impact_scope_macro: int = 0         # 0/1 - Macro events affecting crypto

    # SENTIMENT
    sentiment_direction: int = 0        # -10 to +10 - Target coin sentiment
    sentiment_strength: int = 1         # 1 to 10 - How strong is the sentiment

    # SPECIFIC EVENT TYPES (Binary)
    adoption_news: int = 0              # 0/1 - Institutional adoption, ETF, etc.
    regulatory_news: int = 0            # 0/1 - Regulation news
    technical_news: int = 0             # 0/1 - Network upgrades, mining, etc.
    price_target_mentioned: int = 0     # 0/1 - Analysts giving price targets
    institutional_activity: int = 0     # 0/1 - Institutional moves

    # MARKET CONTEXT (Binary)
    mentions_dominance: int = 0         # 0/1 - Market dominance discussion
    compares_to_gold: int = 0           # 0/1 - Digital gold narrative
    mentions_store_of_value: int = 0    # 0/1 - Store of value narrative
    mentions_inflation_hedge: int = 0   # 0/1 - Inflation hedge narrative

    # URGENCY & IMPACT (Binary)
    breaking_news: int = 0              # 0/1 - Breaking news
    high_impact_event: int = 0          # 0/1 - Major event
    immediate_relevance: int = 0        # 0/1 - Needs immediate trader attention

    # LEGACY COMPATIBILITY
    dominant_theme: str = ""            # Primary theme across all daily articles
    attention_weight: float = 0.5       # Calculated daily attention weight

    # Aggregated metrics from preprocessing
    avg_quality_score: float = 0.0
    avg_crypto_relevance: float = 0.0
    avg_forex_relevance: float = 0.0
    avg_stock_relevance: float = 0.0
    avg_economic_relevance: float = 0.0
    avg_financial_relevance: float = 0.0
    total_word_count: int = 0

    # Raw sentiment distribution from source data
    daily_positive_score: float = 0.0  # % of articles with positive sentiment
    daily_negative_score: float = 0.0  # % of articles with negative sentiment
    daily_neutral_score: float = 0.0   # % of articles with neutral sentiment

    # LLM reasoning
    reasoning: str = ""


class CryptoNewsPreprocessor:
    """Preprocess crypto news data to match FMP format"""

    def __init__(self):
        self.finance_keywords = {
            'crypto': ['bitcoin', 'btc', 'ethereum', 'eth', 'crypto', 'cryptocurrency', 'blockchain', 'defi', 'nft', 'altcoin'],
            'forex': ['usd', 'eur', 'gbp', 'jpy', 'forex', 'currency', 'exchange rate', 'central bank', 'dollar'],
            'stock': ['stock', 'shares', 'equity', 'nasdaq', 'sp500', 'dow jones', 'market', 'trading', 'wall street'],
            'economic': ['inflation', 'gdp', 'federal reserve', 'interest rate', 'economy', 'recession', 'bull market', 'bear market']
        }

    def parse_rfc2822_date(self, date_str: str) -> Optional[datetime]:
        """Parse RFC 2822 date format (e.g., 'Fri, 30 Oct 2020 13:16:33 -0400')"""
        if not date_str or pd.isna(date_str):
            return None

        try:
            return parsedate_to_datetime(str(date_str))
        except Exception as e:
            logging.warning(f"Could not parse date: {date_str} - {e}")
            return None

    def calculate_quality_score(self, row: pd.Series) -> float:
        """Calculate quality score 0-100"""
        score = 0

        # Title quality (0-25)
        title = row.get('title', '')
        if title and not pd.isna(title):
            score += min(25, len(str(title).split()) * 2.5)

        # Content quality (0-40)
        content = row.get('text', '') or row.get('content', '')
        if content and not pd.isna(content):
            word_count = len(str(content).split())
            score += min(40, word_count * 0.2)

        # URL quality (0-15)
        url = row.get('news_url', '') or row.get('url', '')
        if url and not pd.isna(url) and str(url).startswith('http'):
            score += 15

        # Date quality (0-10)
        if row.get('date') and not pd.isna(row.get('date')):
            score += 10

        # Source quality (0-10)
        if row.get('source_name') and not pd.isna(row.get('source_name')):
            score += 10

        return min(100, score)

    def calculate_relevance_scores(self, row: pd.Series) -> Dict[str, float]:
        """Calculate financial relevance scores using keyword detection"""
        # Combine title and content
        text = ""
        title = row.get('title', '')
        content = row.get('text', '') or row.get('content', '')

        if title and not pd.isna(title):
            text += str(title) + " "
        if content and not pd.isna(content):
            text += str(content)

        text = text.lower()
        total_words = len(text.split()) if text else 1

        scores = {}
        for category, keywords in self.finance_keywords.items():
            keyword_count = sum(text.count(keyword.lower()) for keyword in keywords)
            scores[f'{category}_relevance'] = min(100, (keyword_count / total_words) * 1000)

        # Overall financial relevance
        scores['financial_relevance'] = max(scores.values()) if scores else 0

        return scores

    def preprocess_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess crypto news dataframe"""
        logging.info(f"📊 Preprocessing {len(df)} crypto news articles...")

        df_processed = df.copy()

        # Parse dates
        logging.info("   📅 Parsing dates...")
        df_processed['parsed_date'] = df_processed['date'].apply(self.parse_rfc2822_date)
        df_processed['date_str'] = df_processed['parsed_date'].apply(
            lambda x: x.strftime('%Y-%m-%d') if x else None
        )
        df_processed['year'] = df_processed['parsed_date'].apply(lambda x: x.year if x else None)
        df_processed['month'] = df_processed['parsed_date'].apply(lambda x: x.month if x else None)

        # Map text → content for compatibility
        if 'text' in df_processed.columns and 'content' not in df_processed.columns:
            df_processed['content'] = df_processed['text']

        # Calculate quality scores
        logging.info("   💯 Calculating quality scores...")
        df_processed['quality_score'] = df_processed.apply(self.calculate_quality_score, axis=1)

        # Calculate relevance scores
        logging.info("   🔍 Calculating relevance scores...")
        relevance_scores = df_processed.apply(self.calculate_relevance_scores, axis=1, result_type='expand')
        df_processed = pd.concat([df_processed, relevance_scores], axis=1)

        # Calculate word counts
        df_processed['title_word_count'] = df_processed['title'].apply(
            lambda x: len(str(x).split()) if x and not pd.isna(x) else 0
        )
        df_processed['content_word_count'] = df_processed['content'].apply(
            lambda x: len(str(x).split()) if x and not pd.isna(x) else 0
        )

        # Remove rows without dates
        initial_count = len(df_processed)
        df_processed = df_processed.dropna(subset=['date_str'])
        logging.info(f"   ✅ Preprocessing complete: {len(df_processed)}/{initial_count} articles with valid dates")

        return df_processed


class DailyCryptoNewsLLMAnalyzer:
    """Analyze daily aggregated crypto news using LLM with configurable coin targeting"""

    def __init__(self,
                 ollama_url: str = DEFAULT_OLLAMA_URL,
                 context_model: str = "gemma3:4b",
                 sentiment_model: str = "gemma3:4b",
                 target_coins: List[str] = None,
                 recency_tau: float = 3.0,
                 novelty_window_days: int = 7,
                 novelty_clip: float = 2.0):
        """
        Initialize with local Ollama LLM configuration

        Args:
            ollama_url: URL for Ollama API
            context_model: Model for context analysis stage
            sentiment_model: Model for sentiment analysis stage
            target_coins: List of coins to focus on (e.g., ['BTC'] or ['BTC', 'ETH', 'XRP'])
            recency_tau: Time constant (days) for exponential decay of recurring themes (default: 3.0)
            novelty_window_days: Look-back window for novelty detection (default: 7)
            novelty_clip: Maximum novelty boost multiplier (default: 2.0)
        """
        self.ollama_url = ollama_url
        self.context_model = context_model
        self.sentiment_model = sentiment_model
        self.target_coins = target_coins or ['BTC']
        self.target_coins_str = ', '.join(self.target_coins)
        self.preprocessor = CryptoNewsPreprocessor()
        self.setup_logging()

        # Attention weight hyperparameters
        self.recency_tau = recency_tau
        self.novelty_window_days = novelty_window_days
        self.novelty_clip = novelty_clip

        # State tracking for recency and novelty
        self.theme_history = {}  # {theme: last_occurrence_date}
        self.keyword_history = {}  # {date_str: set(keywords)}

        # Daily analysis results
        self.daily_analyses = []
        self.failed_dates = []

        logging.info(f"Daily Crypto News LLM Analyzer initialized")
        logging.info(f"Ollama URL: {ollama_url}")
        logging.info(f"Context model: {context_model}")
        logging.info(f"Sentiment model: {sentiment_model}")
        logging.info(f"Target coins: {self.target_coins_str}")
        logging.info(f"Recency tau: {recency_tau} days, Novelty window: {novelty_window_days} days, Novelty clip: {novelty_clip}")

    def setup_logging(self):
        """Setup logging"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('crypto_daily_llm_analysis.log'),
                logging.StreamHandler()
            ]
        )

    def load_crypto_dataset(self, excel_path: str) -> pd.DataFrame:
        """Load crypto news dataset and preprocess it"""
        logging.info(f"📂 Loading crypto news dataset: {excel_path}")

        try:
            df = pd.read_excel(excel_path)
            logging.info(f"✅ Loaded {len(df):,} articles")

            # Preprocess the data
            df_processed = self.preprocessor.preprocess_dataframe(df)

            logging.info(f"📊 Dataset prepared: {len(df_processed):,} articles with dates")
            logging.info(f"📅 Date range: {df_processed['date_str'].min()} to {df_processed['date_str'].max()}")

            # Show some statistics
            avg_quality = df_processed['quality_score'].mean()
            avg_crypto_rel = df_processed['crypto_relevance'].mean()
            logging.info(f"📈 Avg quality score: {avg_quality:.1f}/100")
            logging.info(f"📈 Avg crypto relevance: {avg_crypto_rel:.1f}/100")

            return df_processed

        except Exception as e:
            logging.error(f"❌ Error loading dataset: {e}")
            raise

    def create_context_prompt(self, date: str, articles: List[Dict]) -> str:
        """Create context analysis prompt for daily aggregation"""

        # Combine articles for the day
        combined_content = ""
        article_count = len(articles)

        for i, article in enumerate(articles, 1):
            title = article.get('title', 'No title')
            content = article.get('content', '') or article.get('text', '')
            # Truncate content for context stage
            content_preview = str(content)[:300] + "..." if content else "No content"
            combined_content += f"Article {i}: {title}\n{content_preview}\n\n"

        # Dynamic prompt based on target coins
        if len(self.target_coins) == 1:
            coin_focus = f"{self.target_coins[0]}"
            coin_description = f"{self.target_coins[0]} specifically"
        else:
            coin_focus = f"these coins: {self.target_coins_str}"
            coin_description = f"any of these coins: {self.target_coins_str}"

        prompt = f"""You are a cryptocurrency news analyst. Analyze {article_count} articles from {date} for {coin_focus} relevance and impact.

NEWS ARTICLES FOR {date}:
{combined_content}

Analyze these articles for impact on {coin_description}. Focus on direct mentions, implications, and market context.

Provide JSON only:
{{
    "impact_scope_target": <0-1>, // 1 if directly mentions/affects {coin_focus}, 0 otherwise
    "impact_scope_crypto": <0-1>, // 1 if affects broader crypto market, 0 otherwise
    "impact_scope_macro": <0-1>, // 1 if macro economic events affecting crypto, 0 otherwise
    "breaking_news": <0-1>, // 1 if breaking news about {coin_focus}, 0 otherwise
    "high_impact_event": <0-1>, // 1 if major event for {coin_focus}, 0 otherwise
    "immediate_relevance": <0-1>, // 1 if needs immediate trader attention, 0 otherwise
    "dominant_theme": "<primary theme>", // Main theme across all articles
    "context_reasoning": "<explanation of context assessment>"
}}"""

        return prompt

    def create_core_sentiment_prompt(self, date: str, articles: List[Dict]) -> str:
        """Create core sentiment analysis prompt"""

        # Use full content for sentiment analysis
        combined_content = ""
        article_count = len(articles)

        for i, article in enumerate(articles, 1):
            title = article.get('title', 'No title')
            content = article.get('content', '') or article.get('text', '')
            combined_content += f"Article {i}: {title}\n{content}\n\n"

        # Dynamic prompt based on target coins
        coin_focus = f"{self.target_coins_str}" if len(self.target_coins) > 1 else f"{self.target_coins[0]}"

        prompt = f"""You are a cryptocurrency sentiment and event analyst. Analyze {article_count} articles from {date} for {coin_focus} sentiment and events.

NEWS ARTICLES FOR {date}:
{combined_content}

Analyze for {coin_focus} sentiment, events, and market narratives.

JSON only:
{{
    "sentiment_direction": <-10 to +10>, // Sentiment for {coin_focus} (-10=very bearish, +10=very bullish)
    "sentiment_strength": <1-10>, // How strong is the sentiment (1=weak, 10=very strong)
    "adoption_news": <0-1>, // 1 if institutional adoption, ETF, corporate buying, 0 otherwise
    "regulatory_news": <0-1>, // 1 if regulation news affecting {coin_focus}, 0 otherwise
    "technical_news": <0-1>, // 1 if network upgrades, protocol changes, technical developments, 0 otherwise
    "price_target_mentioned": <0-1>, // 1 if analysts giving price targets for {coin_focus}, 0 otherwise
    "institutional_activity": <0-1>, // 1 if institutional moves affecting {coin_focus}, 0 otherwise
    "mentions_dominance": <0-1>, // 1 if discusses market dominance, 0 otherwise
    "compares_to_gold": <0-1>, // 1 if digital gold narrative mentioned, 0 otherwise
    "mentions_store_of_value": <0-1>, // 1 if store of value narrative, 0 otherwise
    "mentions_inflation_hedge": <0-1>, // 1 if inflation hedge narrative, 0 otherwise
    "reasoning": "<explanation of sentiment and event analysis>"
}}"""

        return prompt

    def query_ollama(self, prompt: str, model: str, max_retries: int = 3) -> Optional[Dict]:
        """Query Ollama API with prompt and return parsed response"""

        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False
        }

        for attempt in range(max_retries):
            try:
                response = requests.post(self.ollama_url, json=payload, timeout=45)

                if response.status_code == 200:
                    result = response.json()
                    content = result["message"]["content"].strip()

                    # Parse JSON from response
                    return self.parse_json_response(content, f"Attempt {attempt + 1}")

                else:
                    logging.warning(f"Ollama API error on attempt {attempt + 1}: {response.status_code}")

                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)

            except Exception as e:
                logging.warning(f"Request error on attempt {attempt + 1}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)

        logging.error("❌ Failed to get valid Ollama response after all retries")
        return None

    def parse_json_response(self, raw_response: str, stage_name: str = "") -> Optional[Dict]:
        """Enhanced JSON parsing with multiple fallback strategies"""

        def extract_first_if_array(data):
            """If data is an array, extract the first element"""
            if isinstance(data, list) and len(data) > 0:
                return data[0]
            return data

        try:
            # Strategy 1: Direct JSON parsing
            parsed = json.loads(raw_response)
            return extract_first_if_array(parsed)
        except json.JSONDecodeError:
            pass

        try:
            # Strategy 2: Remove markdown code blocks
            cleaned_response = re.sub(r'```json\s*', '', raw_response)
            cleaned_response = re.sub(r'```\s*$', '', cleaned_response)
            cleaned_response = cleaned_response.strip()

            # Try to find JSON object or array
            json_start = cleaned_response.find('{')
            array_start = cleaned_response.find('[')

            # Determine which comes first
            if json_start != -1 and (array_start == -1 or json_start < array_start):
                # Object comes first
                json_end = cleaned_response.rfind('}') + 1
                if json_end > json_start:
                    json_content = cleaned_response[json_start:json_end]
                    parsed = json.loads(json_content)
                    return extract_first_if_array(parsed)
            elif array_start != -1:
                # Array comes first
                array_end = cleaned_response.rfind(']') + 1
                if array_end > array_start:
                    json_content = cleaned_response[array_start:array_end]
                    parsed = json.loads(json_content)
                    return extract_first_if_array(parsed)
        except json.JSONDecodeError:
            pass

        try:
            # Strategy 3: Clean up common issues
            json_start = raw_response.find('{')
            array_start = raw_response.find('[')

            if json_start != -1 and (array_start == -1 or json_start < array_start):
                json_end = raw_response.rfind('}') + 1
                if json_end > json_start:
                    json_content = raw_response[json_start:json_end]

                    # Fix common JSON issues
                    json_content = re.sub(r',\s*}', '}', json_content)
                    json_content = re.sub(r',\s*]', ']', json_content)
                    json_content = re.sub(r'([{,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r'\1"\2":', json_content)

                    parsed = json.loads(json_content)
                    return extract_first_if_array(parsed)
            elif array_start != -1:
                array_end = raw_response.rfind(']') + 1
                if array_end > array_start:
                    json_content = raw_response[array_start:array_end]

                    # Fix common JSON issues
                    json_content = re.sub(r',\s*}', '}', json_content)
                    json_content = re.sub(r',\s*]', ']', json_content)

                    parsed = json.loads(json_content)
                    return extract_first_if_array(parsed)
        except json.JSONDecodeError:
            pass

        logging.warning(f"Failed to parse JSON response for {stage_name}: {raw_response[:200]}...")
        return None

    def analyze_daily_articles(self, date: str, articles: List[Dict]) -> Optional[DailyCryptoNewsAnalysis]:
        """2-stage analysis optimized for daily aggregation using Ollama"""

        logging.info(f"🧠 2-stage daily analysis: {len(articles)} articles for {date}")

        # Calculate aggregated metrics first
        df_day = pd.DataFrame(articles)
        avg_quality = df_day['quality_score'].mean() if 'quality_score' in df_day.columns else 0
        avg_crypto_rel = df_day['crypto_relevance'].mean() if 'crypto_relevance' in df_day.columns else 0
        avg_forex_rel = df_day['forex_relevance'].mean() if 'forex_relevance' in df_day.columns else 0
        avg_stock_rel = df_day['stock_relevance'].mean() if 'stock_relevance' in df_day.columns else 0
        avg_econ_rel = df_day['economic_relevance'].mean() if 'economic_relevance' in df_day.columns else 0
        avg_financial_rel = df_day['financial_relevance'].mean() if 'financial_relevance' in df_day.columns else 0
        total_words = df_day['title_word_count'].sum() + df_day['content_word_count'].sum() if 'title_word_count' in df_day.columns else 0

        # Calculate raw sentiment distribution from source data
        daily_positive_score = 0.0
        daily_negative_score = 0.0
        daily_neutral_score = 0.0

        if 'sentiment' in df_day.columns:
            total_articles = len(df_day)
            if total_articles > 0:
                # Count sentiment categories (case-insensitive)
                sentiment_counts = df_day['sentiment'].str.lower().value_counts()

                positive_count = sentiment_counts.get('positive', 0)
                negative_count = sentiment_counts.get('negative', 0)
                neutral_count = sentiment_counts.get('neutral', 0)

                # Calculate percentages
                daily_positive_score = (positive_count / total_articles) * 100
                daily_negative_score = (negative_count / total_articles) * 100
                daily_neutral_score = (neutral_count / total_articles) * 100

                logging.info(f"   📊 Raw sentiment: {positive_count} pos, {neutral_count} neu, {negative_count} neg")
                logging.info(f"   📊 Percentages: {daily_positive_score:.1f}% pos, {daily_neutral_score:.1f}% neu, {daily_negative_score:.1f}% neg")

        # Stage 1: Context Analysis
        logging.info(f"  📋 Stage 1: Daily context analysis...")
        context_prompt = self.create_context_prompt(date, articles)
        context_response = self.query_ollama(context_prompt, self.context_model)

        if not context_response:
            logging.error(f"❌ Context analysis failed for {date}")
            return None

        # Stage 2: Core Sentiment Analysis
        logging.info(f"  💭 Stage 2: Core sentiment analysis...")
        core_prompt = self.create_core_sentiment_prompt(date, articles)
        core_response = self.query_ollama(core_prompt, self.sentiment_model)

        if not core_response:
            logging.error(f"❌ Core sentiment analysis failed for {date}")
            return None

        # Combine analysis results
        try:
            # Get dominant theme
            dominant_theme = str(context_response.get('dominant_theme', 'General'))

            # Calculate attention weight using recency-novelty adjusted formula
            attention_weight = self.calculate_attention_weight(
                current_date=date,
                theme=dominant_theme,
                articles=articles,
                context_response=context_response,
                daily_positive_score=daily_positive_score,
                daily_negative_score=daily_negative_score,
                total_articles=len(articles),
                avg_quality=avg_quality
            )

            analysis = DailyCryptoNewsAnalysis(
                date=date,
                total_articles=len(articles),
                target_coins=self.target_coins_str,

                # IMPACT SCOPE (from Stage 1)
                impact_scope_target=int(context_response.get('impact_scope_target', 0)),
                impact_scope_crypto=int(context_response.get('impact_scope_crypto', 0)),
                impact_scope_macro=int(context_response.get('impact_scope_macro', 0)),

                # SENTIMENT (from Stage 2)
                sentiment_direction=int(core_response.get('sentiment_direction', 0)),
                sentiment_strength=int(core_response.get('sentiment_strength', 1)),

                # EVENT TYPES (from Stage 2)
                adoption_news=int(core_response.get('adoption_news', 0)),
                regulatory_news=int(core_response.get('regulatory_news', 0)),
                technical_news=int(core_response.get('technical_news', 0)),
                price_target_mentioned=int(core_response.get('price_target_mentioned', 0)),
                institutional_activity=int(core_response.get('institutional_activity', 0)),

                # MARKET CONTEXT (from Stage 2)
                mentions_dominance=int(core_response.get('mentions_dominance', 0)),
                compares_to_gold=int(core_response.get('compares_to_gold', 0)),
                mentions_store_of_value=int(core_response.get('mentions_store_of_value', 0)),
                mentions_inflation_hedge=int(core_response.get('mentions_inflation_hedge', 0)),

                # URGENCY & IMPACT (from Stage 1)
                breaking_news=int(context_response.get('breaking_news', 0)),
                high_impact_event=int(context_response.get('high_impact_event', 0)),
                immediate_relevance=int(context_response.get('immediate_relevance', 0)),

                # LEGACY COMPATIBILITY
                dominant_theme=dominant_theme,
                attention_weight=attention_weight,

                # Aggregated metrics
                avg_quality_score=float(avg_quality),
                avg_crypto_relevance=float(avg_crypto_rel),
                avg_forex_relevance=float(avg_forex_rel),
                avg_stock_relevance=float(avg_stock_rel),
                avg_economic_relevance=float(avg_econ_rel),
                avg_financial_relevance=float(avg_financial_rel),
                total_word_count=int(total_words),

                # Raw sentiment distribution
                daily_positive_score=float(daily_positive_score),
                daily_negative_score=float(daily_negative_score),
                daily_neutral_score=float(daily_neutral_score),

                # Combined reasoning
                reasoning=f"Context: {context_response.get('context_reasoning', 'N/A')} | Core: {core_response.get('reasoning', 'N/A')} | Attention: {attention_weight:.2f}"
            )

            # Update history for recency and novelty tracking
            self.update_history(date, dominant_theme, articles)

            logging.info(f"✅ 2-stage analysis complete for {date}")
            logging.info(f"   Theme: {analysis.dominant_theme[:30]}...")
            logging.info(f"   Sentiment: {analysis.sentiment_direction}/10, Strength: {analysis.sentiment_strength}/10, Attention: {attention_weight:.2f}")
            logging.info(f"   Scope: Target={analysis.impact_scope_target}, Crypto={analysis.impact_scope_crypto}, Macro={analysis.impact_scope_macro}")

            return analysis

        except Exception as e:
            logging.error(f"❌ Error creating analysis for {date}: {e}")
            return None

    def extract_keywords(self, articles: List[Dict], top_n: int = 50) -> Set[str]:
        """
        Extract significant keywords from articles for novelty detection.
        Uses simple frequency-based extraction.

        Args:
            articles: List of article dictionaries
            top_n: Number of top keywords to extract

        Returns:
            Set of lowercase keywords
        """
        # Common stop words to exclude
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been',
            'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those', 'it',
            'its', 'they', 'them', 'their', 'we', 'our', 'you', 'your', 'he', 'she',
            'his', 'her', 'i', 'my', 'me'
        }

        word_freq = {}

        for article in articles:
            # Combine title and content
            text = ""
            title = article.get('title', '')
            content = article.get('content', '') or article.get('text', '')

            if title and not pd.isna(title):
                text += str(title) + " "
            if content and not pd.isna(content):
                text += str(content)

            # Extract words
            words = re.findall(r'\b[a-z]{3,}\b', text.lower())

            for word in words:
                if word not in stop_words:
                    word_freq[word] = word_freq.get(word, 0) + 1

        # Get top N keywords by frequency
        sorted_keywords = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        top_keywords = {word for word, _ in sorted_keywords[:top_n]}

        return top_keywords

    def calculate_recency_decay(self, current_date: str, theme: str) -> float:
        """
        Calculate recency decay factor r_t = exp(-Δt/τ).

        Recurring themes get exponentially decayed based on time since last occurrence.
        Novel themes (never seen before) get r_t = 1.0 (no decay).

        Args:
            current_date: Current date as string (YYYY-MM-DD)
            theme: Dominant theme for the current day

        Returns:
            Recency factor between 0.0 and 1.0
        """
        # If theme never seen before, no decay
        if theme not in self.theme_history:
            return 1.0

        # Calculate days since last occurrence
        last_date_str = self.theme_history[theme]

        try:
            current_dt = datetime.strptime(current_date, '%Y-%m-%d')
            last_dt = datetime.strptime(last_date_str, '%Y-%m-%d')
            days_diff = (current_dt - last_dt).days

            # Exponential decay: r_t = exp(-days_diff / tau)
            # tau = 3 days means:
            #   1 day ago: r_t = 0.72 (28% decay)
            #   3 days ago: r_t = 0.37 (63% decay)
            #   7 days ago: r_t = 0.11 (89% decay)
            r_t = math.exp(-days_diff / self.recency_tau)

            return r_t

        except Exception as e:
            logging.warning(f"Error calculating recency decay: {e}")
            return 1.0  # Default to no decay on error

    def calculate_novelty(self, current_date: str, articles: List[Dict]) -> float:
        """
        Calculate novelty boost factor n_t = min(1 + novelty_ratio, clip).

        Measures how many new/unique keywords appear compared to recent history.
        Novel content (new keywords) gets boosted, recycled content gets baseline.

        Args:
            current_date: Current date as string (YYYY-MM-DD)
            articles: List of article dictionaries for the current day

        Returns:
            Novelty factor between 1.0 and self.novelty_clip (default 2.0)
        """
        # Extract keywords from current articles
        current_keywords = self.extract_keywords(articles)

        if not current_keywords:
            return 1.0  # No keywords = baseline

        # Get recent keywords from history window
        recent_keywords = set()

        try:
            current_dt = datetime.strptime(current_date, '%Y-%m-%d')

            # Look back over the novelty window
            for days_back in range(1, self.novelty_window_days + 1):
                past_date = current_dt - timedelta(days=days_back)
                past_date_str = past_date.strftime('%Y-%m-%d')

                if past_date_str in self.keyword_history:
                    recent_keywords.update(self.keyword_history[past_date_str])

        except Exception as e:
            logging.warning(f"Error calculating novelty: {e}")
            return 1.0  # Default to baseline on error

        # Calculate novelty ratio
        if not recent_keywords:
            # No history yet = everything is novel
            novelty_ratio = 1.0
        else:
            unique_keywords = current_keywords - recent_keywords
            novelty_ratio = len(unique_keywords) / len(current_keywords)

        # Apply boost with clip
        # novelty_ratio = 0.0 → n_t = 1.0 (no boost)
        # novelty_ratio = 0.5 → n_t = 1.5 (50% boost)
        # novelty_ratio = 1.0 → n_t = min(2.0, clip) (capped)
        n_t = min(1.0 + novelty_ratio, self.novelty_clip)

        return n_t

    def update_history(self, current_date: str, theme: str, articles: List[Dict]):
        """
        Update theme and keyword history after analyzing a day.

        Args:
            current_date: Current date as string (YYYY-MM-DD)
            theme: Dominant theme for the current day
            articles: List of article dictionaries for the current day
        """
        # Update theme history
        if theme and theme.strip():
            self.theme_history[theme] = current_date

        # Update keyword history
        keywords = self.extract_keywords(articles)
        if keywords:
            self.keyword_history[current_date] = keywords

    def calculate_attention_weight(self,
                                   current_date: str,
                                   theme: str,
                                   articles: List[Dict],
                                   context_response: Dict,
                                   daily_positive_score: float,
                                   daily_negative_score: float,
                                   total_articles: int,
                                   avg_quality: float) -> float:
        """
        Calculate attention weight using recency-novelty adjusted formula:
        aw_t = (α·u_t + β·s_t + γ·v_t + δ·q_t) · r_t · n_t

        Where:
        - u_t: LLM urgency flags (40% weight)
        - s_t: Sentiment extremity (30% weight)
        - v_t: Article volume (20% weight)
        - q_t: Quality score (10% weight)
        - r_t: Recency decay (exp(-days_since_theme/tau))
        - n_t: Novelty boost (1 + unique_keyword_ratio, clipped)

        Args:
            current_date: Date string (YYYY-MM-DD)
            theme: Dominant theme for the day
            articles: List of article dictionaries
            context_response: LLM context analysis response
            daily_positive_score: Percentage of positive sentiment
            daily_negative_score: Percentage of negative sentiment
            total_articles: Number of articles
            avg_quality: Average quality score

        Returns:
            Final attention weight (typically 0.0 to 2.0 range)
        """

        # BASE WEIGHT COMPONENTS
        # Component 1: LLM Urgency Flags u_t (0.0 to 0.4)
        u_t = 0.0
        if context_response.get('breaking_news', 0) == 1:
            u_t += 0.15
        if context_response.get('high_impact_event', 0) == 1:
            u_t += 0.15
        if context_response.get('immediate_relevance', 0) == 1:
            u_t += 0.10

        # Component 2: Sentiment Extremity s_t (0.0 to 0.3)
        # Strong sentiment (very positive or very negative) = more attention
        sentiment_extremity = max(daily_positive_score, daily_negative_score) / 100.0
        s_t = sentiment_extremity * 0.3

        # Component 3: Article Volume v_t (0.0 to 0.2)
        # Normalize: 0-20 articles = 0, 100+ articles = 0.2
        volume_normalized = min(total_articles / 100.0, 1.0)
        v_t = volume_normalized * 0.2

        # Component 4: Quality Score q_t (0.0 to 0.1)
        # Normalize quality score (0-100 scale)
        quality_normalized = avg_quality / 100.0
        q_t = quality_normalized * 0.1

        # Base weight (before temporal adjustments)
        # Default weights: α=0.40, β=0.30, γ=0.20, δ=0.10
        base_weight = u_t + s_t + v_t + q_t

        # Add small baseline so it's never zero
        base_weight = max(0.1, base_weight)

        # TEMPORAL ADJUSTMENTS
        # Component 5: Recency Decay r_t
        r_t = self.calculate_recency_decay(current_date, theme)

        # Component 6: Novelty Boost n_t
        n_t = self.calculate_novelty(current_date, articles)

        # FINAL WEIGHT
        # aw_t = base · r_t · n_t
        final_weight = base_weight * r_t * n_t

        # Log the components for debugging
        logging.debug(f"   Attention components: base={base_weight:.2f}, r_t={r_t:.2f}, n_t={n_t:.2f}, final={final_weight:.2f}")

        return final_weight

    def analyze_dataset(self, excel_path: str, start_date: str = None, end_date: str = None,
                       max_daily_articles: int = 40) -> List[DailyCryptoNewsAnalysis]:
        """Analyze entire dataset day by day"""

        logging.info("🚀 Starting daily crypto LLM news analysis")

        # Load and preprocess dataset
        df = self.load_crypto_dataset(excel_path)

        # Filter date range if specified
        if start_date:
            df = df[df['date_str'] >= start_date]
        if end_date:
            df = df[df['date_str'] <= end_date]

        logging.info(f"📅 Analyzing date range: {df['date_str'].min()} to {df['date_str'].max()}")

        # Group by date
        daily_groups = df.groupby('date_str')
        total_days = len(daily_groups)

        logging.info(f"📊 Processing {total_days} days of news data")

        results = []

        for day_num, (date, day_articles) in enumerate(daily_groups, 1):
            logging.info(f"\n📅 Day {day_num}/{total_days}: {date} ({len(day_articles)} articles)")

            # Limit articles per day to manage prompt size
            if len(day_articles) > max_daily_articles:
                logging.info(f"   📝 Limiting to top {max_daily_articles} articles by quality score")
                if 'quality_score' in day_articles.columns:
                    day_articles = day_articles.nlargest(max_daily_articles, 'quality_score')
                else:
                    day_articles = day_articles.head(max_daily_articles)

            # Convert to list of dicts for analysis
            articles_list = day_articles.to_dict('records')

            # Analyze this day
            analysis = self.analyze_daily_articles(date, articles_list)

            if analysis:
                results.append(analysis)
                self.daily_analyses.append(analysis)
            else:
                self.failed_dates.append(date)

            # Small delay to avoid overloading
            time.sleep(1)

        # Retry failed dates
        max_retries = 5
        for retry_round in range(max_retries):
            if not self.failed_dates:
                break

            logging.info(f"\n🔄 Retry round {retry_round + 1}/{max_retries}: Attempting {len(self.failed_dates)} failed dates")
            current_failed = self.failed_dates.copy()
            self.failed_dates = []

            for date in current_failed:
                day_articles = df[df['date_str'] == date]

                if len(day_articles) > max_daily_articles:
                    if 'quality_score' in day_articles.columns:
                        day_articles = day_articles.nlargest(max_daily_articles, 'quality_score')
                    else:
                        day_articles = day_articles.head(max_daily_articles)

                articles_list = day_articles.to_dict('records')

                logging.info(f"   🔄 Retrying {date} ({len(articles_list)} articles)")
                analysis = self.analyze_daily_articles(date, articles_list)

                if analysis:
                    results.append(analysis)
                    self.daily_analyses.append(analysis)
                    logging.info(f"   ✅ {date} succeeded on retry")
                else:
                    self.failed_dates.append(date)
                    logging.info(f"   ❌ {date} failed again")

                time.sleep(2)

            if self.failed_dates:
                logging.info(f"   📊 Retry {retry_round + 1} complete: {len(current_failed) - len(self.failed_dates)} recovered, {len(self.failed_dates)} still failed")
            else:
                logging.info(f"   🎉 All failed dates recovered!")
                break

        logging.info(f"\n🎉 Analysis complete!")
        logging.info(f"✅ Successfully analyzed: {len(results)} days")
        logging.info(f"❌ Failed to analyze: {len(self.failed_dates)} days")

        if self.failed_dates:
            logging.warning(f"⚠️ Permanently failed dates: {', '.join(self.failed_dates[:10])}{'...' if len(self.failed_dates) > 10 else ''}")

        return results

    def save_results(self, results: List[DailyCryptoNewsAnalysis], output_path: str = "crypto_daily_llm_analysis_results"):
        """Save analysis results to files"""

        if not results:
            logging.warning("⚠️ No results to save")
            return

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        coins_suffix = "_".join(self.target_coins)

        # Convert to DataFrame
        df_results = pd.DataFrame([
            {
                'date': r.date,
                'total_articles': r.total_articles,
                'target_coins': r.target_coins,

                # IMPACT SCOPE
                'impact_scope_target': r.impact_scope_target,
                'impact_scope_crypto': r.impact_scope_crypto,
                'impact_scope_macro': r.impact_scope_macro,

                # SENTIMENT
                'sentiment_direction': r.sentiment_direction,
                'sentiment_strength': r.sentiment_strength,

                # EVENT TYPES
                'adoption_news': r.adoption_news,
                'regulatory_news': r.regulatory_news,
                'technical_news': r.technical_news,
                'price_target_mentioned': r.price_target_mentioned,
                'institutional_activity': r.institutional_activity,

                # MARKET CONTEXT
                'mentions_dominance': r.mentions_dominance,
                'compares_to_gold': r.compares_to_gold,
                'mentions_store_of_value': r.mentions_store_of_value,
                'mentions_inflation_hedge': r.mentions_inflation_hedge,

                # URGENCY & IMPACT
                'breaking_news': r.breaking_news,
                'high_impact_event': r.high_impact_event,
                'immediate_relevance': r.immediate_relevance,

                # LEGACY COMPATIBILITY
                'dominant_theme': r.dominant_theme,
                'attention_weight': r.attention_weight,

                # Aggregated metrics
                'avg_quality_score': r.avg_quality_score,
                'avg_crypto_relevance': r.avg_crypto_relevance,
                'avg_forex_relevance': r.avg_forex_relevance,
                'avg_stock_relevance': r.avg_stock_relevance,
                'avg_economic_relevance': r.avg_economic_relevance,
                'avg_financial_relevance': r.avg_financial_relevance,
                'total_word_count': r.total_word_count,

                # Raw sentiment distribution
                'daily_positive_score': r.daily_positive_score,
                'daily_negative_score': r.daily_negative_score,
                'daily_neutral_score': r.daily_neutral_score,

                'reasoning': r.reasoning
            }
            for r in results
        ])

        # Save to Excel
        excel_file = f"{output_path}_{coins_suffix}_{timestamp}.xlsx"
        df_results.to_excel(excel_file, index=False)
        logging.info(f"📊 Results saved to Excel: {excel_file}")

        # Save to JSON
        json_file = f"{output_path}_{coins_suffix}_{timestamp}.json"
        with open(json_file, 'w') as f:
            json.dump([
                {**df_results.iloc[i].to_dict(), 'reasoning': results[i].reasoning}
                for i in range(len(results))
            ], f, indent=2, default=str)
        logging.info(f"📄 Results saved to JSON: {json_file}")

        # Generate summary
        logging.info(f"\n📋 ANALYSIS SUMMARY")
        logging.info(f"{'='*50}")
        logging.info(f"Target coins: {self.target_coins_str}")
        logging.info(f"Total days analyzed: {len(results)}")
        logging.info(f"Average sentiment: {df_results['sentiment_direction'].mean():.2f}")
        logging.info(f"Average sentiment strength: {df_results['sentiment_strength'].mean():.2f}")
        logging.info(f"Days with direct target impact: {df_results['impact_scope_target'].sum()}/{len(df_results)} ({df_results['impact_scope_target'].mean()*100:.1f}%)")
        logging.info(f"Days with adoption news: {df_results['adoption_news'].sum()}")
        logging.info(f"Days with regulatory news: {df_results['regulatory_news'].sum()}")
        logging.info(f"Total articles processed: {df_results['total_articles'].sum():,}")

        return excel_file, json_file


def main():
    """Main execution function"""
    import argparse

    parser = argparse.ArgumentParser(description="Daily Crypto News LLM Analysis")
    parser.add_argument("excel_path", help="Path to crypto news Excel dataset")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Ollama API URL")
    parser.add_argument("--context-model", default="gemma3:4b", help="Model for context analysis")
    parser.add_argument("--sentiment-model", default="gemma3:4b", help="Model for sentiment analysis")
    parser.add_argument("--start-date", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", help="End date (YYYY-MM-DD)")
    parser.add_argument("--max-articles", type=int, default=40, help="Max articles per day")
    parser.add_argument("--target-coins", nargs='+', default=['BTC'],
                       help="Target coins to analyze (e.g., --target-coins BTC or --target-coins BTC ETH XRP)")

    args = parser.parse_args()

    print(f"🧠 Using Ollama at: {args.ollama_url}")
    print(f"📋 Context model: {args.context_model}")
    print(f"💭 Sentiment model: {args.sentiment_model}")
    print(f"🎯 Target coins: {', '.join(args.target_coins)}")

    # Initialize analyzer with Ollama configuration
    analyzer = DailyCryptoNewsLLMAnalyzer(
        ollama_url=args.ollama_url,
        context_model=args.context_model,
        sentiment_model=args.sentiment_model,
        target_coins=args.target_coins
    )

    # Run analysis
    results = analyzer.analyze_dataset(
        excel_path=args.excel_path,
        start_date=args.start_date,
        end_date=args.end_date,
        max_daily_articles=args.max_articles
    )

    # Save results
    if results:
        excel_file, json_file = analyzer.save_results(results)
        print(f"\n🎉 Analysis complete!")
        print(f"📊 Excel results: {excel_file}")
        print(f"📄 JSON results: {json_file}")
    else:
        print("❌ No results to save!")


if __name__ == "__main__":
    main()
