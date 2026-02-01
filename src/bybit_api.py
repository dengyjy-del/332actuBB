"""
Bybit API module with rate limiting and error handling
"""
import time
import logging
import threading
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any, Callable
from collections import deque
from dataclasses import dataclass, field

from pybit.unified_trading import HTTP, WebSocket

try:
    from .config import Config, BybitConfig
except ImportError:
    from config import Config, BybitConfig

logger = logging.getLogger(__name__)


@dataclass
class MarketData:
    """Market data for a symbol"""
    symbol: str
    timestamp_ms: int
    
    # Ticker data
    last_price: float = 0.0
    mark_price: float = 0.0
    index_price: float = 0.0
    price_24h_pct_change: float = 0.0
    
    # Volume
    volume_24h: float = 0.0
    turnover_24h: float = 0.0
    
    # Open Interest
    open_interest: float = 0.0
    open_interest_value: float = 0.0
    
    # Funding
    funding_rate: float = 0.0
    next_funding_time: int = 0
    
    # Orderbook
    best_bid: float = 0.0
    best_ask: float = 0.0
    bid_size: float = 0.0
    ask_size: float = 0.0
    
    # Buy/Sell ratio
    buy_ratio: float = 0.5
    sell_ratio: float = 0.5
    
    # Liquidations (last 15 min)
    liq_long_usd: float = 0.0
    liq_short_usd: float = 0.0


@dataclass
class Kline:
    """OHLCV candle"""
    symbol: str
    timestamp_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    turnover: float


class RateLimiter:
    """Simple rate limiter with backoff"""
    
    def __init__(self, calls_per_second: float):
        self.min_interval = 1.0 / calls_per_second
        self.last_call = 0.0
        self._lock = threading.Lock()
        self._backoff_until = 0.0  # Time until which we should wait (after rate limit hit)
    
    def wait(self):
        """Wait if necessary to respect rate limit"""
        with self._lock:
            now = time.time()
            
            # Check if we're in backoff mode
            if now < self._backoff_until:
                sleep_time = self._backoff_until - now
                logger.debug(f"Rate limiter backoff: sleeping {sleep_time:.1f}s")
                time.sleep(sleep_time)
                now = time.time()
            
            elapsed = now - self.last_call
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self.last_call = time.time()
    
    def trigger_backoff(self, seconds: float = 5.0):
        """Trigger backoff mode after rate limit error"""
        with self._lock:
            self._backoff_until = time.time() + seconds
            logger.warning(f"Rate limit triggered backoff for {seconds}s")


class BybitAPI:
    """Bybit API wrapper with rate limiting and error handling"""
    
    # Note: 10006 (rate limit) removed - we handle it with backoff
    NON_RETRYABLE_CODES = {10001, 10002, 10003, 10004, 10005, 10010, 10016, 10017}
    
    def __init__(self, config: Config):
        self.config = config
        self.bybit_cfg = config.bybit
        
        # REST client
        self._http = HTTP(
            testnet=(self.bybit_cfg.network == "testnet"),
            api_key=self.bybit_cfg.api_key or None,
            api_secret=self.bybit_cfg.api_secret or None,
        )
        
        # Rate limiter
        self._rate_limiter = RateLimiter(self.bybit_cfg.rest_calls_per_second)
        
        # WebSocket clients
        self._ws_perp: Optional[WebSocket] = None
        self._ws_spot: Optional[WebSocket] = None
        
        # Market data cache
        self._market_data: Dict[str, MarketData] = {}
        self._market_data_lock = threading.Lock()
        
        # Liquidations cache (last 15 minutes)
        # Format: {symbol: [(timestamp_ms, side, qty, price), ...]}
        self._liquidations: Dict[str, deque] = {}
        self._liquidations_lock = threading.Lock()
        self._liquidations_max_age_ms = 15 * 60 * 1000  # 15 minutes
        
        # Callbacks
        self._trade_callbacks: List[Callable] = []
        self._orderbook_callbacks: List[Callable] = []
        self._ticker_callbacks: List[Callable] = []
        
        # WS state
        self._ws_subscribed_symbols: set = set()
        self._ws_last_message_time: float = 0.0
        
        # Log available methods for debugging
        http_methods = [m for m in dir(self._http) if not m.startswith('_') and callable(getattr(self._http, m, None))]
        logger.debug(f"Available pybit HTTP methods: {', '.join(sorted(http_methods)[:20])}...")
        
        logger.info(f"BybitAPI initialized (network={self.bybit_cfg.network})")
    
    # ========================
    # REST API
    # ========================
    
    def _rest_call(self, method: str, **kwargs) -> Optional[Dict]:
        """Make REST API call with rate limiting and retry"""
        self._rate_limiter.wait()
        
        for attempt in range(self.bybit_cfg.max_retries):
            try:
                func = getattr(self._http, method, None)
                if func is None:
                    logger.error(f"Method {method} not found in pybit HTTP client")
                    return None
                    
                result = func(**kwargs)
                
                if isinstance(result, dict):
                    ret_code = result.get('retCode', 0)
                    
                    if ret_code == 0:
                        return result.get('result', result)
                    
                    # Rate limit error - trigger backoff
                    if ret_code == 10006:
                        self._rate_limiter.trigger_backoff(10.0)  # 10 second backoff
                        logger.warning(f"Rate limit hit, backing off...")
                        if attempt < self.bybit_cfg.max_retries - 1:
                            time.sleep(5)
                            continue
                    
                    if ret_code in self.NON_RETRYABLE_CODES:
                        logger.debug(f"Bybit non-retryable error {ret_code}: {result.get('retMsg')} for {method}")
                        return None
                    
                    logger.warning(f"Bybit error {ret_code}: {result.get('retMsg')}, attempt {attempt + 1}")
                else:
                    return result
                    
            except Exception as e:
                error_str = str(e)
                # Check for rate limit in exception message
                if '10006' in error_str or 'rate limit' in error_str.lower():
                    self._rate_limiter.trigger_backoff(10.0)
                logger.warning(f"Bybit REST error ({method}): {e}, attempt {attempt + 1}")
            
            if attempt < self.bybit_cfg.max_retries - 1:
                time.sleep(self.bybit_cfg.retry_delay_seconds * (attempt + 1))
        
        return None
    
    def get_tickers(self, category: str = "linear", symbols: Optional[List[str]] = None) -> List[Dict]:
        """Get tickers for category"""
        result = self._rest_call('get_tickers', category=category)
        if not result:
            return []
        
        tickers = result.get('list', [])
        if symbols:
            symbols_set = set(symbols)
            tickers = [t for t in tickers if t.get('symbol') in symbols_set]
        
        return tickers
    
    def get_ticker(self, symbol: str, category: str = "linear") -> Optional[MarketData]:
        """
        Get ticker for a single symbol and return as MarketData
        
        This method is used for fetching individual symbol data like BTCUSDT
        """
        tickers = self.get_tickers(category=category, symbols=[symbol])
        if not tickers:
            return None
        
        ticker = tickers[0]
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        
        data = MarketData(
            symbol=symbol,
            timestamp_ms=now_ms,
            last_price=float(ticker.get('lastPrice', 0)),
            mark_price=float(ticker.get('markPrice', 0)),
            index_price=float(ticker.get('indexPrice', 0)),
            price_24h_pct_change=float(ticker.get('price24hPcnt', 0)) * 100,
            volume_24h=float(ticker.get('volume24h', 0)),
            turnover_24h=float(ticker.get('turnover24h', 0)),
            open_interest=float(ticker.get('openInterest', 0)),
            open_interest_value=float(ticker.get('openInterestValue', 0)),
            funding_rate=float(ticker.get('fundingRate', 0)),
            next_funding_time=int(ticker.get('nextFundingTime', 0)),
            best_bid=float(ticker.get('bid1Price', 0)),
            best_ask=float(ticker.get('ask1Price', 0)),
            bid_size=float(ticker.get('bid1Size', 0)),
            ask_size=float(ticker.get('ask1Size', 0))
        )
        
        # Cache it
        with self._market_data_lock:
            self._market_data[symbol] = data
        
        return data
    
    def get_kline(self, symbol: str, interval: str = "5", limit: int = 200,
                  start_time: Optional[int] = None, end_time: Optional[int] = None,
                  category: str = "linear") -> List[Kline]:
        """Get kline/candlestick data"""
        params = {
            'category': category,
            'symbol': symbol,
            'interval': interval,
            'limit': limit
        }
        if start_time:
            params['start'] = start_time
        if end_time:
            params['end'] = end_time
            
        result = self._rest_call('get_kline', **params)
        
        if not result:
            return []
        
        klines = []
        for item in result.get('list', []):
            try:
                klines.append(Kline(
                    symbol=symbol,
                    timestamp_ms=int(item[0]),
                    open=float(item[1]),
                    high=float(item[2]),
                    low=float(item[3]),
                    close=float(item[4]),
                    volume=float(item[5]),
                    turnover=float(item[6]) if len(item) > 6 else 0.0
                ))
            except (IndexError, ValueError, TypeError):
                continue
        
        return list(reversed(klines))  # Oldest first
    
    def get_klines(self, symbol: str, interval: str = "5", limit: int = 200,
                   start_time: Optional[int] = None, end_time: Optional[int] = None) -> Optional[List[Kline]]:
        """Alias for get_kline - fetch klines for a symbol"""
        return self.get_kline(symbol, interval, limit, start_time, end_time)
    
    def get_open_interest(self, symbol: str, category: str = "linear") -> Optional[Dict]:
        """Get current open interest for symbol"""
        result = self._rest_call(
            'get_open_interest',
            category=category,
            symbol=symbol,
            intervalTime='5min',
            limit=1
        )
        
        if result and result.get('list'):
            item = result['list'][0]
            return {
                'open_interest': float(item.get('openInterest', 0)),
                'timestamp_ms': int(item.get('timestamp', 0))
            }
        return None
    
    def get_open_interest_history(self, symbol: str, category: str = "linear", 
                                   interval: str = "5min", limit: int = 50) -> List[Dict]:
        """
        Get historical open interest data
        
        Args:
            symbol: Trading pair symbol
            category: linear/inverse
            interval: 5min, 15min, 30min, 1h, 4h, 1d
            limit: Number of records (max 200)
            
        Returns:
            List of {open_interest, timestamp_ms} sorted by timestamp ascending
        """
        result = self._rest_call(
            'get_open_interest',
            category=category,
            symbol=symbol,
            intervalTime=interval,
            limit=min(limit, 200)
        )
        
        if not result or not result.get('list'):
            return []
        
        # Parse and sort by timestamp ascending
        data = []
        for item in result['list']:
            data.append({
                'open_interest': float(item.get('openInterest', 0)),
                'timestamp_ms': int(item.get('timestamp', 0))
            })
        
        # Sort by timestamp ascending (API returns descending)
        data.sort(key=lambda x: x['timestamp_ms'])
        return data
    
    def get_funding_history(self, symbol: str, category: str = "linear", limit: int = 1) -> List[Dict]:
        """Get funding rate history"""
        result = self._rest_call(
            'get_funding_rate_history',
            category=category,
            symbol=symbol,
            limit=limit
        )
        
        if not result:
            return []
        
        return result.get('list', [])
    
    def get_long_short_ratio(self, symbol: str, category: str = "linear", period: str = "5min") -> Optional[Dict]:
        """
        Get long/short account ratio from Bybit API
        
        Endpoint: /v5/market/account-ratio
        Returns buyRatio (longs) and sellRatio (shorts)
        
        Note: This data is available for ALL perpetual contracts on Bybit
        """
        result = self._rest_call(
            'get_long_short_ratio',
            category=category,
            symbol=symbol,
            period=period,
            limit=1
        )
        
        if not result:
            logger.debug(f"No long/short ratio result for {symbol}")
            return None
        
        if not result.get('list'):
            logger.debug(f"Empty long/short ratio list for {symbol}")
            return None
        
        item = result['list'][0]
        
        # Parse ratios - they come as strings from API
        buy_ratio = float(item.get('buyRatio', 0) or 0)
        sell_ratio = float(item.get('sellRatio', 0) or 0)
        
        logger.debug(f"{symbol} L/S ratio: buy={buy_ratio}, sell={sell_ratio}")
        
        if buy_ratio > 0 and sell_ratio > 0:
            return {
                'buy_ratio': buy_ratio,
                'sell_ratio': sell_ratio,
                'timestamp_ms': int(item.get('timestamp', 0) or 0)
            }
        
        return None
    
    def get_orderbook(self, symbol: str, category: str = "linear", limit: int = 25) -> Optional[Dict]:
        """Get orderbook"""
        result = self._rest_call(
            'get_orderbook',
            category=category,
            symbol=symbol,
            limit=limit
        )
        
        if not result:
            return None
        
        bids = result.get('b', [])
        asks = result.get('a', [])
        
        bid_depth = sum(float(b[1]) * float(b[0]) for b in bids[:10])
        ask_depth = sum(float(a[1]) * float(a[0]) for a in asks[:10])
        
        best_bid = float(bids[0][0]) if bids else 0.0
        best_ask = float(asks[0][0]) if asks else 0.0
        
        return {
            'best_bid': best_bid,
            'best_ask': best_ask,
            'bid_depth_usd': bid_depth,
            'ask_depth_usd': ask_depth,
            'spread_pct': ((best_ask - best_bid) / best_bid * 100) if best_bid > 0 else 0.0,
            'imbalance': bid_depth / (bid_depth + ask_depth) if (bid_depth + ask_depth) > 0 else 0.5
        }
    
    def get_recent_trades(self, symbol: str, category: str = "linear", limit: int = 100) -> List[Dict]:
        """Get recent trades"""
        result = self._rest_call(
            'get_public_trade_history',
            category=category,
            symbol=symbol,
            limit=limit
        )
        
        if not result:
            return []
        
        return result.get('list', [])
    
    # ========================
    # Data Aggregation
    # ========================
    
    def fetch_market_data(self, symbol: str) -> Optional[MarketData]:
        """Fetch comprehensive market data for a symbol"""
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        
        # Get ticker
        tickers = self.get_tickers(category="linear", symbols=[symbol])
        if not tickers:
            return None
        
        ticker = tickers[0]
        
        # Parse with 'or 0' to handle empty strings and None
        data = MarketData(
            symbol=symbol,
            timestamp_ms=now_ms,
            last_price=float(ticker.get('lastPrice') or 0),
            mark_price=float(ticker.get('markPrice') or 0),
            index_price=float(ticker.get('indexPrice') or 0),
            price_24h_pct_change=float(ticker.get('price24hPcnt') or 0) * 100,
            volume_24h=float(ticker.get('volume24h') or 0),
            turnover_24h=float(ticker.get('turnover24h') or 0),
            open_interest=float(ticker.get('openInterest') or 0),
            open_interest_value=float(ticker.get('openInterestValue') or 0),
            funding_rate=float(ticker.get('fundingRate') or 0),
            next_funding_time=int(ticker.get('nextFundingTime') or 0),
            best_bid=float(ticker.get('bid1Price') or 0),
            best_ask=float(ticker.get('ask1Price') or 0),
            bid_size=float(ticker.get('bid1Size') or 0),
            ask_size=float(ticker.get('ask1Size') or 0)
        )
        
        # Get long/short ratio
        ls_ratio = self.get_long_short_ratio(symbol)
        if ls_ratio:
            data.buy_ratio = ls_ratio['buy_ratio']
            data.sell_ratio = ls_ratio['sell_ratio']
        
        # Get orderbook depth
        orderbook = self.get_orderbook(symbol)
        if orderbook:
            data.best_bid = orderbook['best_bid']
            data.best_ask = orderbook['best_ask']
        
        # Get liquidations from cache (populated via WebSocket)
        liqs = self.get_liquidations_15m(symbol)
        data.liq_long_usd = liqs['long_usd']
        data.liq_short_usd = liqs['short_usd']
        
        # Cache it
        with self._market_data_lock:
            self._market_data[symbol] = data
        
        return data
    
    def get_cached_market_data(self, symbol: str) -> Optional[MarketData]:
        """Get cached market data"""
        with self._market_data_lock:
            return self._market_data.get(symbol)
    
    # ========================
    # Batch Operations
    # ========================
    
    def fetch_all_market_data(self, symbols: List[str], batch_size: int = 10) -> Dict[str, MarketData]:
        """Fetch market data for multiple symbols with batching"""
        results = {}
        
        # Get all tickers at once (more efficient)
        tickers = self.get_tickers(category="linear", symbols=symbols)
        ticker_map = {t['symbol']: t for t in tickers}
        
        for symbol in symbols:
            try:
                ticker = ticker_map.get(symbol)
                if not ticker:
                    continue
                
                now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
                
                # Parse with 'or 0' to handle empty strings and None
                funding_rate = float(ticker.get('fundingRate') or 0)
                
                data = MarketData(
                    symbol=symbol,
                    timestamp_ms=now_ms,
                    last_price=float(ticker.get('lastPrice') or 0),
                    mark_price=float(ticker.get('markPrice') or 0),
                    index_price=float(ticker.get('indexPrice') or 0),
                    price_24h_pct_change=float(ticker.get('price24hPcnt') or 0) * 100,
                    volume_24h=float(ticker.get('volume24h') or 0),
                    turnover_24h=float(ticker.get('turnover24h') or 0),
                    open_interest=float(ticker.get('openInterest') or 0),
                    open_interest_value=float(ticker.get('openInterestValue') or 0),
                    funding_rate=funding_rate,
                    next_funding_time=int(ticker.get('nextFundingTime') or 0),
                    best_bid=float(ticker.get('bid1Price') or 0),
                    best_ask=float(ticker.get('ask1Price') or 0),
                    bid_size=float(ticker.get('bid1Size') or 0),
                    ask_size=float(ticker.get('ask1Size') or 0)
                )
                
                # Get long/short ratio for EVERY symbol
                ls_ratio = self.get_long_short_ratio(symbol)
                if ls_ratio:
                    data.buy_ratio = ls_ratio['buy_ratio']
                    data.sell_ratio = ls_ratio['sell_ratio']
                
                # Get liquidations from cache (populated via WebSocket)
                liqs = self.get_liquidations_15m(symbol)
                data.liq_long_usd = liqs['long_usd']
                data.liq_short_usd = liqs['short_usd']
                
                results[symbol] = data
                
                # Cache it
                with self._market_data_lock:
                    self._market_data[symbol] = data
                    
            except Exception as e:
                logger.warning(f"Error fetching market data for {symbol}: {e}")
        
        return results
    
    def fetch_klines_batch(self, symbols: List[str], interval: str = "5", 
                           limit: int = 200) -> Dict[str, List[Kline]]:
        """Fetch klines for multiple symbols"""
        results = {}
        
        for symbol in symbols:
            try:
                klines = self.get_kline(symbol, interval=interval, limit=limit)
                if klines:
                    results[symbol] = klines
            except Exception as e:
                logger.warning(f"Error fetching klines for {symbol}: {e}")
        
        return results
    
    # ========================
    # WebSocket
    # ========================
    
    def start_websocket(self, symbols: List[str]):
        """Start WebSocket connections and subscribe to symbols"""
        try:
            # Perp WebSocket
            self._ws_perp = WebSocket(
                testnet=(self.bybit_cfg.network == "testnet"),
                channel_type="linear",
            )
            
            # Log available WS methods for debugging
            ws_methods = [m for m in dir(self._ws_perp) if not m.startswith('_') and 'stream' in m.lower()]
            logger.debug(f"Available WebSocket stream methods: {ws_methods}")
            
            # Subscribe to tickers only
            # Note: liquidation_stream is deprecated and unreliable in pybit
            for symbol in symbols:
                try:
                    self._ws_perp.ticker_stream(
                        symbol=symbol,
                        callback=self._on_ticker_message
                    )
                    self._ws_subscribed_symbols.add(symbol)
                except Exception as e:
                    logger.warning(f"Failed to subscribe to ticker {symbol}: {e}")
            
            logger.info(f"WebSocket started, subscribed to {len(self._ws_subscribed_symbols)} symbols")
            
        except Exception as e:
            logger.error(f"Failed to start WebSocket: {e}")
    
    def stop_websocket(self):
        """Stop WebSocket connections"""
        try:
            if self._ws_perp:
                self._ws_perp.exit()
                self._ws_perp = None
        except Exception as e:
            logger.warning(f"Error stopping WebSocket: {e}")
        
        self._ws_subscribed_symbols.clear()
        logger.info("WebSocket stopped")
    
    def _on_ticker_message(self, message: dict):
        """Handle ticker WebSocket message"""
        try:
            self._ws_last_message_time = time.time()
            
            data = message.get('data', {})
            symbol = data.get('symbol')
            if not symbol:
                return
            
            now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
            
            with self._market_data_lock:
                if symbol not in self._market_data:
                    self._market_data[symbol] = MarketData(symbol=symbol, timestamp_ms=now_ms)
                
                md = self._market_data[symbol]
                md.timestamp_ms = now_ms
                
                # Safe float conversion (handle empty strings from Bybit)
                def safe_float(val, default=0.0):
                    if val is None or val == '':
                        return default
                    try:
                        return float(val)
                    except (ValueError, TypeError):
                        return default
                
                if 'lastPrice' in data and data['lastPrice']:
                    md.last_price = safe_float(data['lastPrice'], md.last_price)
                if 'markPrice' in data and data['markPrice']:
                    md.mark_price = safe_float(data['markPrice'], md.mark_price)
                if 'volume24h' in data and data['volume24h']:
                    md.volume_24h = safe_float(data['volume24h'], md.volume_24h)
                if 'turnover24h' in data and data['turnover24h']:
                    md.turnover_24h = safe_float(data['turnover24h'], md.turnover_24h)
                if 'openInterest' in data and data['openInterest']:
                    md.open_interest = safe_float(data['openInterest'], md.open_interest)
                if 'openInterestValue' in data and data['openInterestValue']:
                    md.open_interest_value = safe_float(data['openInterestValue'], md.open_interest_value)
                if 'fundingRate' in data and data['fundingRate']:
                    md.funding_rate = safe_float(data['fundingRate'], md.funding_rate)
                if 'bid1Price' in data and data['bid1Price']:
                    md.best_bid = safe_float(data['bid1Price'], md.best_bid)
                if 'ask1Price' in data and data['ask1Price']:
                    md.best_ask = safe_float(data['ask1Price'], md.best_ask)
            
            # Call registered callbacks
            for callback in self._ticker_callbacks:
                try:
                    callback(symbol, self._market_data[symbol])
                except Exception as e:
                    logger.warning(f"Ticker callback error: {e}")
                    
        except Exception as e:
            logger.warning(f"Error processing ticker message: {e}")
    
    def add_ticker_callback(self, callback: Callable):
        """Register callback for ticker updates"""
        self._ticker_callbacks.append(callback)
    
    def is_ws_healthy(self, stale_threshold_seconds: float = 60.0) -> bool:
        """Check if WebSocket is healthy"""
        if not self._ws_perp:
            return False
        
        if self._ws_last_message_time == 0:
            return True  # Just started
        
        age = time.time() - self._ws_last_message_time
        return age < stale_threshold_seconds
    
    # ========================
    # Liquidations
    # ========================
    
    def _on_liquidation_message(self, message: dict):
        """Handle liquidation WebSocket message"""
        try:
            data = message.get('data', {})
            symbol = data.get('symbol')
            if not symbol:
                return
            
            now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
            side = data.get('side', '')  # Buy = short liquidation, Sell = long liquidation
            qty = float(data.get('size') or 0)
            price = float(data.get('price') or 0)
            
            if qty > 0 and price > 0:
                with self._liquidations_lock:
                    if symbol not in self._liquidations:
                        self._liquidations[symbol] = deque(maxlen=1000)
                    
                    self._liquidations[symbol].append((now_ms, side, qty, price))
                    
                    # Clean old entries
                    self._clean_old_liquidations(symbol)
                    
                    logger.debug(f"Liquidation: {symbol} {side} {qty} @ {price} (${qty * price:.2f})")
                    
        except Exception as e:
            logger.debug(f"Error processing liquidation message: {e}")
    
    def _clean_old_liquidations(self, symbol: str):
        """Remove liquidations older than 15 minutes"""
        if symbol not in self._liquidations:
            return
        
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        cutoff = now_ms - self._liquidations_max_age_ms
        
        while self._liquidations[symbol] and self._liquidations[symbol][0][0] < cutoff:
            self._liquidations[symbol].popleft()
    
    def get_liquidations_15m(self, symbol: str) -> Dict[str, float]:
        """
        Get aggregated liquidations for last 15 minutes
        
        Returns:
            {
                'long_usd': total long liquidations in USD,
                'short_usd': total short liquidations in USD
            }
        """
        with self._liquidations_lock:
            self._clean_old_liquidations(symbol)
            
            if symbol not in self._liquidations:
                return {'long_usd': 0.0, 'short_usd': 0.0}
            
            long_usd = 0.0
            short_usd = 0.0
            
            for ts_ms, side, qty, price in self._liquidations[symbol]:
                value = qty * price
                if side == 'Sell':  # Sell = long position liquidated
                    long_usd += value
                elif side == 'Buy':  # Buy = short position liquidated  
                    short_usd += value
            
            return {'long_usd': long_usd, 'short_usd': short_usd}
    
    def close(self):
        """Cleanup resources"""
        try:
            self.stop_websocket()
        except Exception as e:
            logger.debug(f"Error stopping websocket: {e}")
        logger.info("BybitAPI closed")
