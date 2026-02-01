"""
Market Data API module - CoinMarketCap only
Handles supply data fetching with proper rate limiting

Supports:
- CMC slug lookup (preferred, most reliable)
- Contract address lookup
- Symbol lookup (fallback)
"""
import time
import logging
import threading
import requests
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from collections import deque

logger = logging.getLogger(__name__)


# CoinMarketCap URLs
CMC_URL_V1 = "https://pro-api.coinmarketcap.com/v1"
CMC_URL_V2 = "https://pro-api.coinmarketcap.com/v2"


@dataclass
class SupplyData:
    """Supply data from CMC API"""
    symbol: str
    circulating_supply: Optional[float] = None
    total_supply: Optional[float] = None
    max_supply: Optional[float] = None
    volume_24h_usd: Optional[float] = None
    source: str = "none"
    fetched_at_ms: int = 0
    
    @property
    def is_valid(self) -> bool:
        return self.circulating_supply is not None and self.circulating_supply > 0


class KeyRotator:
    """Simple API key rotator with rate limiting"""
    
    def __init__(self, keys: List[str], calls_per_minute: int = 30):
        self.keys = [k.strip() for k in keys if k and k.strip()]
        self.calls_per_minute = calls_per_minute
        self.min_interval = 60.0 / calls_per_minute if calls_per_minute > 0 else 2.0
        
        self._lock = threading.Lock()
        self._current_idx = 0
        self._last_call_time: Dict[str, float] = {}
        self._exhausted_until: Dict[str, float] = {}
    
    @property
    def has_keys(self) -> bool:
        return len(self.keys) > 0
    
    def is_all_exhausted(self) -> bool:
        now = time.time()
        with self._lock:
            return all(
                self._exhausted_until.get(k, 0) > now 
                for k in self.keys
            )
    
    def wait_for_key(self, timeout: float = 30.0) -> Optional[str]:
        """Get an available API key, waiting if necessary"""
        deadline = time.time() + timeout
        
        while time.time() < deadline:
            key = self._get_available_key()
            if key:
                return key
            time.sleep(0.5)
        
        return None
    
    def _get_available_key(self) -> Optional[str]:
        if not self.keys:
            return None
        
        now = time.time()
        
        with self._lock:
            for _ in range(len(self.keys)):
                key = self.keys[self._current_idx]
                self._current_idx = (self._current_idx + 1) % len(self.keys)
                
                # Check if exhausted
                if self._exhausted_until.get(key, 0) > now:
                    continue
                
                # Check rate limit
                last_call = self._last_call_time.get(key, 0)
                if now - last_call >= self.min_interval:
                    self._last_call_time[key] = now
                    return key
        
        return None
    
    def mark_key_exhausted(self, key: str, seconds: int = 60):
        """Mark a key as exhausted for a period"""
        with self._lock:
            self._exhausted_until[key] = time.time() + seconds


class MarketDataAPI:
    """
    CoinMarketCap-only market data API
    
    Priority for resolving tokens:
    1. CMC slug (if provided) - most reliable
    2. Contract address lookup
    3. Symbol lookup (fallback)
    """
    
    def __init__(self, cmc_api_keys: List[str], calls_per_minute: int = 30, timeout: float = 10.0):
        """
        Initialize CMC API client
        
        Args:
            cmc_api_keys: List of CMC API keys
            calls_per_minute: Rate limit per key
            timeout: Request timeout in seconds
        """
        self.key_rotator = KeyRotator(cmc_api_keys, calls_per_minute)
        self.timeout = timeout
        
        self._session = requests.Session()
        self._session.headers.update({
            "Accept": "application/json",
            "User-Agent": "TradingBot/2.0"
        })
        
        # Caches
        self._slug_to_id: Dict[str, int] = {}
        self._contract_to_id: Dict[str, int] = {}
        self._symbol_to_id: Dict[str, int] = {}
        self._supply_cache: Dict[str, SupplyData] = {}
        self._lock = threading.Lock()
        
        # Cache TTL
        self._cache_ttl_ms = 24 * 60 * 60 * 1000  # 24 hours
        
        logger.info(f"MarketDataAPI initialized: CMC keys={len(cmc_api_keys)}")
    
    def preload_cache(self, supply_list: List[SupplyData]):
        """Preload cache with supply data from database"""
        with self._lock:
            for data in supply_list:
                self._supply_cache[data.symbol] = data
    
    def _make_request(self, endpoint: str, params: Optional[Dict] = None, 
                      use_v1: bool = False) -> Tuple[Optional[Dict], bool]:
        """
        Make API request to CMC
        
        Returns:
            (data, should_retry) - data if success, should_retry indicates if error is retryable
        """
        if not self.key_rotator.has_keys:
            return None, False
        
        if self.key_rotator.is_all_exhausted():
            return None, True
        
        api_key = self.key_rotator.wait_for_key(timeout=10)
        if not api_key:
            return None, True
        
        base_url = CMC_URL_V1 if use_v1 else CMC_URL_V2
        url = f"{base_url}/{endpoint}"
        headers = {"X-CMC_PRO_API_KEY": api_key}
        
        try:
            response = self._session.get(url, params=params, headers=headers, timeout=self.timeout)
            
            if response.status_code == 200:
                return response.json(), False
            
            if response.status_code == 429:
                self.key_rotator.mark_key_exhausted(api_key, 60)
                logger.warning("CMC rate limited")
                return None, True
            
            if response.status_code == 400:
                # Bad request - invalid params, don't retry
                logger.debug(f"CMC bad request: {response.text[:200]}")
                return None, False
            
            if response.status_code == 404:
                # Not found
                return None, False
            
            logger.warning(f"CMC API error {response.status_code}")
            return None, True
            
        except requests.exceptions.Timeout:
            logger.warning("CMC request timeout")
            return None, True
        except Exception as e:
            logger.error(f"CMC request error: {e}")
            return None, True
    
    def _resolve_cmc_id(self, symbol: str, contract_address: Optional[str] = None, 
                        cmc_slug: Optional[str] = None) -> Optional[int]:
        """
        Resolve symbol to CMC ID
        
        Priority:
        1. CMC slug (most reliable)
        2. Contract address
        3. Symbol name
        """
        # 1. Try CMC slug first (most reliable)
        if cmc_slug:
            with self._lock:
                if cmc_slug in self._slug_to_id:
                    return self._slug_to_id[cmc_slug]
            
            logger.debug(f"CMC: resolving by slug '{cmc_slug}' for {symbol}")
            
            # Use v1 slug endpoint
            data, _ = self._make_request(
                "cryptocurrency/info",
                params={"slug": cmc_slug},
                use_v1=True
            )
            if data and "data" in data:
                for cmc_id, info in data["data"].items():
                    with self._lock:
                        self._slug_to_id[cmc_slug] = int(cmc_id)
                    logger.debug(f"Resolved {symbol} via slug '{cmc_slug}' -> CMC ID {cmc_id}")
                    return int(cmc_id)
            
            logger.debug(f"CMC: slug '{cmc_slug}' not found for {symbol}")
        
        # 2. Try contract address
        if contract_address and contract_address.strip():
            query_contract = contract_address.strip()
            
            # Для Move форматов (Sui/Aptos) извлекаем только адрес
            if "::" in query_contract:
                query_contract = query_contract.split("::")[0]
            
            # Для hex без 0x добавляем префикс
            if len(query_contract) >= 64 and not query_contract.startswith('0x') and \
               all(c in '0123456789abcdefABCDEF' for c in query_contract):
                query_contract = "0x" + query_contract
            
            contract_lower = query_contract.lower()
            
            with self._lock:
                if contract_lower in self._contract_to_id:
                    return self._contract_to_id[contract_lower]
            
            logger.debug(f"CMC: resolving by contract {query_contract[:20]}... for {symbol}")
            
            data, _ = self._make_request(
                "cryptocurrency/info",
                params={"address": query_contract}
            )
            if data and "data" in data:
                for cmc_id, info in data["data"].items():
                    with self._lock:
                        self._contract_to_id[contract_lower] = int(cmc_id)
                    logger.debug(f"Resolved {symbol} via contract -> CMC ID {cmc_id}")
                    return int(cmc_id)
            
            logger.debug(f"CMC: contract {query_contract[:15]}... not found for {symbol}")
        
        # 3. Try symbol lookup (fallback)
        base = symbol.upper().replace("USDT", "").replace("USDC", "").replace("PERP", "")
        if base.startswith("1000"):
            base = base[4:]
        
        with self._lock:
            if base in self._symbol_to_id:
                return self._symbol_to_id[base]
        
        logger.debug(f"CMC: resolving by symbol '{base}' for {symbol}")
        
        data, _ = self._make_request(
            "cryptocurrency/map",
            params={"symbol": base, "limit": 1},
            use_v1=True
        )
        if data and "data" in data and data["data"]:
            cmc_id = data["data"][0].get("id")
            if cmc_id:
                with self._lock:
                    self._symbol_to_id[base] = cmc_id
                logger.debug(f"Resolved {symbol} via symbol '{base}' -> CMC ID {cmc_id}")
                return cmc_id
        
        logger.debug(f"CMC: symbol '{base}' not found for {symbol}")
        return None
    
    def get_supply_data(self, symbol: str, contract_address: Optional[str] = None,
                        cmc_slug: Optional[str] = None) -> Optional[SupplyData]:
        """
        Get supply data for a symbol
        
        Args:
            symbol: Trading symbol (e.g., "BTCUSDT")
            contract_address: Optional contract address
            cmc_slug: Optional CMC slug (e.g., "momentum-token")
        
        Returns:
            SupplyData or None if not found
        """
        # Check cache first
        with self._lock:
            if symbol in self._supply_cache:
                cached = self._supply_cache[symbol]
                now_ms = int(time.time() * 1000)
                if cached.fetched_at_ms and (now_ms - cached.fetched_at_ms) < self._cache_ttl_ms:
                    return cached
        
        # Resolve CMC ID
        cmc_id = self._resolve_cmc_id(symbol, contract_address, cmc_slug)
        if not cmc_id:
            logger.debug(f"Could not resolve CMC ID for {symbol}")
            return None
        
        # Fetch supply data
        data, _ = self._make_request(
            "cryptocurrency/quotes/latest",
            params={"id": str(cmc_id)}
        )
        
        if not data or "data" not in data:
            return None
        
        coin_data = data["data"].get(str(cmc_id), {})
        
        supply_data = SupplyData(
            symbol=symbol,
            circulating_supply=coin_data.get("circulating_supply"),
            total_supply=coin_data.get("total_supply"),
            max_supply=coin_data.get("max_supply"),
            volume_24h_usd=coin_data.get("quote", {}).get("USD", {}).get("volume_24h"),
            source="coinmarketcap",
            fetched_at_ms=int(time.time() * 1000)
        )
        
        # Cache result
        with self._lock:
            self._supply_cache[symbol] = supply_data
        
        return supply_data
    
    def get_supply_batch(self, symbols_info: List[Dict]) -> Dict[str, SupplyData]:
        """
        Get supply data for multiple symbols
        
        Args:
            symbols_info: List of dicts with keys: symbol, contract_address, cmc_slug
        
        Returns:
            Dict of symbol -> SupplyData
        """
        results = {}
        
        for info in symbols_info:
            symbol = info.get('symbol')
            contract = info.get('contract_address')
            slug = info.get('cmc_slug')
            
            if not symbol:
                continue
            
            try:
                data = self.get_supply_data(symbol, contract, slug)
                if data and data.is_valid:
                    results[symbol] = data
            except Exception as e:
                logger.warning(f"Error fetching supply for {symbol}: {e}")
        
        return results
