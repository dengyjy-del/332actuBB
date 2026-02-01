"""
Configuration management module

FIXES:
- FDV calculation: use max_supply if available, otherwise total_supply
  Per CoinMarketCap: "FDV and Minted Market Cap (MMC) are the same when 
  max supply = total supply or when max supply is infinite"
"""
import os
import yaml
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime

logger = logging.getLogger(__name__)


def _get_project_root() -> Path:
    """Get project root directory"""
    return Path(__file__).parent.parent


def _load_yaml(path: Path) -> Dict[str, Any]:
    """Load YAML file"""
    if not path.exists():
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


@dataclass
class BybitConfig:
    network: str = "mainnet"
    api_key: str = ""
    api_secret: str = ""
    rest_calls_per_second: float = 5.0
    rest_timeout_seconds: float = 10.0
    ws_ping_interval: int = 20
    ws_reconnect_delay: int = 5
    ws_max_subscriptions_per_connection: int = 50
    max_retries: int = 3
    retry_delay_seconds: float = 1.0
    category_perp: str = "linear"
    category_spot: str = "spot"


@dataclass 
class CoinGeckoConfig:
    enabled: bool = True
    api_keys: List[str] = field(default_factory=list)
    cache_ttl_seconds: int = 86400  # 24 hours
    calls_per_minute_per_key: int = 30
    timeout_seconds: float = 10.0
    max_retries: int = 2


@dataclass
class CoinMarketCapConfig:
    enabled: bool = True
    api_keys: List[str] = field(default_factory=list)
    calls_per_minute_per_key: int = 30
    timeout_seconds: float = 10.0


@dataclass
class DataCollectionConfig:
    timeframes: List[int] = field(default_factory=lambda: [1, 3, 5, 15, 60, 240, 1440])
    kline_timeframe: str = "5"
    kline_limit: int = 1000
    snapshot_interval_seconds: int = 300


@dataclass
class SignalsConfig:
    score_threshold: float = 0.70
    min_marketcap_usd: float = 1_000_000
    volume_spike_multiplier: float = 3.0
    oi_change_significant_pct: float = 5.0
    price_move_significant_pct: float = 3.0
    funding_extreme_pct: float = 0.1


@dataclass
class MLConfig:
    enabled: bool = True
    models_dir: str = "models/gb"
    min_samples_for_training: int = 100
    max_training_samples: int = 0  # 0 = no limit (use ALL data for better learning)
    retrain_interval_hours: int = 6
    horizons_minutes: List[int] = field(default_factory=lambda: [15, 60, 240, 1440, 4320])
    use_progressive_labeling: bool = True
    catboost_iterations: int = 500
    catboost_depth: int = 6
    catboost_learning_rate: float = 0.03
    catboost_l2_leaf_reg: float = 3.0
    prediction_threshold_high: float = 0.80
    prediction_threshold_medium: float = 0.65
    
    # Signal quality filters
    min_tp_pct: float = 20.0  # Минимальный TP в % (20% = x1.2)
    min_risk_reward: float = 2.0  # Минимальный Risk/Reward (TP/SL >= 2)
    max_sl_pct: float = 15.0  # Максимальный SL в %


@dataclass
class TelegramChannelConfig:
    enabled: bool = False
    bot_token: str = ""
    chat_id: str = ""
    message_thread_id: Optional[int] = None


@dataclass
class TelegramConfig:
    snapshots: TelegramChannelConfig = field(default_factory=TelegramChannelConfig)
    trading: TelegramChannelConfig = field(default_factory=TelegramChannelConfig)
    max_messages_per_minute: int = 20
    message_delay_seconds: float = 0.5


@dataclass
class GeneralConfig:
    tick_interval_seconds: float = 5.0
    warmup_ticks: int = 5
    signal_cooldown_seconds: int = 1800  # 30 min cooldown for trading signals
    snapshot_cooldown_seconds: int = 300  # 5 min cooldown for snapshots per symbol
    global_cooldown_seconds: int = 10
    live_mode: bool = True
    supply_refresh_interval_hours: int = 24  # How often to refresh supply data


@dataclass
class DatabaseConfig:
    path: str = "data/trading_bot.db"
    cleanup_older_than_days: int = 30


@dataclass
class LoggingConfig:
    level: str = "INFO"
    file: str = "logs/bot.log"
    max_size_mb: int = 50
    backup_count: int = 5
    json_format: bool = False


@dataclass
class SymbolInfo:
    """Information about a trading symbol"""
    bybit_symbol: str  # e.g., "1000PEPEUSDT"
    base_asset: str    # e.g., "1000PEPE"
    contract_address: Optional[str] = None
    cmc_slug: Optional[str] = None  # CMC URL slug, e.g., "momentum-token"
    
    # Cached supply data (fetched from CMC)
    circulating_supply: Optional[float] = None
    total_supply: Optional[float] = None
    max_supply: Optional[float] = None
    volume_24h_usd: Optional[float] = None
    
    # Calculated values (using Bybit price)
    market_cap_usd: Optional[float] = None
    fdv_usd: Optional[float] = None
    
    # Timestamps
    supply_fetched_at_ms: Optional[int] = None
    total_supply_fetched: bool = False  # Flag: total_supply never changes, fetch once
    
    def update_supply(
        self, 
        circulating_supply: Optional[float],
        total_supply: Optional[float],
        max_supply: Optional[float],
        volume_24h_usd: Optional[float],
        fetched_at_ms: int
    ):
        """Update supply data"""
        self.circulating_supply = circulating_supply
        self.supply_fetched_at_ms = fetched_at_ms
        self.volume_24h_usd = volume_24h_usd
        self.max_supply = max_supply
        
        # Only update total_supply if not already fetched (it never changes)
        if not self.total_supply_fetched and total_supply:
            self.total_supply = total_supply
            self.total_supply_fetched = True
    
    def update_marketcap(self, bybit_price: float):
        """
        Calculate marketcap and FDV using Bybit price
        
        Formulas:
        - marketcap = circulating_supply × price
        - FDV = max_supply × price (if max_supply exists and > 0)
        - FDV = total_supply × price (if max_supply is null/infinite)
        
        Per CoinMarketCap: "FDV and Minted Market Cap (MMC) are the same 
        when max supply = total supply or when max supply is infinite"
        """
        if bybit_price <= 0:
            return
        
        # Calculate marketcap from circulating supply
        if self.circulating_supply and self.circulating_supply > 0:
            self.market_cap_usd = self.circulating_supply * bybit_price
        
        # Calculate FDV:
        # - Use max_supply if available and > 0
        # - Otherwise use total_supply (when max_supply is null/infinite)
        if self.max_supply and self.max_supply > 0:
            # Token has a defined max supply cap
            self.fdv_usd = self.max_supply * bybit_price
        elif self.total_supply and self.total_supply > 0:
            # max_supply is null/infinite - use total_supply for FDV
            # This is the "Minted Market Cap" scenario
            self.fdv_usd = self.total_supply * bybit_price
    
    def needs_supply_refresh(self, refresh_interval_hours: int = 24) -> bool:
        """Check if supply data needs refresh"""
        if self.supply_fetched_at_ms is None:
            return True
        
        import time
        age_hours = (time.time() * 1000 - self.supply_fetched_at_ms) / (1000 * 3600)
        return age_hours >= refresh_interval_hours
    
    def needs_total_supply(self) -> bool:
        """Check if total_supply needs to be fetched (only once)"""
        return not self.total_supply_fetched


class Config:
    """Main configuration class"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.project_root = _get_project_root()
        
        # Determine config path
        if config_path:
            self.config_path = Path(config_path)
        else:
            self.config_path = self.project_root / "config.yaml"
        
        # Load config
        self._raw = _load_yaml(self.config_path)
        
        # Parse sections
        self.general = self._parse_general()
        self.bybit = self._parse_bybit()
        self.coingecko = self._parse_coingecko()
        self.coinmarketcap = self._parse_coinmarketcap()
        self.data_collection = self._parse_data_collection()
        self.signals = self._parse_signals()
        self.ml = self._parse_ml()
        self.telegram = self._parse_telegram()
        self.database = self._parse_database()
        self.logging = self._parse_logging()
        
        # Load symbols
        self.symbols_file = self._raw.get('symbols_file', 'data/symbols.yaml')
        self.symbols_reload_interval = self._raw.get('symbols_reload_interval_seconds', 60)
        self.symbols: Dict[str, SymbolInfo] = {}
        self._symbols_file_mtime: float = 0
        self._load_symbols()
    
    def _parse_general(self) -> GeneralConfig:
        g = self._raw.get('general', {})
        return GeneralConfig(
            tick_interval_seconds=float(g.get('tick_interval_seconds', 5.0)),
            warmup_ticks=int(g.get('warmup_ticks', 5)),
            signal_cooldown_seconds=int(g.get('signal_cooldown_seconds', 1800)),
            global_cooldown_seconds=int(g.get('global_cooldown_seconds', 10)),
            live_mode=bool(g.get('live_mode', True)),
            supply_refresh_interval_hours=int(g.get('supply_refresh_interval_hours', 24))
        )
    
    def _parse_bybit(self) -> BybitConfig:
        b = self._raw.get('bybit', {})
        return BybitConfig(
            network=str(b.get('network', 'mainnet')),
            api_key=str(b.get('api_key', '') or os.environ.get('BYBIT_API_KEY', '')),
            api_secret=str(b.get('api_secret', '') or os.environ.get('BYBIT_API_SECRET', '')),
            rest_calls_per_second=float(b.get('rest_calls_per_second', 5.0)),
            rest_timeout_seconds=float(b.get('rest_timeout_seconds', 10.0)),
            ws_ping_interval=int(b.get('ws_ping_interval', 20)),
            ws_reconnect_delay=int(b.get('ws_reconnect_delay', 5)),
            ws_max_subscriptions_per_connection=int(b.get('ws_max_subscriptions_per_connection', 50)),
            max_retries=int(b.get('max_retries', 3)),
            retry_delay_seconds=float(b.get('retry_delay_seconds', 1.0)),
            category_perp=str(b.get('category_perp', 'linear')),
            category_spot=str(b.get('category_spot', 'spot'))
        )
    
    def _parse_coingecko(self) -> CoinGeckoConfig:
        c = self._raw.get('coingecko', {})
        keys = c.get('api_keys', [])
        # Filter empty keys and add from env
        keys = [k for k in keys if k]
        env_keys = os.environ.get('COINGECKO_API_KEYS', '').split(',')
        keys.extend([k.strip() for k in env_keys if k.strip()])
        
        return CoinGeckoConfig(
            enabled=bool(c.get('enabled', True)),
            api_keys=keys,
            cache_ttl_seconds=int(c.get('cache_ttl_seconds', 86400)),
            calls_per_minute_per_key=int(c.get('calls_per_minute_per_key', 30)),
            timeout_seconds=float(c.get('timeout_seconds', 10.0)),
            max_retries=int(c.get('max_retries', 2))
        )
    
    def _parse_coinmarketcap(self) -> CoinMarketCapConfig:
        c = self._raw.get('coinmarketcap', {})
        keys = c.get('api_keys', [])
        keys = [k for k in keys if k]
        env_keys = os.environ.get('COINMARKETCAP_API_KEYS', '').split(',')
        keys.extend([k.strip() for k in env_keys if k.strip()])
        
        return CoinMarketCapConfig(
            enabled=bool(c.get('enabled', True)),
            api_keys=keys,
            calls_per_minute_per_key=int(c.get('calls_per_minute_per_key', 30)),
            timeout_seconds=float(c.get('timeout_seconds', 10.0))
        )
    
    def _parse_data_collection(self) -> DataCollectionConfig:
        d = self._raw.get('data_collection', {})
        return DataCollectionConfig(
            timeframes=d.get('timeframes', [1, 3, 5, 15, 60, 240, 1440]),
            kline_timeframe=str(d.get('kline_timeframe', '5')),
            kline_limit=int(d.get('kline_limit', 1000)),
            snapshot_interval_seconds=int(d.get('snapshot_interval_seconds', 300))
        )
    
    def _parse_signals(self) -> SignalsConfig:
        s = self._raw.get('signals', {})
        return SignalsConfig(
            score_threshold=float(s.get('score_threshold', 0.70)),
            min_marketcap_usd=float(s.get('min_marketcap_usd', 1_000_000)),
            volume_spike_multiplier=float(s.get('volume_spike_multiplier', 3.0)),
            oi_change_significant_pct=float(s.get('oi_change_significant_pct', 5.0)),
            price_move_significant_pct=float(s.get('price_move_significant_pct', 3.0)),
            funding_extreme_pct=float(s.get('funding_extreme_pct', 0.1))
        )
    
    def _parse_ml(self) -> MLConfig:
        m = self._raw.get('ml', {})
        return MLConfig(
            enabled=bool(m.get('enabled', True)),
            models_dir=str(m.get('models_dir', 'models/gb')),
            min_samples_for_training=int(m.get('min_samples_for_training', 100)),
            max_training_samples=int(m.get('max_training_samples', 0)),  # 0 = no limit
            retrain_interval_hours=int(m.get('retrain_interval_hours', 6)),
            horizons_minutes=m.get('horizons_minutes', [15, 60, 240, 1440, 4320]),
            use_progressive_labeling=bool(m.get('use_progressive_labeling', True)),
            catboost_iterations=int(m.get('catboost_iterations', 500)),
            catboost_depth=int(m.get('catboost_depth', 6)),
            catboost_learning_rate=float(m.get('catboost_learning_rate', 0.03)),
            catboost_l2_leaf_reg=float(m.get('catboost_l2_leaf_reg', 3.0)),
            prediction_threshold_high=float(m.get('prediction_threshold_high', 0.80)),
            prediction_threshold_medium=float(m.get('prediction_threshold_medium', 0.65)),
            min_tp_pct=float(m.get('min_tp_pct', 20.0)),
            min_risk_reward=float(m.get('min_risk_reward', 2.0)),
            max_sl_pct=float(m.get('max_sl_pct', 15.0))
        )
    
    def _parse_telegram(self) -> TelegramConfig:
        t = self._raw.get('telegram', {})
        
        def parse_channel(ch: Dict) -> TelegramChannelConfig:
            return TelegramChannelConfig(
                enabled=bool(ch.get('enabled', False)),
                bot_token=str(ch.get('bot_token', '') or os.environ.get('TELEGRAM_BOT_TOKEN', '')),
                chat_id=str(ch.get('chat_id', '')),
                message_thread_id=ch.get('message_thread_id')
            )
        
        return TelegramConfig(
            snapshots=parse_channel(t.get('snapshots', {})),
            trading=parse_channel(t.get('trading', {})),
            max_messages_per_minute=int(t.get('max_messages_per_minute', 20)),
            message_delay_seconds=float(t.get('message_delay_seconds', 0.5))
        )
    
    def _parse_database(self) -> DatabaseConfig:
        d = self._raw.get('database', {})
        return DatabaseConfig(
            path=str(d.get('path', 'data/trading_bot.db')),
            cleanup_older_than_days=int(d.get('cleanup_older_than_days', 30))
        )
    
    def _parse_logging(self) -> LoggingConfig:
        l = self._raw.get('logging', {})
        return LoggingConfig(
            level=str(l.get('level', 'INFO')),
            file=str(l.get('file', 'logs/bot.log')),
            max_size_mb=int(l.get('max_size_mb', 50)),
            backup_count=int(l.get('backup_count', 5)),
            json_format=bool(l.get('json_format', False))
        )
    
    def _load_symbols(self):
        """Load symbols from YAML file (simplified format)"""
        symbols_path = self.project_root / self.symbols_file
        
        if not symbols_path.exists():
            logger.warning(f"Symbols file not found: {symbols_path}")
            return
        
        try:
            mtime = symbols_path.stat().st_mtime
            if mtime == self._symbols_file_mtime and self.symbols:
                return  # No changes
            
            self._symbols_file_mtime = mtime
            data = _load_yaml(symbols_path)
            
            # Format: symbols is a dict of symbol -> value
            # Value can be:
            #   - null (no contract)
            #   - contract_address (string or hex)
            #   - "contract_address; cmc_slug" (with CMC slug for direct lookup)
            symbols_dict = data.get('symbols', {})
            
            new_symbols = {}
            contracts_loaded = 0
            slugs_loaded = 0
            
            for symbol, value in symbols_dict.items():
                symbol = symbol.upper()
                base_asset = symbol.replace('USDT', '').replace('USDC', '')
                
                contract = None
                cmc_slug = None
                
                if value is not None:
                    # Check if value is int (YAML parsed hex as int)
                    if isinstance(value, int):
                        # Конвертируем int обратно в hex строку
                        # ВАЖНО: hex() теряет ведущие нули!
                        hex_str = hex(value)[2:]  # Убираем "0x"
                        # Padding до 40 символов для EVM-like адресов
                        if len(hex_str) <= 40:
                            hex_str = hex_str.zfill(40)
                        contract = '0x' + hex_str
                        contracts_loaded += 1
                    else:
                        # Value is a string - check if it contains cmc_slug
                        value_str = str(value).strip()
                        
                        if ';' in value_str:
                            # Format: "contract; cmc_slug"
                            parts = value_str.split(';', 1)
                            contract_part = parts[0].strip()
                            slug_part = parts[1].strip() if len(parts) > 1 else None
                            
                            # Parse contract part
                            if contract_part and contract_part.lower() != 'null':
                                contract = contract_part
                                contracts_loaded += 1
                            
                            # Parse slug part
                            if slug_part:
                                cmc_slug = slug_part
                                slugs_loaded += 1
                        else:
                            # Just contract address (no slug)
                            if value_str and value_str.lower() != 'null':
                                contract = value_str
                                contracts_loaded += 1
                
                new_symbols[symbol] = SymbolInfo(
                    bybit_symbol=symbol,
                    base_asset=base_asset,
                    contract_address=contract,
                    cmc_slug=cmc_slug
                )
            
            # Preserve cached data for existing symbols
            for symbol, info in new_symbols.items():
                if symbol in self.symbols:
                    old = self.symbols[symbol]
                    info.market_cap_usd = old.market_cap_usd
                    info.fdv_usd = old.fdv_usd
                    info.circulating_supply = old.circulating_supply
                    info.total_supply = old.total_supply
                    info.max_supply = old.max_supply
                    info.volume_24h_usd = old.volume_24h_usd
                    info.supply_fetched_at_ms = old.supply_fetched_at_ms
                    info.total_supply_fetched = old.total_supply_fetched
                    # Preserve cmc_slug if new one is not set
                    if not info.cmc_slug and old.cmc_slug:
                        info.cmc_slug = old.cmc_slug
            
            self.symbols = new_symbols
            logger.info(f"Loaded {len(new_symbols)} symbols ({contracts_loaded} contracts, {slugs_loaded} CMC slugs) from {symbols_path}")
            
        except Exception as e:
            logger.error(f"Error loading symbols: {e}")
    
    def reload_symbols(self):
        """Force reload symbols from file"""
        self._symbols_file_mtime = 0
        self._load_symbols()
    
    def check_and_reload_symbols(self) -> bool:
        """Check if symbols file changed and reload if needed
        
        Returns:
            True if symbols were reloaded, False otherwise
        """
        symbols_path = self.project_root / self.symbols_file
        
        if not symbols_path.exists():
            return False
        
        try:
            mtime = symbols_path.stat().st_mtime
            if mtime != self._symbols_file_mtime:
                old_count = len(self.symbols)
                self._load_symbols()
                new_count = len(self.symbols)
                
                if new_count != old_count:
                    logger.info(f"Symbols reloaded: {old_count} -> {new_count} symbols")
                    return True
                elif mtime != self._symbols_file_mtime:
                    logger.info("Symbols file changed but count unchanged")
                    return True
        except Exception as e:
            logger.error(f"Error checking symbols file: {e}")
        
        return False
    
    def get_symbol_info(self, symbol: str) -> Optional[SymbolInfo]:
        """Get symbol info by symbol name"""
        return self.symbols.get(symbol.upper())
    
    def update_symbol_supply(
        self,
        symbol: str,
        circulating_supply: Optional[float],
        total_supply: Optional[float],
        max_supply: Optional[float],
        volume_24h_usd: Optional[float],
        fetched_at_ms: int
    ):
        """Update supply data for a symbol"""
        if symbol in self.symbols:
            self.symbols[symbol].update_supply(
                circulating_supply=circulating_supply,
                total_supply=total_supply,
                max_supply=max_supply,
                volume_24h_usd=volume_24h_usd,
                fetched_at_ms=fetched_at_ms
            )
    
    def update_symbol_marketcap(self, symbol: str, bybit_price: float):
        """Update marketcap/FDV for a symbol using Bybit price"""
        if symbol in self.symbols:
            self.symbols[symbol].update_marketcap(bybit_price)


def load_config(config_path: Optional[str] = None) -> Config:
    """Load configuration from file
    
    Args:
        config_path: Path to config file (default: config.yaml in project root)
        
    Returns:
        Config object
    """
    return Config(config_path)


class ConfigManager:
    """Config manager with hot reload support"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self._config: Optional[Config] = None
        self._last_load_time: float = 0
    
    def load(self) -> Config:
        """Load or reload config"""
        self._config = Config(self.config_path)
        self._last_load_time = datetime.now().timestamp()
        return self._config
    
    def get(self) -> Config:
        """Get current config"""
        if self._config is None:
            return self.load()
        return self._config
    
    def reload_if_changed(self) -> bool:
        """Reload config if file changed"""
        if self._config is None:
            self.load()
            return True
        
        try:
            config_path = Path(self.config_path)
            if config_path.exists():
                mtime = config_path.stat().st_mtime
                if mtime > self._last_load_time:
                    self.load()
                    return True
        except Exception as e:
            logger.debug(f"Error checking config file: {e}")
        
        return False
