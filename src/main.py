"""
Bybit Trading Bot - Main Orchestrator
Collects market data, detects scenarios, generates signals, trains ML models

FIXES:
- Correct FeatureCalculator.calculate() signature usage
- Use set_btc_klines() for BTC correlation
- Create FundamentalsData object for calculate()
- Use get_ticker() for BTC data
"""
import logging
import time
import threading
import signal
import sys
import os
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Set, Any, Tuple
from dataclasses import dataclass, field
from pathlib import Path
import traceback
import numpy as np

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import ConfigManager, Config, SymbolInfo
from src.database import Database, Episode, TradingSignal
from src.bybit_api import BybitAPI, MarketData, Kline
from src.market_data_api import MarketDataAPI, SupplyData
from src.features import FeatureCalculator, FeatureSet, FundamentalsData
from src.scenarios import ScenarioDetector, Scenario, Side, SignalCandidate
from src.ml_model import ModelManager, MLPrediction
from src.labeler import Labeler, LabelingConfig, SignalTracker
from src.telegram_output import (
    TelegramSender, TelegramConfig, 
    SnapshotMessage, TradingSignalMessage
)

logger = logging.getLogger(__name__)


@dataclass
class SignalCooldown:
    """Track signal and snapshot cooldowns per symbol"""
    last_signal_time: Dict[str, float] = field(default_factory=dict)
    last_snapshot_time: Dict[str, float] = field(default_factory=dict)
    cooldown_seconds: int = 1800  # 30 minutes for signals
    snapshot_cooldown_seconds: int = 300  # 5 minutes for snapshots
    
    def can_signal(self, symbol: str) -> bool:
        """Check if we can send a signal for this symbol"""
        if symbol not in self.last_signal_time:
            return True
        elapsed = time.time() - self.last_signal_time[symbol]
        return elapsed >= self.cooldown_seconds
    
    def record_signal(self, symbol: str):
        """Record that we sent a signal"""
        self.last_signal_time[symbol] = time.time()
    
    def can_snapshot(self, symbol: str) -> bool:
        """Check if we can send a snapshot for this symbol"""
        if symbol not in self.last_snapshot_time:
            return True
        elapsed = time.time() - self.last_snapshot_time[symbol]
        return elapsed >= self.snapshot_cooldown_seconds
    
    def record_snapshot(self, symbol: str):
        """Record that we sent a snapshot"""
        self.last_snapshot_time[symbol] = time.time()
    
    def time_until_can_signal(self, symbol: str) -> int:
        """Returns seconds until we can signal again"""
        if symbol not in self.last_signal_time:
            return 0
        elapsed = time.time() - self.last_signal_time[symbol]
        remaining = self.cooldown_seconds - elapsed
        return max(0, int(remaining))


@dataclass
class BotStats:
    """Runtime statistics"""
    start_time: float = 0
    cycles_completed: int = 0
    symbols_processed: int = 0
    episodes_created: int = 0
    signals_sent: int = 0
    snapshots_sent: int = 0
    ml_predictions: int = 0
    errors: int = 0
    last_cycle_duration: float = 0
    last_train_time: float = 0
    last_successful_train_time: float = 0  # Last SUCCESSFUL training
    training_failures: int = 0  # Count of failed training attempts
    supply_fetches: int = 0
    supply_fetch_errors: int = 0
    
    def to_dict(self) -> Dict:
        uptime = time.time() - self.start_time if self.start_time else 0
        return {
            'uptime_hours': uptime / 3600,
            'cycles': self.cycles_completed,
            'symbols': self.symbols_processed,
            'episodes': self.episodes_created,
            'signals': self.signals_sent,
            'snapshots': self.snapshots_sent,
            'ml_predictions': self.ml_predictions,
            'errors': self.errors,
            'last_cycle_sec': self.last_cycle_duration,
            'supply_fetches': self.supply_fetches,
            'supply_fetch_errors': self.supply_fetch_errors
        }


class TradingBot:
    """
    Main trading bot orchestrator
    
    Main loop:
    1. Fetch market data for all symbols
    2. Fetch supply data (CoinGecko/CMC) - only for symbols needing refresh
    3. Calculate marketcap/FDV using Bybit prices
    4. Calculate features
    5. Detect scenarios
    6. Get ML predictions
    7. Check cooldowns, send signals
    8. Create episodes
    9. Background: label episodes, train models
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.cfg_manager = ConfigManager(config_path)
        self.cfg: Config = self.cfg_manager.load()
        
        # Components
        self.db: Optional[Database] = None
        self.bybit: Optional[BybitAPI] = None
        self.market_data_api: Optional[MarketDataAPI] = None
        self.feature_calc: Optional[FeatureCalculator] = None
        self.scenario_detector: Optional[ScenarioDetector] = None
        self.model_manager: Optional[ModelManager] = None
        self.labeler: Optional[Labeler] = None
        self.signal_tracker: Optional[SignalTracker] = None
        self.telegram: Optional[TelegramSender] = None
        
        # State
        self.cooldown = SignalCooldown(
            cooldown_seconds=self.cfg.general.signal_cooldown_seconds,
            snapshot_cooldown_seconds=self.cfg.general.snapshot_cooldown_seconds
        )
        self.stats = BotStats()
        self._running = False
        self._stop_event = threading.Event()
        
        # Cache
        self._klines_cache: Dict[str, List[Kline]] = {}
        self._market_data_cache: Dict[str, MarketData] = {}
        self._btc_klines: Optional[List[Kline]] = None
        self._btc_market_data: Optional[MarketData] = None
        
        # Locks
        self._cache_lock = threading.Lock()
        
    def initialize(self):
        """Initialize all components"""
        logger.info("Initializing trading bot...")
        
        # Database
        db_path = self.cfg.project_root / self.cfg.database.path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = Database(str(db_path))
        self.db.init_tables()
        logger.info(f"Database initialized: {db_path}")
        
        # Bybit API
        self.bybit = BybitAPI(self.cfg)
        logger.info("Bybit API initialized")
        
        # Market Data API (CoinMarketCap only)
        self.market_data_api = MarketDataAPI(
            cmc_api_keys=self.cfg.coinmarketcap.api_keys,
            calls_per_minute=self.cfg.coinmarketcap.calls_per_minute_per_key,
            timeout=self.cfg.coinmarketcap.timeout_seconds
        )
        logger.info(f"Market Data API initialized: CMC keys={len(self.cfg.coinmarketcap.api_keys)}")
        
        # Load cached supply data from database
        self._load_cached_supply_data()
        
        # Feature calculator
        self.feature_calc = FeatureCalculator()
        
        # Scenario detector
        self.scenario_detector = ScenarioDetector(
            min_score=self.cfg.signals.score_threshold
        )
        
        # ML Model Manager
        models_dir = self.cfg.project_root / self.cfg.ml.models_dir
        models_dir.mkdir(parents=True, exist_ok=True)
        self.model_manager = ModelManager(
            models_dir=str(models_dir),
            horizons=self.cfg.ml.horizons_minutes,
            min_samples=self.cfg.ml.min_samples_for_training,
            config=self.cfg
        )
        self.model_manager.load_models()
        logger.info(f"Model manager initialized, models_dir={models_dir}")
        
        # Initialize last_successful_train_time from model version
        self._init_train_time_from_model_version()
        
        # Labeler
        label_config = LabelingConfig(
            horizons_minutes=self.cfg.ml.horizons_minutes,
            batch_size=50,
            max_ttl_hours=168  # 7 days to support 5-day horizon
        )
        self.labeler = Labeler(self.db, self.bybit, label_config)
        self.signal_tracker = SignalTracker(
            self.db, 
            self.bybit, 
            on_signal_closed=self._on_signal_closed
        )
        
        # Daily stats tracking
        self._last_daily_stats_date: Optional[str] = None
        
        # Telegram
        tg_config = TelegramConfig(
            snapshots_enabled=self.cfg.telegram.snapshots.enabled,
            snapshots_bot_token=self.cfg.telegram.snapshots.bot_token,
            snapshots_chat_id=self.cfg.telegram.snapshots.chat_id,
            snapshots_thread_id=self.cfg.telegram.snapshots.message_thread_id,
            trading_enabled=self.cfg.telegram.trading.enabled,
            trading_bot_token=self.cfg.telegram.trading.bot_token,
            trading_chat_id=self.cfg.telegram.trading.chat_id,
            trading_thread_id=self.cfg.telegram.trading.message_thread_id,
            max_messages_per_minute=self.cfg.telegram.max_messages_per_minute
        )
        self.telegram = TelegramSender(tg_config)
        logger.info("Telegram sender initialized")
        
        # Stats
        self.stats.start_time = time.time()
        
        logger.info("Bot initialization complete")
        
    def _load_cached_supply_data(self):
        """Load cached supply data from database"""
        try:
            all_supply = self.db.get_all_supply_data()
            if all_supply:
                supply_list = []
                for data in all_supply:
                    supply_list.append(SupplyData(
                        symbol=data.symbol,
                        circulating_supply=data.circulating_supply,
                        total_supply=data.total_supply,
                        max_supply=data.max_supply,
                        volume_24h_usd=data.volume_24h_usd,
                        source=data.source,
                        fetched_at_ms=data.fetched_at_ms
                    ))
                self.market_data_api.preload_cache(supply_list)
                logger.info(f"Preloaded {len(supply_list)} supply data entries from database")
        except Exception as e:
            logger.warning(f"Error loading cached supply data: {e}")
    
    def _init_train_time_from_model_version(self):
        """Initialize last_successful_train_time from model version if models exist"""
        try:
            version = self.model_manager.version
            if version and version != "none":
                # Version format: YYYYMMDD_HHMMSS (e.g., 20260130_151615)
                try:
                    dt = datetime.strptime(version, "%Y%m%d_%H%M%S")
                    # Treat as UTC time
                    dt = dt.replace(tzinfo=timezone.utc)
                    # Convert to timestamp
                    self.stats.last_successful_train_time = dt.timestamp()
                    
                    # Calculate hours since last training
                    hours_ago = (time.time() - self.stats.last_successful_train_time) / 3600
                    logger.info(f"Model version {version}, trained {hours_ago:.1f}h ago")
                    
                    if hours_ago < self.cfg.ml.retrain_interval_hours:
                        logger.info(f"Next training in {self.cfg.ml.retrain_interval_hours - hours_ago:.1f}h (skipping immediate training)")
                    else:
                        logger.info(f"Model is {hours_ago:.1f}h old, will train soon")
                except ValueError as e:
                    logger.warning(f"Could not parse model version {version}: {e}")
        except Exception as e:
            logger.debug(f"Could not get model version: {e}")
        
    def run(self):
        """Main run loop"""
        self._running = True
        
        # Start WebSocket for real-time data (liquidations, etc.)
        symbol_names = list(self.cfg.symbols.keys())
        try:
            self.bybit.start_websocket(symbol_names)
            logger.info("WebSocket started for real-time data")
        except Exception as e:
            logger.warning(f"Failed to start WebSocket (liquidations will be unavailable): {e}")
        
        # Start background threads
        train_thread = threading.Thread(target=self._training_loop, daemon=True)
        train_thread.start()
        
        label_thread = threading.Thread(target=self._labeling_loop, daemon=True)
        label_thread.start()
        
        signal_track_thread = threading.Thread(target=self._signal_tracking_loop, daemon=True)
        signal_track_thread.start()
        
        logger.info("Background threads started")
        logger.info(f"Starting main loop, cycle interval: {self.cfg.general.tick_interval_seconds}s")
        
        while self._running and not self._stop_event.is_set():
            cycle_start = time.time()
            
            try:
                self._run_cycle()
                self.stats.cycles_completed += 1
                
            except Exception as e:
                logger.error(f"Error in main cycle: {e}")
                logger.debug(traceback.format_exc())
                self.stats.errors += 1
            
            self.stats.last_cycle_duration = time.time() - cycle_start
            
            # Check for config hot-reload
            self._check_config_reload()
            
            # Sleep until next cycle
            elapsed = time.time() - cycle_start
            sleep_time = max(0, self.cfg.general.tick_interval_seconds - elapsed)
            
            if sleep_time > 0:
                self._stop_event.wait(sleep_time)
        
        logger.info("Main loop stopped")
        self._cleanup()
    
    def _run_cycle(self):
        """Run one processing cycle"""
        # Check if symbols file changed and reload
        if self.cfg.check_and_reload_symbols():
            logger.info("Symbols file changed, updating subscriptions...")
            # Get new symbols list
            new_symbols = [s.bybit_symbol for s in self.cfg.symbols.values()]
            # Restart WebSocket with new symbols
            try:
                self.bybit.stop_websocket()
                self.bybit.start_websocket(new_symbols)
                logger.info(f"WebSocket restarted with {len(new_symbols)} symbols")
            except Exception as e:
                logger.error(f"Error restarting WebSocket: {e}")
        
        symbols = list(self.cfg.symbols.values())
        if not symbols:
            logger.warning("No symbols configured")
            return
        
        logger.debug(f"Processing {len(symbols)} symbols...")
        
        # 1. Fetch BTC data for context
        self._fetch_btc_context()
        
        # 2. Fetch market data for all symbols
        self._fetch_all_market_data(symbols)
        
        # 3. Fetch supply data for symbols that need refresh
        self._fetch_supply_data(symbols)
        
        # 4. Process each symbol
        for symbol_info in symbols:
            try:
                self._process_symbol(symbol_info)
            except Exception as e:
                logger.error(f"Error processing {symbol_info.bybit_symbol}: {e}")
                logger.debug(traceback.format_exc())
                self.stats.errors += 1
        
        self.stats.symbols_processed += len(symbols)
        
        # 5. Log cycle stats periodically
        if self.stats.cycles_completed % 20 == 0:
            logger.info(f"Stats: {self.stats.to_dict()}")
    
    def _fetch_btc_context(self):
        """Fetch BTC market data for correlation context"""
        try:
            # Get BTC ticker using get_ticker() method
            btc_data = self.bybit.get_ticker("BTCUSDT")
            if btc_data:
                self._btc_market_data = btc_data
            
            # Get BTC klines
            btc_klines = self.bybit.get_kline(
                symbol="BTCUSDT",
                interval="5",
                limit=300
            )
            if btc_klines:
                self._btc_klines = btc_klines
                # Set BTC klines in feature calculator for correlation
                self.feature_calc.set_btc_klines(btc_klines)
                
        except Exception as e:
            logger.warning(f"Error fetching BTC context: {e}")
    
    def _fetch_all_market_data(self, symbols: List[SymbolInfo]):
        """Fetch market data for all symbols"""
        symbol_names = [s.bybit_symbol for s in symbols]
        
        try:
            # Batch fetch tickers
            market_data = self.bybit.fetch_all_market_data(symbol_names)
            
            with self._cache_lock:
                self._market_data_cache.update(market_data)
            
            logger.debug(f"Fetched market data for {len(market_data)} symbols")
            
        except Exception as e:
            logger.error(f"Error fetching market data: {e}")
    
    def _fetch_supply_data(self, symbols: List[SymbolInfo]):
        """Fetch supply data for symbols that need refresh"""
        refresh_interval = self.cfg.general.supply_refresh_interval_hours
        
        # Filter symbols that need refresh
        symbols_to_refresh = []
        for symbol_info in symbols:
            if symbol_info.needs_supply_refresh(refresh_interval):
                symbols_to_refresh.append(symbol_info)
        
        if not symbols_to_refresh:
            return
        
        logger.info(f"Fetching supply data for {len(symbols_to_refresh)} symbols")
        
        for symbol_info in symbols_to_refresh:
            try:
                supply_data = self.market_data_api.get_supply_data(
                    symbol=symbol_info.bybit_symbol,
                    contract_address=symbol_info.contract_address,
                    cmc_slug=symbol_info.cmc_slug
                )
                
                if supply_data and supply_data.is_valid:
                    # Update symbol info
                    symbol_info.update_supply(
                        circulating_supply=supply_data.circulating_supply,
                        total_supply=supply_data.total_supply,
                        max_supply=supply_data.max_supply,
                        volume_24h_usd=supply_data.volume_24h_usd,
                        fetched_at_ms=supply_data.fetched_at_ms
                    )
                    
                    # Save to database
                    from src.database import SupplyData as DBSupplyData
                    db_supply = DBSupplyData(
                        symbol=symbol_info.bybit_symbol,
                        circulating_supply=supply_data.circulating_supply,
                        total_supply=supply_data.total_supply,
                        max_supply=supply_data.max_supply,
                        volume_24h_usd=supply_data.volume_24h_usd,
                        source=supply_data.source,
                        fetched_at_ms=supply_data.fetched_at_ms
                    )
                    self.db.insert_supply_data(db_supply)
                    
                    self.stats.supply_fetches += 1
                    logger.debug(f"Updated supply for {symbol_info.bybit_symbol}")
                else:
                    self.stats.supply_fetch_errors += 1
                    contract = symbol_info.contract_address
                    if contract:
                        logger.debug(f"No supply data for {symbol_info.bybit_symbol} (contract: {contract[:20]}...)")
                    else:
                        logger.debug(f"No supply data for {symbol_info.bybit_symbol} (no contract)")
                    
            except Exception as e:
                logger.warning(f"Error fetching supply for {symbol_info.bybit_symbol}: {e}")
                self.stats.supply_fetch_errors += 1
    
    def _process_symbol(self, symbol_info: SymbolInfo):
        """Process a single symbol"""
        symbol = symbol_info.bybit_symbol
        
        # Get market data from cache
        with self._cache_lock:
            market_data = self._market_data_cache.get(symbol)
        
        if not market_data:
            logger.debug(f"No market data for {symbol}")
            return
        
        # Update marketcap using Bybit price
        if market_data.last_price > 0:
            symbol_info.update_marketcap(market_data.last_price)
        
        # Get klines
        klines = self._get_klines(symbol)
        
        if not klines or len(klines) < 20:
            logger.debug(f"Insufficient klines for {symbol}")
            return
        
        # Create FundamentalsData for feature calculation
        fundamentals = FundamentalsData(
            symbol=symbol,
            market_cap_usd=symbol_info.market_cap_usd,
            fdv_usd=symbol_info.fdv_usd,
            circulating_supply=symbol_info.circulating_supply,
            total_supply=symbol_info.total_supply,
            max_supply=symbol_info.max_supply,
            volume_24h_usd=symbol_info.volume_24h_usd
        )
        
        # Get orderbook for features (optional)
        orderbook = None
        try:
            orderbook = self.bybit.get_orderbook(symbol)
        except Exception:
            pass  # Orderbook is optional
        
        # Get OI history for accurate OI change calculations
        oi_history = None
        try:
            # Get 15 records (covers ~75 minutes at 5min intervals)
            # This gives us enough data for 5m, 15m, and 60m OI changes
            oi_history = self.bybit.get_open_interest_history(symbol, interval='5min', limit=15)
        except Exception as e:
            logger.debug(f"Could not get OI history for {symbol}: {e}")
        
        # Calculate features with correct signature
        features = self.feature_calc.calculate(
            symbol=symbol,
            market_data=market_data,
            klines=klines,
            fundamentals=fundamentals,
            orderbook=orderbook,
            oi_history=oi_history
        )
        
        if not features:
            return
        
        # Detect scenarios
        candidates = self.scenario_detector.detect(features)
        
        if not candidates:
            return
        
        # Get best scenario (returns ScenarioScore)
        best_scenario = self.scenario_detector.get_best_scenario(candidates)
        
        if not best_scenario or best_scenario.score < self.cfg.signals.score_threshold:
            return
        
        # Create SignalCandidate from ScenarioScore
        candidate = self.scenario_detector.create_signal_candidate(features, best_scenario)
        
        # Check cooldown
        if not self.cooldown.can_signal(symbol):
            remaining = self.cooldown.time_until_can_signal(symbol)
            logger.debug(f"{symbol}: On cooldown for {remaining}s")
            return
        
        # Get ML prediction
        ml_prediction = None
        if self.model_manager and self.cfg.ml.enabled:
            try:
                ml_prediction = self.model_manager.predict(features)
                if ml_prediction:
                    self.stats.ml_predictions += 1
            except Exception as e:
                logger.warning(f"ML prediction error for {symbol}: {e}")
        
        # Send snapshot to Telegram (with cooldown)
        if self.cooldown.can_snapshot(symbol):
            self._send_snapshot(symbol, features, candidate)
            self.cooldown.record_snapshot(symbol)
        
        # Send trading signal if ML prediction available
        if ml_prediction:
            # Log detailed prediction info for debugging
            logger.debug(
                f"{symbol}: ML prediction - side={ml_prediction.predicted_side}, "
                f"conf={ml_prediction.confidence:.3f}, mfe={ml_prediction.predicted_mfe:.1f}%, "
                f"mae={ml_prediction.predicted_mae:.1f}%, long_p={ml_prediction.long_probability:.3f}, "
                f"short_p={ml_prediction.short_probability:.3f}"
            )
            
            # Check if prediction is directional (not neutral)
            if ml_prediction.predicted_side != "neutral":
                # Check confidence threshold
                if ml_prediction.confidence >= self.cfg.ml.prediction_threshold_medium:
                    self._send_trading_signal(symbol, features, candidate, ml_prediction)
                    self.cooldown.record_signal(symbol)
                else:
                    logger.debug(
                        f"{symbol}: Directional but low confidence "
                        f"{ml_prediction.confidence:.3f} < {self.cfg.ml.prediction_threshold_medium}"
                    )
            else:
                # Neutral prediction - but check if profit potential is very high
                # This catches cases where classifier is uncertain but regression predicts big move
                if ml_prediction.predicted_mfe >= 15.0 and ml_prediction.confidence >= 0.3:
                    logger.info(
                        f"{symbol}: High MFE neutral - forcing signal evaluation "
                        f"(mfe={ml_prediction.predicted_mfe:.1f}%, conf={ml_prediction.confidence:.3f})"
                    )
                    # Force directional based on profit potential
                    if ml_prediction.long_probability > ml_prediction.short_probability:
                        ml_prediction.predicted_side = "long"
                    else:
                        ml_prediction.predicted_side = "short"
                    self._send_trading_signal(symbol, features, candidate, ml_prediction)
                    self.cooldown.record_signal(symbol)
        
        # Create episode
        self._create_episode(symbol, features, candidate, ml_prediction)
    
    def _get_klines(self, symbol: str) -> List[Kline]:
        """Get klines for a symbol with time-based caching (5 minute TTL)"""
        cache_key = symbol
        now = time.time()
        cache_ttl = 300  # 5 minutes TTL for klines cache
        
        # Check cache with TTL
        with self._cache_lock:
            if cache_key in self._klines_cache:
                cached_data, cached_time = self._klines_cache[cache_key]
                if now - cached_time < cache_ttl and cached_data:
                    return cached_data
        
        # Fetch fresh data from Bybit
        try:
            klines = self.bybit.get_kline(
                symbol=symbol,
                interval="5",
                limit=300
            )
            
            if klines:
                with self._cache_lock:
                    self._klines_cache[cache_key] = (klines, now)
                return klines
                
        except Exception as e:
            logger.warning(f"Error fetching klines for {symbol}: {e}")
        
        return []
    
    def _send_snapshot(self, symbol: str, features: FeatureSet, 
                       candidate: SignalCandidate):
        """Send snapshot to Telegram"""
        try:
            data = SnapshotMessage.from_features(
                symbol=symbol,
                features=features,
                scenario=candidate.scenario.value,
                side=candidate.side.value,
                score=candidate.score
            )
            
            if self.telegram.send_snapshot(data):
                self.stats.snapshots_sent += 1
                
        except Exception as e:
            logger.error(f"Error sending snapshot: {e}")
    
    def _send_trading_signal(self, symbol: str, features: FeatureSet,
                             candidate: SignalCandidate, prediction: MLPrediction):
        """Send trading signal to Telegram with quality filters"""
        try:
            entry_price = features.price
            
            # ========== ИСПОЛЬЗУЕМ НАПРАВЛЕНИЕ ИЗ ML МОДЕЛИ ==========
            # Модель сама определяет лучшую сторону на основе данных
            
            if prediction.predicted_side == "neutral":
                logger.debug(f"{symbol}: Signal rejected - ML predicted neutral (no clear direction)")
                return
            
            # Определяем сторону из ML предсказания
            side = prediction.predicted_side  # "long" или "short"
            
            # Используем ML предсказания для TP/SL
            tp_pct = prediction.predicted_mfe if prediction.predicted_mfe > 0 else candidate.suggested_tp_pct
            sl_pct = prediction.predicted_mae if prediction.predicted_mae > 0 else candidate.suggested_sl_pct
            
            # ========== ФИЛЬТРЫ КАЧЕСТВА ==========
            
            # 1. Минимальный TP
            if tp_pct < self.cfg.ml.min_tp_pct:
                logger.debug(f"{symbol}: Signal rejected - TP {tp_pct:.1f}% < min {self.cfg.ml.min_tp_pct}%")
                return
            
            # 2. Максимальный SL
            if sl_pct > self.cfg.ml.max_sl_pct:
                logger.debug(f"{symbol}: Signal rejected - SL {sl_pct:.1f}% > max {self.cfg.ml.max_sl_pct}%")
                return
            
            # 3. Минимальный Risk/Reward
            if sl_pct > 0:
                risk_reward = tp_pct / sl_pct
            else:
                risk_reward = 0
            
            if risk_reward < self.cfg.ml.min_risk_reward:
                logger.debug(f"{symbol}: Signal rejected - R/R {risk_reward:.2f} < min {self.cfg.ml.min_risk_reward}")
                return
            
            # ========== РАСЧЕТ ЦЕН ==========
            
            if side == "long":
                tp_price = entry_price * (1 + tp_pct / 100)
                sl_price = entry_price * (1 - sl_pct / 100)
            else:  # short
                tp_price = entry_price * (1 - tp_pct / 100)
                sl_price = entry_price * (1 + sl_pct / 100)
            
            # ========== ПОЛУЧЕНИЕ СТАТИСТИКИ ПО МОНЕТЕ ==========
            symbol_stats = None
            try:
                symbol_stats = self.db.get_symbol_stats(symbol)
                logger.debug(f"{symbol}: Symbol stats retrieved: total={symbol_stats.get('total_signals', 0)}, tp={symbol_stats.get('tp_count', 0)}, sl={symbol_stats.get('sl_count', 0)}")
            except Exception as e:
                logger.warning(f"Error getting symbol stats for {symbol}: {e}")
                symbol_stats = {}  # Empty dict instead of None
            
            data = TradingSignalMessage(
                symbol=symbol,
                side=side,  # Используем side из ML модели
                entry_price=entry_price,
                take_profit=tp_price,
                stop_loss=sl_price,
                tp_pct=tp_pct,
                sl_pct=sl_pct,
                risk_reward=risk_reward,
                confidence=prediction.confidence,
                horizon_minutes=candidate.suggested_horizon_minutes,
                predicted_mfe=prediction.predicted_mfe,
                predicted_mae=prediction.predicted_mae,
                scenario=candidate.scenario.value  # Сценарий остаётся для информации
            )
            
            side_emoji = "🟢" if side == "long" else "🔴"
            logger.info(f"{side_emoji} SIGNAL {symbol} {side.upper()}: TP={tp_pct:.1f}% SL={sl_pct:.1f}% R/R={risk_reward:.2f} conf={prediction.confidence:.2f}")
            
            # Отправляем сигнал в Telegram с статистикой по монете
            success, message_id = self.telegram.send_trading_signal(data, symbol_stats)
            
            if success:
                self.stats.signals_sent += 1
                
                # Save signal to database
                signal = TradingSignal(
                    symbol=symbol,
                    timestamp_ms=features.timestamp_ms,
                    side=side,  # Используем side из ML модели
                    entry_price=entry_price,
                    take_profit=tp_price,
                    stop_loss=sl_price,
                    predicted_mfe=prediction.predicted_mfe,
                    predicted_mae=prediction.predicted_mae,
                    confidence=prediction.confidence,
                    horizon_minutes=candidate.suggested_horizon_minutes,
                    scenario=candidate.scenario.value,
                    telegram_message_id=message_id
                )
                signal_id = self.db.insert_signal(signal)
                
                # Update signal with message_id if it was returned
                if message_id and signal_id:
                    self.db.update_signal_message_id(signal_id, message_id)
                
        except Exception as e:
            logger.error(f"Error sending trading signal: {e}")
            logger.debug(traceback.format_exc())
    
    def _create_episode(self, symbol: str, features: FeatureSet,
                        candidate: SignalCandidate, prediction: Optional[MLPrediction]):
        """Create episode for progressive labeling"""
        try:
            episode = Episode(
                symbol=symbol,
                timestamp_ms=features.timestamp_ms,
                scenario=candidate.scenario.value,
                side=candidate.side.value,
                entry_price=features.price,
                
                # Price changes
                price_change_5m=features.price_change_5m,
                price_change_15m=features.price_change_15m,
                price_change_60m=features.price_change_60m,
                price_change_120m=features.price_change_120m,
                price_change_240m=features.price_change_240m,
                price_change_480m=features.price_change_480m,
                price_change_1440m=features.price_change_1440m,
                
                # Volume
                volume_24h_usd=features.volume_24h_usd,
                volume_24h_normalized=features.volume_24h_normalized,
                volume_spike_5m=features.volume_spike_5m,
                volume_spike_15m=features.volume_spike_15m,
                volume_spike_240m=features.volume_spike_240m,
                
                # Open Interest
                oi_usd=features.oi_usd,
                oi_normalized=features.oi_normalized,
                oi_change_5m=features.oi_change_5m,
                oi_change_15m=features.oi_change_15m,
                oi_change_60m=features.oi_change_60m,
                
                # Funding
                funding_rate=features.funding_rate,
                funding_rate_pct=features.funding_rate_pct,
                
                # CVD
                cvd_5m=features.cvd_5m,
                cvd_60m=features.cvd_60m,
                cvd_slope_30m=features.cvd_slope_30m,
                cvd_slope_60m=features.cvd_slope_60m,
                
                # Orderbook
                bid_depth_usd=features.bid_depth_usd,
                ask_depth_usd=features.ask_depth_usd,
                bid_depth_normalized=features.bid_depth_normalized,
                ask_depth_normalized=features.ask_depth_normalized,
                spread_pct=features.spread_pct,
                imbalance=features.imbalance,
                
                # Liquidations
                liquidations_long_15m=features.liquidations_long_15m,
                liquidations_short_15m=features.liquidations_short_15m,
                liq_normalized_long=features.liq_normalized_long,
                liq_normalized_short=features.liq_normalized_short,
                
                # Buy/Sell
                buy_sell_ratio=features.buy_sell_ratio,
                
                # Trends
                htf_trend=features.htf_trend,
                market_regime=features.market_regime,
                
                # BTC
                btc_corr_15m=features.btc_corr_15m,
                btc_price_change_15m=features.btc_price_change_15m,
                
                # Advanced metrics
                atr_15m=features.atr_15m,
                sigma_15m=features.sigma_15m,
                poc_location=features.poc_location,
                absorption_score=features.absorption_score,
                volume_rate=features.volume_rate,
                delta_funding_1h=features.delta_funding_1h,
                
                # Score
                score=candidate.score,
                
                # ML
                predicted_mfe=prediction.predicted_mfe if prediction else None,
                predicted_mae=prediction.predicted_mae if prediction else None,
                predicted_confidence=prediction.confidence if prediction else None,
                
                # Fundamentals
                market_cap_usd=features.market_cap_usd,
                fdv_usd=features.fdv_usd
            )
            
            self.db.insert_episode(episode)
            self.stats.episodes_created += 1
            
        except Exception as e:
            logger.error(f"Error creating episode: {e}")
    
    def _training_loop(self):
        """Background thread for model training"""
        logger.info("Training loop started")
        
        while self._running and not self._stop_event.is_set():
            try:
                now = time.time()
                
                # Determine when to train:
                # 1. Regular interval (6 hours) from last SUCCESSFUL train
                # 2. Retry after 30 minutes if last training failed
                
                should_train = False
                
                if self.stats.last_successful_train_time == 0:
                    # Never trained successfully - try to train
                    should_train = True
                else:
                    hours_since_success = (now - self.stats.last_successful_train_time) / 3600
                    if hours_since_success >= self.cfg.ml.retrain_interval_hours:
                        should_train = True
                
                # Check for retry (30 min after failed attempt)
                if self.stats.training_failures > 0 and self.stats.last_train_time > 0:
                    minutes_since_attempt = (now - self.stats.last_train_time) / 60
                    if minutes_since_attempt >= 30:
                        should_train = True
                        logger.info(f"Retrying training after {self.stats.training_failures} failures...")
                
                if should_train:
                    success = self._train_models()
                    self.stats.last_train_time = now
                    
                    if success:
                        self.stats.last_successful_train_time = now
                        self.stats.training_failures = 0
                    else:
                        self.stats.training_failures += 1
                        logger.warning(f"Training attempt #{self.stats.training_failures} failed, will retry in 30 min")
                    
            except Exception as e:
                logger.error(f"Error in training loop: {e}")
                self.stats.training_failures += 1
            
            # Sleep for 5 minutes (check more frequently for retries)
            self._stop_event.wait(300)
        
        logger.info("Training loop stopped")
    
    def _train_models(self) -> bool:
        """
        Train ML models on labeled data with bidirectional MFE/MAE
        Returns True if at least one model trained successfully
        """
        logger.info("Starting model training...")
        
        any_success = False
        
        for horizon in self.cfg.ml.horizons_minutes:
            try:
                # Get training data from database (0 = no limit, use all data)
                training_data = self.db.get_training_data(
                    horizon, 
                    limit=self.cfg.ml.max_training_samples
                )
                
                if not training_data or len(training_data) < self.cfg.ml.min_samples_for_training:
                    logger.info(f"Horizon {horizon}m: not enough data ({len(training_data or [])} samples)")
                    continue
                
                # Prepare features and labels
                features = []
                mfe_labels = []
                mae_labels = []
                barrier_labels = []
                
                # Keys for bidirectional MFE/MAE
                mfe_long_key = f'mfe_long_{horizon}m'
                mae_long_key = f'mae_long_{horizon}m'
                mfe_short_key = f'mfe_short_{horizon}m'
                mae_short_key = f'mae_short_{horizon}m'
                # Legacy keys as fallback
                mfe_key = f'mfe_{horizon}m'
                mae_key = f'mae_{horizon}m'
                label_key = f'label_{horizon}m'
                
                for row in training_data:
                    feature_vector = self._row_to_features(row)
                    if feature_vector is not None:
                        features.append(feature_vector)
                        
                        # Get label
                        label = row.get(label_key, 'neutral')
                        
                        # Use bidirectional MFE/MAE based on label direction
                        # This way the model learns the ACTUAL outcome for each direction
                        mfe_long = row.get(mfe_long_key)
                        mae_long = row.get(mae_long_key)
                        mfe_short = row.get(mfe_short_key)
                        mae_short = row.get(mae_short_key)
                        
                        # Select MFE/MAE based on which direction was better
                        if label == 'long' and mfe_long is not None:
                            mfe_val = mfe_long
                            mae_val = mae_long
                        elif label == 'short' and mfe_short is not None:
                            mfe_val = mfe_short
                            mae_val = mae_short
                        else:
                            # Fallback to legacy or use max of both sides
                            mfe_val = row.get(mfe_key)
                            mae_val = row.get(mae_key)
                            if mfe_val is None and mfe_long is not None:
                                mfe_val = max(mfe_long or 0, mfe_short or 0)
                                mae_val = min(mae_long or 0, mae_short or 0)
                        
                        mfe_labels.append(float(mfe_val or 0))
                        mae_labels.append(float(mae_val or 0))
                        
                        # Convert label to numeric
                        if label == 'win' or label == 'long':
                            barrier_labels.append(1)
                        elif label == 'loss' or label == 'short':
                            barrier_labels.append(-1)
                        else:
                            barrier_labels.append(0)
                
                if len(features) < self.cfg.ml.min_samples_for_training:
                    logger.info(f"Horizon {horizon}m: not enough valid features ({len(features)})")
                    continue
                
                # Train models - convert to numpy arrays
                import numpy as np
                X = np.array(features)
                y_mfe = np.array(mfe_labels)
                y_mae = np.array(mae_labels)
                y_barrier = np.array(barrier_labels)
                
                result = self.model_manager.train(
                    horizon=horizon,
                    X=X,
                    y_mfe=y_mfe,
                    y_mae=y_mae,
                    y_barrier=y_barrier
                )
                
                if result.success:
                    logger.info(f"✅ Trained model for horizon {horizon}m with {len(features)} samples")
                    any_success = True
                else:
                    logger.warning(f"❌ Training failed for horizon {horizon}m: {result.error}")
                
            except Exception as e:
                logger.error(f"Error training model for horizon {horizon}m: {e}")
                logger.debug(traceback.format_exc())
        
        return any_success
    
    def _row_to_features(self, row: Dict) -> Optional[List[float]]:
        """Convert database row to feature vector"""
        try:
            features = [
                row.get('price_change_5m', 0) or 0,
                row.get('price_change_15m', 0) or 0,
                row.get('price_change_60m', 0) or 0,
                row.get('price_change_120m', 0) or 0,
                row.get('price_change_240m', 0) or 0,
                row.get('price_change_480m', 0) or 0,
                row.get('price_change_1440m', 0) or 0,
                
                row.get('volume_24h_normalized', 0) or 0,
                row.get('volume_spike_5m', 1.0) or 1.0,
                row.get('volume_spike_15m', 1.0) or 1.0,
                row.get('volume_spike_240m', 1.0) or 1.0,
                
                row.get('oi_normalized', 0) or 0,
                row.get('oi_change_5m', 0) or 0,
                row.get('oi_change_15m', 0) or 0,
                row.get('oi_change_60m', 0) or 0,
                
                row.get('funding_rate_pct', 0) or 0,
                
                row.get('cvd_5m', 0) or 0,
                row.get('cvd_60m', 0) or 0,
                row.get('cvd_slope_30m', 0) or 0,
                row.get('cvd_slope_60m', 0) or 0,
                
                row.get('bid_depth_normalized', 0) or 0,
                row.get('ask_depth_normalized', 0) or 0,
                row.get('spread_pct', 0) or 0,
                row.get('imbalance', 0.5) or 0.5,
                
                row.get('liq_normalized_long', 0) or 0,
                row.get('liq_normalized_short', 0) or 0,
                
                row.get('buy_sell_ratio', 1.0) or 1.0,
                
                row.get('volatility_15m', 0) or 0,
                row.get('volatility_60m', 0) or 0,
                
                1.0 if row.get('htf_trend') == 'up' else (-1.0 if row.get('htf_trend') == 'down' else 0.0),
                1.0 if row.get('market_regime') == 'breakout' else (-1.0 if row.get('market_regime') == 'chop' else 0.0),
                
                row.get('btc_corr_15m', 0) or 0,
                row.get('btc_price_change_15m', 0) or 0,
                
                # Log market cap/fdv
                np.log10(row.get('market_cap_usd', 1) or 1 + 1),
                np.log10(row.get('fdv_usd', 1) or 1 + 1),
                
                # Advanced metrics
                row.get('atr_15m', 0) or 0,
                row.get('sigma_15m', 0) or 0,
                row.get('poc_location', 0.5) or 0.5,
                row.get('absorption_score', 0) or 0,
                row.get('volume_rate', 0) or 0,
                row.get('delta_funding_1h', 0) or 0,
            ]
            return features
        except Exception as e:
            logger.debug(f"Error converting row to features: {e}")
            return None
    
    def _labeling_loop(self):
        """Background thread for episode labeling"""
        logger.info("Labeling loop started")
        
        while self._running and not self._stop_event.is_set():
            try:
                stats = self.labeler.tick()
                
                total_labeled = sum(stats.get('labeled', {}).values())
                if total_labeled > 0:
                    logger.info(f"Labeled {total_labeled} episodes")
                    
            except Exception as e:
                logger.error(f"Error in labeling loop: {e}")
            
            # Sleep for 5 minutes
            self._stop_event.wait(300)
        
        logger.info("Labeling loop stopped")
    
    def _signal_tracking_loop(self):
        """Background thread for tracking signal outcomes and daily stats"""
        logger.info("Signal tracking loop started")
        
        while self._running and not self._stop_event.is_set():
            try:
                # Track signal outcomes
                stats = self.signal_tracker.tick()
                
                closed = stats.get('closed', 0)
                if closed > 0:
                    logger.info(f"Closed {closed} signals")
                
                # Check for daily stats (send at 23:55 UTC)
                self._check_daily_stats()
                    
            except Exception as e:
                logger.error(f"Error in signal tracking loop: {e}")
            
            # Sleep for 1 minute
            self._stop_event.wait(60)
        
        logger.info("Signal tracking loop stopped")
    
    def _on_signal_closed(self, signal, outcome: str, exit_price: float, actual_pnl: float):
        """
        Callback when a signal is closed (TP, SL, or expired)
        
        Args:
            signal: TradingSignal object
            outcome: 'tp_hit', 'sl_hit', or 'expired'
            exit_price: Price at which position was closed
            actual_pnl: Actual PnL percentage
        """
        try:
            # Prepare signal data for Telegram
            signal_data = {
                'symbol': signal.symbol,
                'side': signal.side,
                'entry_price': signal.entry_price,
                'take_profit': signal.take_profit,
                'stop_loss': signal.stop_loss,
                'horizon_minutes': signal.horizon_minutes,
                'scenario': signal.scenario,
                'confidence': signal.confidence
            }
            
            # Edit original message if message_id exists (only editing, no separate message)
            if signal.telegram_message_id:
                self.telegram.edit_signal_as_closed(
                    message_id=signal.telegram_message_id,
                    original_signal=signal_data,
                    outcome=outcome,
                    actual_pnl=actual_pnl
                )
            
            # Log the close
            outcome_emoji = "✅" if outcome == 'tp_hit' else "❌" if outcome == 'sl_hit' else "⏰"
            pnl_emoji = "🟢" if actual_pnl > 0 else "🔴"
            logger.info(
                f"{outcome_emoji} Signal closed: {signal.symbol} {signal.side.upper()} | "
                f"{pnl_emoji} PnL: {actual_pnl:+.2f}%"
            )
            
        except Exception as e:
            logger.error(f"Error in signal closed callback: {e}")
            logger.debug(traceback.format_exc())
    
    def _check_daily_stats(self):
        """Check if it's time to send daily statistics (23:55 UTC)"""
        try:
            now = datetime.now(timezone.utc)
            today = now.strftime('%Y-%m-%d')
            
            # Send daily stats at 23:55 UTC
            if now.hour == 23 and now.minute >= 55:
                # Check if we already sent today's stats
                if self._last_daily_stats_date != today:
                    self._send_daily_stats()
                    self._last_daily_stats_date = today
                    
        except Exception as e:
            logger.error(f"Error checking daily stats: {e}")
    
    def _send_daily_stats(self):
        """Send daily statistics to trading channel and pin the message"""
        try:
            # Get today's stats
            stats = self.db.get_daily_stats()
            
            # Only send if there were any signals today or all-time
            if stats.get('total_signals', 0) > 0 or stats.get('alltime_total', 0) > 0:
                success, message_id = self.telegram.send_daily_stats(stats)
                if success:
                    logger.info(f"Daily stats sent: {stats.get('date', 'unknown')}")
                    
                    # Pin the message
                    if message_id:
                        if self.telegram.pin_message(message_id):
                            logger.info("Daily stats message pinned")
                        else:
                            logger.debug("Could not pin daily stats message")
                else:
                    logger.warning("Failed to send daily stats")
            else:
                logger.info("No signals today, skipping daily stats")
                
        except Exception as e:
            logger.error(f"Error sending daily stats: {e}")
            logger.debug(traceback.format_exc())
    
    def _check_config_reload(self):
        """Check if config needs hot-reload"""
        try:
            if self.cfg_manager.reload_if_changed():
                self.cfg = self.cfg_manager.get()
                logger.info(f"Config reloaded: {len(self.cfg.symbols)} symbols")
        except Exception as e:
            logger.debug(f"Error checking config reload: {e}")
    
    def _cleanup(self):
        """Cleanup resources"""
        logger.info("Cleaning up...")
        
        if self.telegram:
            self.telegram.close()
        
        if self.bybit:
            self.bybit.close()
        
        logger.info("Cleanup complete")
    
    def stop(self):
        """Stop the bot"""
        logger.info("Stopping bot...")
        self._running = False
        self._stop_event.set()


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None):
    """Setup logging configuration"""
    level = getattr(logging, log_level.upper(), logging.INFO)
    
    handlers = [logging.StreamHandler()]
    
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
        handlers=handlers
    )
    
    # Reduce noise from external libraries
    logging.getLogger('httpx').setLevel(logging.WARNING)
    logging.getLogger('httpcore').setLevel(logging.WARNING)
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('pybit').setLevel(logging.WARNING)


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Bybit Trading Bot')
    parser.add_argument('--config', default='config.yaml', help='Config file path')
    parser.add_argument('--log-level', default='INFO', help='Log level')
    parser.add_argument('--log-file', default=None, help='Log file path')
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level, args.log_file)
    
    logger.info("=" * 60)
    logger.info("Bybit Trading Bot Starting")
    logger.info("=" * 60)
    
    # Create bot
    bot = TradingBot(config_path=args.config)
    
    # Handle signals
    def signal_handler(sig, frame):
        logger.info(f"Received signal {sig}")
        bot.stop()
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Initialize and run
    try:
        bot.initialize()
        bot.run()
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        logger.debug(traceback.format_exc())
        sys.exit(1)
    
    logger.info("Bot stopped")


if __name__ == "__main__":
    main()
