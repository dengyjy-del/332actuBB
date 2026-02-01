"""
Database module for storing episodes, signals, and supply data
"""
import sqlite3
import logging
import threading
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field, asdict
from pathlib import Path
from contextlib import contextmanager

logger = logging.getLogger(__name__)


@dataclass
class Episode:
    """Trading episode data"""
    symbol: str
    timestamp_ms: int
    scenario: str
    side: str
    entry_price: float
    
    # Price changes
    price_change_5m: float = 0.0
    price_change_15m: float = 0.0
    price_change_60m: float = 0.0
    price_change_120m: float = 0.0
    price_change_240m: float = 0.0
    price_change_480m: float = 0.0
    price_change_1440m: float = 0.0
    
    # Volume
    volume_24h_usd: float = 0.0
    volume_24h_normalized: float = 0.0
    volume_spike_5m: float = 0.0
    volume_spike_15m: float = 0.0
    volume_spike_240m: float = 0.0
    
    # Open Interest
    oi_usd: float = 0.0
    oi_normalized: float = 0.0
    oi_change_5m: float = 0.0
    oi_change_15m: float = 0.0
    oi_change_60m: float = 0.0
    
    # Funding
    funding_rate: float = 0.0
    funding_rate_pct: float = 0.0
    
    # CVD
    cvd_5m: float = 0.0
    cvd_60m: float = 0.0
    cvd_slope_30m: float = 0.0
    cvd_slope_60m: float = 0.0
    
    # Orderbook
    bid_depth_usd: float = 0.0
    ask_depth_usd: float = 0.0
    bid_depth_normalized: float = 0.0
    ask_depth_normalized: float = 0.0
    spread_pct: float = 0.0
    imbalance: float = 0.5
    
    # Liquidations
    liquidations_long_15m: float = 0.0
    liquidations_short_15m: float = 0.0
    liq_normalized_long: float = 0.0
    liq_normalized_short: float = 0.0
    
    # Buy/Sell ratio
    buy_sell_ratio: float = 1.0
    
    # Trends
    htf_trend: str = "neutral"
    market_regime: str = "neutral"
    
    # BTC correlation
    btc_corr_15m: float = 0.0
    btc_price_change_15m: float = 0.0
    
    # Advanced metrics
    atr_15m: float = 0.0
    sigma_15m: float = 0.0
    poc_location: float = 0.5
    absorption_score: float = 0.0
    volume_rate: float = 0.0
    delta_funding_1h: float = 0.0
    
    # Score (from scenario detection, informational only)
    score: float = 0.0
    
    # ML predictions
    predicted_mfe: Optional[float] = None
    predicted_mae: Optional[float] = None
    predicted_confidence: Optional[float] = None
    
    # ========== ДВУСТОРОННЯЯ РАЗМЕТКА (Direction-Agnostic) ==========
    # Для каждого горизонта считаем MFE/MAE для ОБЕИХ сторон
    # Потом модель сама учится определять какая сторона лучше
    
    # 15m horizon
    label_15m: Optional[str] = None  # "long", "short", "neutral"
    mfe_long_15m: Optional[float] = None   # Max favorable if LONG
    mae_long_15m: Optional[float] = None   # Max adverse if LONG
    mfe_short_15m: Optional[float] = None  # Max favorable if SHORT
    mae_short_15m: Optional[float] = None  # Max adverse if SHORT
    
    # 60m horizon
    label_60m: Optional[str] = None
    mfe_long_60m: Optional[float] = None
    mae_long_60m: Optional[float] = None
    mfe_short_60m: Optional[float] = None
    mae_short_60m: Optional[float] = None
    
    # 240m horizon
    label_240m: Optional[str] = None
    mfe_long_240m: Optional[float] = None
    mae_long_240m: Optional[float] = None
    mfe_short_240m: Optional[float] = None
    mae_short_240m: Optional[float] = None
    
    # 1440m horizon
    label_1440m: Optional[str] = None
    mfe_long_1440m: Optional[float] = None
    mae_long_1440m: Optional[float] = None
    mfe_short_1440m: Optional[float] = None
    mae_short_1440m: Optional[float] = None
    
    # 4320m horizon (3 days)
    label_4320m: Optional[str] = None
    mfe_long_4320m: Optional[float] = None
    mae_long_4320m: Optional[float] = None
    mfe_short_4320m: Optional[float] = None
    mae_short_4320m: Optional[float] = None
    
    # Legacy fields for backward compatibility (deprecated)
    mfe_15m: Optional[float] = None
    mae_15m: Optional[float] = None
    mfe_60m: Optional[float] = None
    mae_60m: Optional[float] = None
    mfe_240m: Optional[float] = None
    mae_240m: Optional[float] = None
    mfe_1440m: Optional[float] = None
    mae_1440m: Optional[float] = None
    mfe_7200m: Optional[float] = None
    mae_7200m: Optional[float] = None
    
    # Market cap at time of episode
    market_cap_usd: Optional[float] = None
    fdv_usd: Optional[float] = None
    
    # ID (set after insert)
    id: Optional[int] = None


@dataclass
class Outcome:
    """Episode outcome data"""
    episode_id: int
    horizon_minutes: int
    mfe: float  # Max favorable excursion %
    mae: float  # Max adverse excursion %
    final_pnl: float  # Final P&L %
    label: str  # win/loss/neutral
    tp_hit: bool = False
    sl_hit: bool = False


@dataclass
class TradingSignal:
    """Trading signal data"""
    symbol: str
    timestamp_ms: int
    side: str
    entry_price: float
    take_profit: float
    stop_loss: float
    predicted_mfe: float
    predicted_mae: float
    confidence: float
    horizon_minutes: int
    scenario: str
    
    # Outcome tracking
    outcome: Optional[str] = None
    exit_price: Optional[float] = None
    exit_timestamp_ms: Optional[int] = None
    actual_pnl: Optional[float] = None
    
    # Telegram message tracking
    telegram_message_id: Optional[int] = None
    
    id: Optional[int] = None


@dataclass
class SupplyData:
    """Supply data for a symbol"""
    symbol: str
    circulating_supply: Optional[float] = None
    total_supply: Optional[float] = None
    max_supply: Optional[float] = None
    volume_24h_usd: Optional[float] = None
    source: str = "unknown"
    fetched_at_ms: int = 0
    # Alias for compatibility
    updated_at_ms: int = 0


class Database:
    """SQLite database for trading bot"""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._local = threading.local()
        self._lock = threading.Lock()
    
    def _get_conn(self) -> sqlite3.Connection:
        """Get thread-local connection"""
        if not hasattr(self._local, 'conn') or self._local.conn is None:
            self._local.conn = sqlite3.connect(
                self.db_path, 
                check_same_thread=False,
                timeout=30.0
            )
            self._local.conn.row_factory = sqlite3.Row
            # Enable WAL mode for better concurrent performance
            self._local.conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn.execute("PRAGMA synchronous=NORMAL")
        return self._local.conn
    
    @contextmanager
    def _transaction(self):
        """Context manager for transactions"""
        conn = self._get_conn()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    
    def init_tables(self):
        """Initialize database tables"""
        with self._transaction() as conn:
            # Episodes table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timestamp_ms INTEGER NOT NULL,
                    scenario TEXT NOT NULL,
                    side TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    
                    price_change_5m REAL,
                    price_change_15m REAL,
                    price_change_60m REAL,
                    price_change_120m REAL,
                    price_change_240m REAL,
                    price_change_480m REAL,
                    price_change_1440m REAL,
                    
                    volume_24h_usd REAL,
                    volume_24h_normalized REAL,
                    volume_spike_5m REAL,
                    volume_spike_15m REAL,
                    volume_spike_240m REAL,
                    
                    oi_usd REAL,
                    oi_normalized REAL,
                    oi_change_5m REAL,
                    oi_change_15m REAL,
                    oi_change_60m REAL,
                    
                    funding_rate REAL,
                    funding_rate_pct REAL,
                    
                    cvd_5m REAL,
                    cvd_60m REAL,
                    cvd_slope_30m REAL,
                    cvd_slope_60m REAL,
                    
                    bid_depth_usd REAL,
                    ask_depth_usd REAL,
                    bid_depth_normalized REAL,
                    ask_depth_normalized REAL,
                    spread_pct REAL,
                    imbalance REAL,
                    
                    liquidations_long_15m REAL,
                    liquidations_short_15m REAL,
                    liq_normalized_long REAL,
                    liq_normalized_short REAL,
                    
                    buy_sell_ratio REAL,
                    
                    htf_trend TEXT,
                    market_regime TEXT,
                    
                    btc_corr_15m REAL,
                    btc_price_change_15m REAL,
                    
                    atr_15m REAL,
                    sigma_15m REAL,
                    poc_location REAL,
                    absorption_score REAL,
                    volume_rate REAL,
                    delta_funding_1h REAL,
                    
                    score REAL,
                    
                    predicted_mfe REAL,
                    predicted_mae REAL,
                    predicted_confidence REAL,
                    
                    -- Direction-agnostic labeling (NEW)
                    -- Label: "long", "short", "neutral"
                    label_15m TEXT,
                    label_60m TEXT,
                    label_240m TEXT,
                    label_1440m TEXT,
                    
                    -- MFE/MAE for LONG side
                    mfe_long_15m REAL,
                    mae_long_15m REAL,
                    mfe_long_60m REAL,
                    mae_long_60m REAL,
                    mfe_long_240m REAL,
                    mae_long_240m REAL,
                    mfe_long_1440m REAL,
                    mae_long_1440m REAL,
                    
                    -- MFE/MAE for SHORT side
                    mfe_short_15m REAL,
                    mae_short_15m REAL,
                    mfe_short_60m REAL,
                    mae_short_60m REAL,
                    mfe_short_240m REAL,
                    mae_short_240m REAL,
                    mfe_short_1440m REAL,
                    mae_short_1440m REAL,
                    
                    -- Legacy fields (deprecated, for backward compatibility)
                    mfe_15m REAL,
                    mae_15m REAL,
                    mfe_60m REAL,
                    mae_60m REAL,
                    mfe_240m REAL,
                    mae_240m REAL,
                    mfe_1440m REAL,
                    mae_1440m REAL,
                    
                    market_cap_usd REAL,
                    fdv_usd REAL,
                    
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Signals table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timestamp_ms INTEGER NOT NULL,
                    side TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    take_profit REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    predicted_mfe REAL,
                    predicted_mae REAL,
                    confidence REAL,
                    horizon_minutes INTEGER,
                    scenario TEXT,
                    outcome TEXT,
                    exit_price REAL,
                    exit_timestamp_ms INTEGER,
                    actual_pnl REAL,
                    telegram_message_id INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Migration: add telegram_message_id column if it doesn't exist
            try:
                conn.execute("SELECT telegram_message_id FROM signals LIMIT 1")
            except Exception:
                try:
                    conn.execute("ALTER TABLE signals ADD COLUMN telegram_message_id INTEGER")
                    logger.info("Added telegram_message_id column to signals table")
                except Exception:
                    pass  # Column might already exist
            
            # Migration: add 4320m (3 days) horizon columns if they don't exist
            new_columns_4320m = [
                ("label_4320m", "TEXT"),
                ("mfe_long_4320m", "REAL"),
                ("mae_long_4320m", "REAL"),
                ("mfe_short_4320m", "REAL"),
                ("mae_short_4320m", "REAL"),
            ]
            for col_name, col_type in new_columns_4320m:
                try:
                    conn.execute(f"SELECT {col_name} FROM episodes LIMIT 1")
                except Exception:
                    try:
                        conn.execute(f"ALTER TABLE episodes ADD COLUMN {col_name} {col_type}")
                        logger.info(f"Added {col_name} column to episodes table")
                    except Exception:
                        pass  # Column might already exist
            
            # Fundamentals table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS fundamentals (
                    symbol TEXT PRIMARY KEY,
                    market_cap_usd REAL,
                    fdv_usd REAL,
                    circulating_supply REAL,
                    total_supply REAL,
                    max_supply REAL,
                    volume_24h_usd REAL,
                    price_usd REAL,
                    rank INTEGER,
                    updated_at_ms INTEGER
                )
            """)
            
            # Supply data table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS supply_data (
                    symbol TEXT PRIMARY KEY,
                    circulating_supply REAL,
                    total_supply REAL,
                    max_supply REAL,
                    volume_24h_usd REAL,
                    updated_at_ms INTEGER,
                    source TEXT DEFAULT 'unknown'
                )
            """)
            
            # Indexes
            conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_symbol ON episodes(symbol)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_timestamp ON episodes(timestamp_ms)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_scenario ON episodes(scenario)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_signals_symbol ON signals(symbol)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_signals_timestamp ON signals(timestamp_ms)")
            
        logger.info("Database tables initialized")
    
    # ========================
    # Episode Methods
    # ========================
    
    def insert_episode(self, episode: Episode) -> int:
        """Insert episode and return ID"""
        with self._transaction() as conn:
            cursor = conn.execute("""
                INSERT INTO episodes (
                    symbol, timestamp_ms, scenario, side, entry_price,
                    price_change_5m, price_change_15m, price_change_60m, 
                    price_change_120m, price_change_240m, price_change_480m, price_change_1440m,
                    volume_24h_usd, volume_24h_normalized, 
                    volume_spike_5m, volume_spike_15m, volume_spike_240m,
                    oi_usd, oi_normalized, oi_change_5m, oi_change_15m, oi_change_60m,
                    funding_rate, funding_rate_pct,
                    cvd_5m, cvd_60m, cvd_slope_30m, cvd_slope_60m,
                    bid_depth_usd, ask_depth_usd, bid_depth_normalized, ask_depth_normalized,
                    spread_pct, imbalance,
                    liquidations_long_15m, liquidations_short_15m,
                    liq_normalized_long, liq_normalized_short,
                    buy_sell_ratio, htf_trend, market_regime,
                    btc_corr_15m, btc_price_change_15m,
                    atr_15m, sigma_15m, poc_location, absorption_score, volume_rate, delta_funding_1h,
                    score, predicted_mfe, predicted_mae, predicted_confidence,
                    market_cap_usd, fdv_usd
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                episode.symbol, episode.timestamp_ms, episode.scenario, episode.side, episode.entry_price,
                episode.price_change_5m, episode.price_change_15m, episode.price_change_60m,
                episode.price_change_120m, episode.price_change_240m, episode.price_change_480m, episode.price_change_1440m,
                episode.volume_24h_usd, episode.volume_24h_normalized,
                episode.volume_spike_5m, episode.volume_spike_15m, episode.volume_spike_240m,
                episode.oi_usd, episode.oi_normalized, episode.oi_change_5m, episode.oi_change_15m, episode.oi_change_60m,
                episode.funding_rate, episode.funding_rate_pct,
                episode.cvd_5m, episode.cvd_60m, episode.cvd_slope_30m, episode.cvd_slope_60m,
                episode.bid_depth_usd, episode.ask_depth_usd, episode.bid_depth_normalized, episode.ask_depth_normalized,
                episode.spread_pct, episode.imbalance,
                episode.liquidations_long_15m, episode.liquidations_short_15m,
                episode.liq_normalized_long, episode.liq_normalized_short,
                episode.buy_sell_ratio, episode.htf_trend, episode.market_regime,
                episode.btc_corr_15m, episode.btc_price_change_15m,
                episode.atr_15m, episode.sigma_15m, episode.poc_location, 
                episode.absorption_score, episode.volume_rate, episode.delta_funding_1h,
                episode.score, episode.predicted_mfe, episode.predicted_mae, episode.predicted_confidence,
                episode.market_cap_usd, episode.fdv_usd
            ))
            return cursor.lastrowid
    
    def get_unlabeled_episodes(self, horizon_minutes: int, limit: int = 100, 
                                min_age_minutes: int = None, max_age_minutes: int = None) -> List[Episode]:
        """
        Get episodes that need labeling for a specific horizon
        
        Args:
            horizon_minutes: The horizon to check
            limit: Maximum number of episodes to return
            min_age_minutes: Minimum age of episodes (must be at least this old to label)
            max_age_minutes: Maximum age of episodes (older episodes can't be labeled due to data limits)
        """
        conn = self._get_conn()
        
        label_col = f"label_{horizon_minutes}m"
        
        query = f"""
            SELECT * FROM episodes 
            WHERE {label_col} IS NULL
        """
        params = []
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        
        if min_age_minutes:
            min_age_ms = min_age_minutes * 60 * 1000
            query += f" AND timestamp_ms < ?"
            params.append(now_ms - min_age_ms)
        
        if max_age_minutes:
            max_age_ms = max_age_minutes * 60 * 1000
            query += f" AND timestamp_ms > ?"
            params.append(now_ms - max_age_ms)
        
        query += f" ORDER BY timestamp_ms ASC LIMIT ?"
        params.append(limit)
        
        cursor = conn.execute(query, params)
        
        return [self._row_to_episode(row) for row in cursor.fetchall()]
    
    def update_episode_label(self, episode_id: int, horizon_minutes: int,
                            label: str, mfe: float, mae: float):
        """Update episode with label data for a specific horizon (legacy)"""
        label_col = f"label_{horizon_minutes}m"
        mfe_col = f"mfe_{horizon_minutes}m"
        mae_col = f"mae_{horizon_minutes}m"
        
        with self._transaction() as conn:
            conn.execute(f"""
                UPDATE episodes 
                SET {label_col} = ?, {mfe_col} = ?, {mae_col} = ?
                WHERE id = ?
            """, (label, mfe, mae, episode_id))
    
    def update_episode_label_bidirectional(self, episode_id: int, horizon_minutes: int,
                                           label: str, mfe_long: float, mae_long: float,
                                           mfe_short: float, mae_short: float):
        """
        Update episode with bidirectional MFE/MAE data
        
        Args:
            episode_id: Episode ID
            horizon_minutes: Horizon (15, 60, 240, 1440, 4320)
            label: "long", "short", or "neutral"
            mfe_long: Max favorable excursion if LONG
            mae_long: Max adverse excursion if LONG
            mfe_short: Max favorable excursion if SHORT
            mae_short: Max adverse excursion if SHORT
        """
        label_col = f"label_{horizon_minutes}m"
        mfe_long_col = f"mfe_long_{horizon_minutes}m"
        mae_long_col = f"mae_long_{horizon_minutes}m"
        mfe_short_col = f"mfe_short_{horizon_minutes}m"
        mae_short_col = f"mae_short_{horizon_minutes}m"
        
        # Legacy columns only exist for original horizons (15, 60, 240, 1440)
        # New horizons (4320+) don't have legacy columns
        has_legacy = horizon_minutes in [15, 60, 240, 1440]
        
        with self._transaction() as conn:
            if has_legacy:
                # Also update legacy columns for backward compatibility
                mfe_col = f"mfe_{horizon_minutes}m"
                mae_col = f"mae_{horizon_minutes}m"
                
                # Legacy MFE/MAE: use the better side
                if label == "long":
                    legacy_mfe = mfe_long
                    legacy_mae = mae_long
                elif label == "short":
                    legacy_mfe = mfe_short
                    legacy_mae = mae_short
                else:
                    legacy_mfe = max(mfe_long, mfe_short)
                    legacy_mae = min(mae_long, mae_short)
                
                conn.execute(f"""
                    UPDATE episodes 
                    SET {label_col} = ?,
                        {mfe_long_col} = ?, {mae_long_col} = ?,
                        {mfe_short_col} = ?, {mae_short_col} = ?,
                        {mfe_col} = ?, {mae_col} = ?
                    WHERE id = ?
                """, (label, mfe_long, mae_long, mfe_short, mae_short, legacy_mfe, legacy_mae, episode_id))
            else:
                # New horizons - only update bidirectional columns
                conn.execute(f"""
                    UPDATE episodes 
                    SET {label_col} = ?,
                        {mfe_long_col} = ?, {mae_long_col} = ?,
                        {mfe_short_col} = ?, {mae_short_col} = ?
                    WHERE id = ?
                """, (label, mfe_long, mae_long, mfe_short, mae_short, episode_id))
    
    def get_labeled_episodes(self, horizon_minutes: int, limit: int = 5000) -> List[Dict]:
        """Get labeled episodes for training"""
        conn = self._get_conn()
        
        label_col = f"label_{horizon_minutes}m"
        
        # Legacy columns only exist for original horizons (15, 60, 240, 1440)
        # New horizons (4320+) only have bidirectional columns
        has_legacy = horizon_minutes in [15, 60, 240, 1440]
        
        cursor = conn.execute(f"""
            SELECT * FROM episodes 
            WHERE {label_col} IS NOT NULL
            ORDER BY timestamp_ms DESC
            LIMIT ?
        """, (limit,))
        
        results = []
        for row in cursor.fetchall():
            data = dict(row)
            
            # Get MFE/MAE values - use legacy columns if available, otherwise use bidirectional
            if has_legacy:
                mfe_col = f"mfe_{horizon_minutes}m"
                mae_col = f"mae_{horizon_minutes}m"
                data[f'mfe_{horizon_minutes}m'] = row[mfe_col] if mfe_col in row.keys() else 0
                data[f'mae_{horizon_minutes}m'] = row[mae_col] if mae_col in row.keys() else 0
            else:
                # For new horizons, compute legacy-style MFE/MAE from bidirectional data
                mfe_long_col = f"mfe_long_{horizon_minutes}m"
                mae_long_col = f"mae_long_{horizon_minutes}m"
                mfe_short_col = f"mfe_short_{horizon_minutes}m"
                mae_short_col = f"mae_short_{horizon_minutes}m"
                
                label = row[label_col]
                
                # Get bidirectional values safely
                mfe_long = row[mfe_long_col] if mfe_long_col in row.keys() else 0
                mae_long = row[mae_long_col] if mae_long_col in row.keys() else 0
                mfe_short = row[mfe_short_col] if mfe_short_col in row.keys() else 0
                mae_short = row[mae_short_col] if mae_short_col in row.keys() else 0
                
                # Use the appropriate side based on label
                if label == "long":
                    data[f'mfe_{horizon_minutes}m'] = mfe_long or 0
                    data[f'mae_{horizon_minutes}m'] = mae_long or 0
                elif label == "short":
                    data[f'mfe_{horizon_minutes}m'] = mfe_short or 0
                    data[f'mae_{horizon_minutes}m'] = mae_short or 0
                else:  # neutral
                    data[f'mfe_{horizon_minutes}m'] = max(mfe_long or 0, mfe_short or 0)
                    data[f'mae_{horizon_minutes}m'] = min(mae_long or 0, mae_short or 0)
            
            data[f'label_{horizon_minutes}m'] = row[label_col]
            results.append(data)
        
        return results
    
    def _row_to_episode(self, row: sqlite3.Row) -> Episode:
        """Convert database row to Episode"""
        return Episode(
            id=row['id'],
            symbol=row['symbol'],
            timestamp_ms=row['timestamp_ms'],
            scenario=row['scenario'],
            side=row['side'],
            entry_price=row['entry_price'],
            # Price changes - handle both old and new column names
            price_change_5m=row['price_change_5m'] if 'price_change_5m' in row.keys() else 0.0,
            price_change_15m=row['price_change_15m'] if 'price_change_15m' in row.keys() else 0.0,
            price_change_60m=row['price_change_60m'] if 'price_change_60m' in row.keys() else 0.0,
            price_change_120m=row['price_change_120m'] if 'price_change_120m' in row.keys() else 0.0,
            price_change_240m=row['price_change_240m'] if 'price_change_240m' in row.keys() else 0.0,
            price_change_480m=row['price_change_480m'] if 'price_change_480m' in row.keys() else 0.0,
            price_change_1440m=row['price_change_1440m'] if 'price_change_1440m' in row.keys() else 0.0,
            volume_24h_usd=row['volume_24h_usd'] or 0.0,
            volume_24h_normalized=row['volume_24h_normalized'] or 0.0,
            volume_spike_5m=row['volume_spike_5m'] if 'volume_spike_5m' in row.keys() else 0.0,
            volume_spike_15m=row['volume_spike_15m'] if 'volume_spike_15m' in row.keys() else 0.0,
            volume_spike_240m=row['volume_spike_240m'] if 'volume_spike_240m' in row.keys() else 0.0,
            oi_usd=row['oi_usd'] or 0.0,
            oi_normalized=row['oi_normalized'] or 0.0,
            oi_change_5m=row['oi_change_5m'] or 0.0,
            oi_change_15m=row['oi_change_15m'] or 0.0,
            oi_change_60m=row['oi_change_60m'] or 0.0,
            funding_rate=row['funding_rate'] or 0.0,
            funding_rate_pct=row['funding_rate_pct'] or 0.0,
            cvd_5m=row['cvd_5m'] or 0.0,
            cvd_60m=row['cvd_60m'] or 0.0,
            cvd_slope_30m=row['cvd_slope_30m'] or 0.0,
            cvd_slope_60m=row['cvd_slope_60m'] or 0.0,
            bid_depth_usd=row['bid_depth_usd'] or 0.0,
            ask_depth_usd=row['ask_depth_usd'] or 0.0,
            bid_depth_normalized=row['bid_depth_normalized'] or 0.0,
            ask_depth_normalized=row['ask_depth_normalized'] or 0.0,
            spread_pct=row['spread_pct'] or 0.0,
            imbalance=row['imbalance'] or 0.5,
            liquidations_long_15m=row['liquidations_long_15m'] or 0.0,
            liquidations_short_15m=row['liquidations_short_15m'] or 0.0,
            liq_normalized_long=row['liq_normalized_long'] or 0.0,
            liq_normalized_short=row['liq_normalized_short'] or 0.0,
            buy_sell_ratio=row['buy_sell_ratio'] or 1.0,
            htf_trend=row['htf_trend'] or 'neutral',
            market_regime=row['market_regime'] or 'neutral',
            btc_corr_15m=row['btc_corr_15m'] or 0.0,
            btc_price_change_15m=row['btc_price_change_15m'] or 0.0,
            atr_15m=row['atr_15m'] if 'atr_15m' in row.keys() else 0.0,
            sigma_15m=row['sigma_15m'] if 'sigma_15m' in row.keys() else 0.0,
            poc_location=row['poc_location'] if 'poc_location' in row.keys() else 0.5,
            absorption_score=row['absorption_score'] if 'absorption_score' in row.keys() else 0.0,
            volume_rate=row['volume_rate'] if 'volume_rate' in row.keys() else 0.0,
            delta_funding_1h=row['delta_funding_1h'] if 'delta_funding_1h' in row.keys() else 0.0,
            score=row['score'] or 0.0,
            predicted_mfe=row['predicted_mfe'],
            predicted_mae=row['predicted_mae'],
            predicted_confidence=row['predicted_confidence'],
            label_15m=row['label_15m'],
            label_60m=row['label_60m'],
            label_240m=row['label_240m'],
            label_1440m=row['label_1440m'],
            mfe_15m=row['mfe_15m'],
            mae_15m=row['mae_15m'],
            mfe_60m=row['mfe_60m'],
            mae_60m=row['mae_60m'],
            mfe_240m=row['mfe_240m'],
            mae_240m=row['mae_240m'],
            mfe_1440m=row['mfe_1440m'],
            mae_1440m=row['mae_1440m'],
            # 4320m horizon (3 days) - safely get with default None
            label_4320m=row['label_4320m'] if 'label_4320m' in row.keys() else None,
            mfe_long_4320m=row['mfe_long_4320m'] if 'mfe_long_4320m' in row.keys() else None,
            mae_long_4320m=row['mae_long_4320m'] if 'mae_long_4320m' in row.keys() else None,
            mfe_short_4320m=row['mfe_short_4320m'] if 'mfe_short_4320m' in row.keys() else None,
            mae_short_4320m=row['mae_short_4320m'] if 'mae_short_4320m' in row.keys() else None,
            market_cap_usd=row['market_cap_usd'],
            fdv_usd=row['fdv_usd']
        )
    
    # ========================
    # Signal Methods
    # ========================
    
    def insert_signal(self, signal_or_symbol, side: str = None, entry_price: float = None,
                      take_profit: float = None, stop_loss: float = None,
                      predicted_mfe: float = None, predicted_mae: float = None,
                      confidence: float = None, horizon_minutes: int = None,
                      scenario: str = None) -> int:
        """Insert trading signal
        
        Can be called with a TradingSignal object or individual parameters
        """
        # Handle TradingSignal object
        if isinstance(signal_or_symbol, TradingSignal):
            signal = signal_or_symbol
            symbol = signal.symbol
            side = signal.side
            entry_price = signal.entry_price
            take_profit = signal.take_profit
            stop_loss = signal.stop_loss
            predicted_mfe = signal.predicted_mfe or 0
            predicted_mae = signal.predicted_mae or 0
            confidence = signal.confidence or 0
            horizon_minutes = signal.horizon_minutes or 60
            scenario = signal.scenario or "unknown"
        else:
            symbol = signal_or_symbol
        
        with self._transaction() as conn:
            now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
            cursor = conn.execute("""
                INSERT INTO signals (
                    symbol, timestamp_ms, side, entry_price, 
                    take_profit, stop_loss, predicted_mfe, predicted_mae,
                    confidence, horizon_minutes, scenario
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (symbol, now_ms, side, entry_price, take_profit, stop_loss,
                  predicted_mfe, predicted_mae, confidence, horizon_minutes, scenario))
            return cursor.lastrowid
    
    def update_signal_outcome(self, signal_id: int, outcome: str, 
                              exit_price: float, actual_pnl: float):
        """Update signal with outcome"""
        with self._transaction() as conn:
            now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
            conn.execute("""
                UPDATE signals 
                SET outcome = ?, exit_price = ?, exit_timestamp_ms = ?, actual_pnl = ?
                WHERE id = ?
            """, (outcome, exit_price, now_ms, actual_pnl, signal_id))
    
    def update_signal_message_id(self, signal_id: int, message_id: int):
        """Update signal with Telegram message ID"""
        with self._transaction() as conn:
            conn.execute("""
                UPDATE signals SET telegram_message_id = ? WHERE id = ?
            """, (message_id, signal_id))
    
    def get_signal_by_id(self, signal_id: int) -> Optional[TradingSignal]:
        """Get signal by ID"""
        conn = self._get_conn()
        cursor = conn.execute("SELECT * FROM signals WHERE id = ?", (signal_id,))
        row = cursor.fetchone()
        if not row:
            return None
        return self._row_to_signal(row)
    
    def _row_to_signal(self, row) -> TradingSignal:
        """Convert database row to TradingSignal"""
        # Safe get for telegram_message_id (may not exist in older records)
        try:
            telegram_message_id = row['telegram_message_id']
        except (KeyError, IndexError):
            telegram_message_id = None
        
        return TradingSignal(
            id=row['id'],
            symbol=row['symbol'],
            timestamp_ms=row['timestamp_ms'],
            side=row['side'],
            entry_price=row['entry_price'],
            take_profit=row['take_profit'],
            stop_loss=row['stop_loss'],
            predicted_mfe=row['predicted_mfe'],
            predicted_mae=row['predicted_mae'],
            confidence=row['confidence'],
            horizon_minutes=row['horizon_minutes'],
            scenario=row['scenario'],
            outcome=row['outcome'],
            exit_price=row['exit_price'],
            exit_timestamp_ms=row['exit_timestamp_ms'],
            actual_pnl=row['actual_pnl'],
            telegram_message_id=telegram_message_id
        )
    
    def get_symbol_stats(self, symbol: str) -> Dict[str, Any]:
        """Get trading statistics for a specific symbol"""
        conn = self._get_conn()
        now = datetime.now(timezone.utc)
        
        # Time boundaries
        day_ago_ms = int((now - timedelta(days=1)).timestamp() * 1000)
        week_ago_ms = int((now - timedelta(days=7)).timestamp() * 1000)
        month_ago_ms = int((now - timedelta(days=30)).timestamp() * 1000)
        
        # Total stats
        cursor = conn.execute("""
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN outcome = 'tp_hit' THEN 1 ELSE 0 END) as tp_count,
                SUM(CASE WHEN outcome = 'sl_hit' THEN 1 ELSE 0 END) as sl_count,
                SUM(CASE WHEN outcome = 'expired' THEN 1 ELSE 0 END) as expired_count,
                SUM(CASE WHEN outcome IS NULL THEN 1 ELSE 0 END) as open_count,
                AVG(actual_pnl) as avg_pnl,
                SUM(actual_pnl) as total_pnl
            FROM signals WHERE symbol = ?
        """, (symbol,))
        total_row = cursor.fetchone()
        
        # Day stats
        cursor = conn.execute("""
            SELECT SUM(actual_pnl) as pnl, COUNT(*) as count
            FROM signals WHERE symbol = ? AND timestamp_ms > ? AND outcome IS NOT NULL
        """, (symbol, day_ago_ms))
        day_row = cursor.fetchone()
        
        # Week stats
        cursor = conn.execute("""
            SELECT SUM(actual_pnl) as pnl, COUNT(*) as count
            FROM signals WHERE symbol = ? AND timestamp_ms > ? AND outcome IS NOT NULL
        """, (symbol, week_ago_ms))
        week_row = cursor.fetchone()
        
        # Month stats
        cursor = conn.execute("""
            SELECT SUM(actual_pnl) as pnl, COUNT(*) as count
            FROM signals WHERE symbol = ? AND timestamp_ms > ? AND outcome IS NOT NULL
        """, (symbol, month_ago_ms))
        month_row = cursor.fetchone()
        
        return {
            'symbol': symbol,
            'total_signals': total_row['total'] or 0,
            'tp_count': total_row['tp_count'] or 0,
            'sl_count': total_row['sl_count'] or 0,
            'expired_count': total_row['expired_count'] or 0,
            'open_count': total_row['open_count'] or 0,
            'avg_pnl': total_row['avg_pnl'] or 0,
            'total_pnl': total_row['total_pnl'] or 0,
            'day_pnl': day_row['pnl'] or 0,
            'day_count': day_row['count'] or 0,
            'week_pnl': week_row['pnl'] or 0,
            'week_count': week_row['count'] or 0,
            'month_pnl': month_row['pnl'] or 0,
            'month_count': month_row['count'] or 0,
            'win_rate': (total_row['tp_count'] or 0) / max(1, (total_row['tp_count'] or 0) + (total_row['sl_count'] or 0)) * 100
        }
    
    def get_daily_stats(self, date: datetime = None) -> Dict[str, Any]:
        """Get daily trading statistics"""
        if date is None:
            date = datetime.now(timezone.utc)
        
        conn = self._get_conn()
        
        # Start and end of the day (UTC)
        start_of_day = date.replace(hour=0, minute=0, second=0, microsecond=0)
        end_of_day = start_of_day + timedelta(days=1)
        
        start_ms = int(start_of_day.timestamp() * 1000)
        end_ms = int(end_of_day.timestamp() * 1000)
        
        # Get stats for signals created on this day
        cursor = conn.execute("""
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN outcome = 'tp_hit' THEN 1 ELSE 0 END) as tp_count,
                SUM(CASE WHEN outcome = 'sl_hit' THEN 1 ELSE 0 END) as sl_count,
                SUM(CASE WHEN outcome = 'expired' THEN 1 ELSE 0 END) as expired_count,
                SUM(CASE WHEN outcome IS NULL THEN 1 ELSE 0 END) as open_count,
                SUM(actual_pnl) as total_pnl,
                AVG(actual_pnl) as avg_pnl
            FROM signals 
            WHERE timestamp_ms >= ? AND timestamp_ms < ?
        """, (start_ms, end_ms))
        row = cursor.fetchone()
        
        # Get best and worst signals
        cursor = conn.execute("""
            SELECT symbol, side, actual_pnl 
            FROM signals 
            WHERE timestamp_ms >= ? AND timestamp_ms < ? AND actual_pnl IS NOT NULL
            ORDER BY actual_pnl DESC LIMIT 1
        """, (start_ms, end_ms))
        best_row = cursor.fetchone()
        
        cursor = conn.execute("""
            SELECT symbol, side, actual_pnl 
            FROM signals 
            WHERE timestamp_ms >= ? AND timestamp_ms < ? AND actual_pnl IS NOT NULL
            ORDER BY actual_pnl ASC LIMIT 1
        """, (start_ms, end_ms))
        worst_row = cursor.fetchone()
        
        # Get all-time stats for comparison
        cursor = conn.execute("""
            SELECT 
                COUNT(*) as total,
                SUM(actual_pnl) as total_pnl,
                SUM(CASE WHEN outcome = 'tp_hit' THEN 1 ELSE 0 END) as tp_count,
                SUM(CASE WHEN outcome = 'sl_hit' THEN 1 ELSE 0 END) as sl_count
            FROM signals WHERE outcome IS NOT NULL
        """)
        alltime_row = cursor.fetchone()
        
        return {
            'date': start_of_day.strftime('%Y-%m-%d'),
            'total_signals': row['total'] or 0,
            'tp_count': row['tp_count'] or 0,
            'sl_count': row['sl_count'] or 0,
            'expired_count': row['expired_count'] or 0,
            'open_count': row['open_count'] or 0,
            'total_pnl': row['total_pnl'] or 0,
            'avg_pnl': row['avg_pnl'] or 0,
            'best_signal': {
                'symbol': best_row['symbol'],
                'side': best_row['side'],
                'pnl': best_row['actual_pnl']
            } if best_row else None,
            'worst_signal': {
                'symbol': worst_row['symbol'],
                'side': worst_row['side'],
                'pnl': worst_row['actual_pnl']
            } if worst_row else None,
            'alltime_total': alltime_row['total'] or 0,
            'alltime_pnl': alltime_row['total_pnl'] or 0,
            'alltime_win_rate': (alltime_row['tp_count'] or 0) / max(1, (alltime_row['tp_count'] or 0) + (alltime_row['sl_count'] or 0)) * 100
        }
    
    def get_pending_signals(self, max_age_hours: int = 24) -> List[TradingSignal]:
        """Get signals that haven't been resolved yet"""
        conn = self._get_conn()
        
        min_ts = int((datetime.now(timezone.utc).timestamp() - max_age_hours * 3600) * 1000)
        
        cursor = conn.execute("""
            SELECT * FROM signals 
            WHERE outcome IS NULL AND timestamp_ms > ?
            ORDER BY timestamp_ms ASC
        """, (min_ts,))
        
        signals = []
        for row in cursor.fetchall():
            signals.append(self._row_to_signal(row))
        
        return signals
    
    # ========================
    # Fundamentals Methods
    # ========================
    
    def insert_fundamentals(self, symbol: str, market_cap_usd: float = None,
                            fdv_usd: float = None, circulating_supply: float = None,
                            total_supply: float = None, max_supply: float = None,
                            volume_24h_usd: float = None, price_usd: float = None,
                            rank: int = None):
        """Insert or update fundamentals data"""
        with self._transaction() as conn:
            now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
            conn.execute("""
                INSERT OR REPLACE INTO fundamentals (
                    symbol, market_cap_usd, fdv_usd, circulating_supply,
                    total_supply, max_supply, volume_24h_usd, price_usd, rank, updated_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (symbol, market_cap_usd, fdv_usd, circulating_supply,
                  total_supply, max_supply, volume_24h_usd, price_usd, rank, now_ms))
    
    def get_fundamentals(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get cached fundamentals for a symbol"""
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT * FROM fundamentals WHERE symbol = ?", (symbol,)
        )
        row = cursor.fetchone()
        if row:
            return dict(row)
        return None
    
    def get_all_fundamentals(self) -> Dict[str, Dict[str, Any]]:
        """Get all cached fundamentals"""
        conn = self._get_conn()
        cursor = conn.execute("SELECT * FROM fundamentals")
        
        result = {}
        for row in cursor.fetchall():
            result[row['symbol']] = dict(row)
        
        return result
    
    # ========================
    # Supply Data Methods
    # ========================
    
    def insert_supply_data(self, supply_or_symbol, circulating_supply: float = None,
                           total_supply: float = None, max_supply: float = None,
                           volume_24h_usd: float = None, source: str = "unknown",
                           fetched_at_ms: int = None):
        """Insert or update supply data
        
        Can be called with a SupplyData object or individual parameters
        """
        # Handle SupplyData object
        if isinstance(supply_or_symbol, SupplyData):
            data = supply_or_symbol
            symbol = data.symbol
            circulating_supply = data.circulating_supply
            total_supply = data.total_supply
            max_supply = data.max_supply
            volume_24h_usd = data.volume_24h_usd
            source = data.source or "unknown"
            fetched_at_ms = data.fetched_at_ms or data.updated_at_ms
        else:
            symbol = supply_or_symbol
        
        with self._transaction() as conn:
            now_ms = fetched_at_ms or int(datetime.now(timezone.utc).timestamp() * 1000)
            conn.execute("""
                INSERT OR REPLACE INTO supply_data (
                    symbol, circulating_supply, total_supply, max_supply, 
                    volume_24h_usd, updated_at_ms, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (symbol, circulating_supply, total_supply, max_supply, 
                  volume_24h_usd, now_ms, source))
    
    def get_supply_data(self, symbol: str) -> Optional[SupplyData]:
        """Get supply data for a symbol"""
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT * FROM supply_data WHERE symbol = ?", (symbol,)
        )
        row = cursor.fetchone()
        if row:
            return SupplyData(
                symbol=row['symbol'],
                circulating_supply=row['circulating_supply'],
                total_supply=row['total_supply'],
                max_supply=row['max_supply'],
                volume_24h_usd=row['volume_24h_usd'] if 'volume_24h_usd' in row.keys() else None,
                updated_at_ms=row['updated_at_ms'] or 0,
                fetched_at_ms=row['updated_at_ms'] or 0,
                source=row['source'] or "unknown"
            )
        return None
    
    def get_all_supply_data(self) -> List[SupplyData]:
        """Get all supply data"""
        conn = self._get_conn()
        cursor = conn.execute("SELECT * FROM supply_data")
        
        result = []
        for row in cursor.fetchall():
            result.append(SupplyData(
                symbol=row['symbol'],
                circulating_supply=row['circulating_supply'],
                total_supply=row['total_supply'],
                max_supply=row['max_supply'],
                volume_24h_usd=row['volume_24h_usd'] if 'volume_24h_usd' in row.keys() else None,
                updated_at_ms=row['updated_at_ms'] or 0,
                fetched_at_ms=row['updated_at_ms'] or 0,
                source=row['source'] or "unknown"
            ))
        
        return result
    
    # ========================
    # Statistics
    # ========================
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get database statistics"""
        conn = self._get_conn()
        
        stats = {}
        
        # Total episodes
        cursor = conn.execute("SELECT COUNT(*) as count FROM episodes")
        stats['total_episodes'] = cursor.fetchone()['count']
        
        # Labeled episodes per horizon
        for horizon in [15, 60, 240, 1440]:
            cursor = conn.execute(f"SELECT COUNT(*) as count FROM episodes WHERE label_{horizon}m IS NOT NULL")
            stats[f'labeled_{horizon}m'] = cursor.fetchone()['count']
        
        # Total signals
        cursor = conn.execute("SELECT COUNT(*) as count FROM signals")
        stats['total_signals'] = cursor.fetchone()['count']
        
        # Signal outcomes
        cursor = conn.execute("""
            SELECT outcome, COUNT(*) as count FROM signals 
            WHERE outcome IS NOT NULL 
            GROUP BY outcome
        """)
        stats['signal_outcomes'] = {row['outcome']: row['count'] for row in cursor.fetchall()}
        
        # Recent activity
        one_hour_ago_ms = int((datetime.now(timezone.utc).timestamp() - 3600) * 1000)
        cursor = conn.execute("""
            SELECT COUNT(*) as count FROM episodes 
            WHERE timestamp_ms > ?
        """, (one_hour_ago_ms,))
        stats['episodes_last_hour'] = cursor.fetchone()['count']
        
        return stats
    
    def get_training_data(self, horizon_minutes: int, limit: int = 0) -> List[Dict]:
        """
        Get labeled episodes for ML training with bidirectional MFE/MAE
        
        Args:
            horizon_minutes: Prediction horizon
            limit: Max samples to return (0 = no limit, use all data)
        """
        conn = self._get_conn()
        
        label_col = f"label_{horizon_minutes}m"
        # Use bidirectional MFE/MAE columns
        mfe_long_col = f"mfe_long_{horizon_minutes}m"
        mae_long_col = f"mae_long_{horizon_minutes}m"
        mfe_short_col = f"mfe_short_{horizon_minutes}m"
        mae_short_col = f"mae_short_{horizon_minutes}m"
        
        # Legacy columns only exist for original horizons (15, 60, 240, 1440)
        has_legacy = horizon_minutes in [15, 60, 240, 1440]
        
        # Build query condition based on available columns
        if has_legacy:
            mfe_col = f"mfe_{horizon_minutes}m"
            mae_col = f"mae_{horizon_minutes}m"
            condition = f"""
                {label_col} IS NOT NULL 
                AND (
                    ({mfe_long_col} IS NOT NULL AND {mae_long_col} IS NOT NULL)
                    OR ({mfe_col} IS NOT NULL AND {mae_col} IS NOT NULL)
                )
            """
        else:
            # New horizons only have bidirectional columns
            condition = f"""
                {label_col} IS NOT NULL 
                AND {mfe_long_col} IS NOT NULL 
                AND {mae_long_col} IS NOT NULL
            """
        
        if limit > 0:
            cursor = conn.execute(f"""
                SELECT * FROM episodes 
                WHERE {condition}
                ORDER BY timestamp_ms DESC
                LIMIT ?
            """, (limit,))
        else:
            # No limit - use ALL training data for better learning
            cursor = conn.execute(f"""
                SELECT * FROM episodes 
                WHERE {condition}
                ORDER BY timestamp_ms DESC
            """)
        
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
        
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
    
    def close(self):
        """Close database connection"""
        if hasattr(self._local, 'conn') and self._local.conn:
            self._local.conn.close()
            self._local.conn = None
