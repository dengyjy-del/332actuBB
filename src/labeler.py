"""
Progressive labeling module for trading episodes
Labels episodes as soon as each horizon completes, no 3-day wait
"""
import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass

try:
    from .database import Database, Episode, Outcome
    from .bybit_api import BybitAPI, Kline
except ImportError:
    from database import Database, Episode, Outcome
    from bybit_api import BybitAPI, Kline

logger = logging.getLogger(__name__)


@dataclass
class LabelingConfig:
    """Configuration for labeling"""
    horizons_minutes: List[int]  # [15, 60, 240, 1440]
    
    # Barrier grid for TP/SL labels
    # Format: (TP%, SL%) pairs
    barrier_grid: List[Tuple[float, float]] = None
    
    # Batch settings
    batch_size: int = 50
    
    # TTL settings
    max_ttl_hours: int = 72  # Maximum time to wait for horizon
    
    def __post_init__(self):
        if self.barrier_grid is None:
            # Default barrier grid: various TP/SL combinations
            self.barrier_grid = [
                (5.0, 2.0),    # Conservative: 5% TP, 2% SL (2.5:1)
                (5.0, 3.0),    # 5% TP, 3% SL (1.67:1)
                (10.0, 3.0),   # 10% TP, 3% SL (3.33:1)
                (10.0, 5.0),   # 10% TP, 5% SL (2:1)
                (15.0, 5.0),   # 15% TP, 5% SL (3:1)
                (20.0, 7.0),   # 20% TP, 7% SL (2.86:1)
                (30.0, 10.0),  # 30% TP, 10% SL (3:1)
                (50.0, 15.0),  # Aggressive: 50% TP, 15% SL (3.33:1)
            ]


class Labeler:
    """
    Progressive labeling engine
    
    Labels episodes as soon as each horizon completes:
    - Episode created at T
    - After 15 min: label horizon_15
    - After 60 min: label horizon_60  
    - After 240 min: label horizon_240
    - After 1440 min: label horizon_1440
    
    No need to wait 3 days for all horizons!
    """
    
    def __init__(self, db: Database, bybit: BybitAPI, config: LabelingConfig):
        self.db = db
        self.bybit = bybit
        self.cfg = config
        
        self._last_label_counts: Dict[int, int] = {h: 0 for h in config.horizons_minutes}
        
        # Price cache to avoid repeated API calls
        self._price_cache: Dict[str, List[Dict]] = {}
    
    def tick(self) -> Dict[str, Any]:
        """
        Process one labeling tick
        
        Returns stats about what was labeled
        """
        stats = {
            'labeled': {},
            'errors': 0,
            'skipped': 0,
            'total_processed': 0
        }
        
        for horizon in self.cfg.horizons_minutes:
            try:
                result = self._label_horizon(horizon)
                stats['labeled'][horizon] = result['labeled_count']
                stats['errors'] += result['error_count']
                stats['skipped'] += result['skipped_count']
                stats['total_processed'] += result['processed_count']
            except Exception as e:
                logger.error(f"Error labeling horizon {horizon}: {e}")
                stats['errors'] += 1
        
        return stats
    
    def _label_horizon(self, horizon_minutes: int) -> Dict[str, int]:
        """Label episodes for a specific horizon"""
        result = {
            'labeled_count': 0,
            'error_count': 0,
            'skipped_count': 0,
            'processed_count': 0
        }
        
        # Bybit returns max 1000 candles × 5 min = 5000 minutes of historical data
        # For long horizons, we can't label episodes older than available data
        # max_age = 5000 min (~3.5 days) for all horizons to be safe
        max_age_minutes = 5000  # Bybit limit
        
        # Get unlabeled episodes ready for this horizon
        # min_age_minutes ensures we only try to label episodes old enough
        # max_age_minutes ensures we don't try to label episodes too old (no data available)
        episodes = self.db.get_unlabeled_episodes(
            horizon_minutes, 
            limit=self.cfg.batch_size,
            min_age_minutes=horizon_minutes,
            max_age_minutes=max_age_minutes
        )
        
        if not episodes:
            return result
        
        logger.info(f"Labeling {len(episodes)} episodes for horizon {horizon_minutes}m")
        
        for ep in episodes:
            result['processed_count'] += 1
            
            try:
                # Calculate MFE/MAE for BOTH sides
                mfe_long, mae_long, mfe_short, mae_short, label = self._calculate_mfe_mae_label(ep, horizon_minutes)
                
                if mfe_long is None:
                    result['skipped_count'] += 1
                    continue
                
                # Update episode with label and both-side MFE/MAE
                self.db.update_episode_label_bidirectional(
                    episode_id=ep.id,
                    horizon_minutes=horizon_minutes,
                    label=label,
                    mfe_long=mfe_long,
                    mae_long=mae_long,
                    mfe_short=mfe_short,
                    mae_short=mae_short
                )
                
                result['labeled_count'] += 1
                
                # Log interesting cases
                if label == "long" and mfe_long >= 20:
                    logger.info(f"🟢 {ep.symbol}: LONG opportunity MFE={mfe_long:.1f}% MAE={mae_long:.1f}%")
                elif label == "short" and mfe_short >= 20:
                    logger.info(f"🔴 {ep.symbol}: SHORT opportunity MFE={mfe_short:.1f}% MAE={mae_short:.1f}%")
                
            except Exception as e:
                logger.error(f"Error labeling episode {ep.id}: {e}")
                result['error_count'] += 1
        
        if result['labeled_count'] > 0:
            logger.info(
                f"Horizon {horizon_minutes}m: labeled={result['labeled_count']}, "
                f"skipped={result['skipped_count']}, errors={result['error_count']}"
            )
        
        return result
    
    def _calculate_mfe_mae_label(self, episode: Episode, horizon_minutes: int) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[str]]:
        """
        Calculate MFE/MAE for BOTH sides (direction-agnostic labeling)
        
        Returns: (mfe_long, mae_long, mfe_short, mae_short, label) or (None, None, None, None, None)
        
        Label is determined by which side was better:
        - "long" if LONG was profitable (mfe_long > mae_long * 1.5 AND mfe_long > mfe_short)
        - "short" if SHORT was profitable (mfe_short > mae_short * 1.5 AND mfe_short > mfe_long)
        - "neutral" if neither side was clearly better
        """
        symbol = episode.symbol
        entry_price = episode.entry_price
        entry_ts_ms = episode.timestamp_ms
        
        if not all([symbol, entry_price, entry_ts_ms]):
            return None, None, None, None, None
        
        # Calculate time range
        horizon_ms = horizon_minutes * 60 * 1000
        end_ts_ms = entry_ts_ms + horizon_ms
        
        # Fetch price data
        prices = self._get_prices(symbol, entry_ts_ms, end_ts_ms)
        
        if not prices or len(prices) < 2:
            return None, None, None, None, None
        
        # Calculate MFE/MAE for BOTH sides
        mfe_long = 0.0   # Max upward move (favorable for LONG)
        mae_long = 0.0   # Max downward move (adverse for LONG)
        mfe_short = 0.0  # Max downward move (favorable for SHORT)
        mae_short = 0.0  # Max upward move (adverse for SHORT)
        
        for p in prices:
            high = p.get('high', entry_price)
            low = p.get('low', entry_price)
            
            # For LONG position:
            up_move = (high - entry_price) / entry_price * 100  # Favorable
            down_move = (entry_price - low) / entry_price * 100  # Adverse
            
            mfe_long = max(mfe_long, up_move)
            mae_long = max(mae_long, down_move)
            
            # For SHORT position (inverse):
            mfe_short = max(mfe_short, down_move)  # Down is favorable
            mae_short = max(mae_short, up_move)    # Up is adverse
        
        # ========== DETERMINE BEST SIDE ==========
        # Calculate "quality" score for each side: MFE - MAE * penalty
        # A good trade has high MFE and low MAE
        
        min_mfe_threshold = 5.0  # Minimum MFE to consider a side "good"
        
        long_score = mfe_long - mae_long * 1.5 if mfe_long >= min_mfe_threshold else -100
        short_score = mfe_short - mae_short * 1.5 if mfe_short >= min_mfe_threshold else -100
        
        # Determine label
        if long_score > 0 and long_score > short_score:
            label = "long"
        elif short_score > 0 and short_score > long_score:
            label = "short"
        else:
            label = "neutral"
        
        return mfe_long, mae_long, mfe_short, mae_short, label
    
    def _get_prices(self, symbol: str, start_ms: int, end_ms: int) -> List[Dict]:
        """Get price data, using cache or fetching from API"""
        cache_key = f"{symbol}_{start_ms}_{end_ms}"
        
        if cache_key in self._price_cache:
            return self._price_cache[cache_key]
        
        try:
            # Fetch from Bybit
            klines = self.bybit.get_klines(symbol, interval="5", limit=500)
            
            if not klines:
                return []
            
            # Filter to time range and format
            prices = []
            for k in klines:
                ts = k.timestamp_ms
                if start_ms <= ts <= end_ms:
                    prices.append({
                        'timestamp_ms': ts,
                        'open': k.open,
                        'high': k.high,
                        'low': k.low,
                        'close': k.close,
                        'volume': k.volume
                    })
            
            # Cache for future use
            self._price_cache[cache_key] = prices
            
            # Limit cache size
            if len(self._price_cache) > 1000:
                # Remove oldest entries
                keys = list(self._price_cache.keys())[:500]
                for k in keys:
                    del self._price_cache[k]
            
            return prices
            
        except Exception as e:
            logger.debug(f"Error fetching prices for {symbol}: {e}")
            return []
    
    def get_labeling_stats(self) -> Dict[str, Any]:
        """Get current labeling statistics"""
        stats = {
            'total_episodes': 0,
            'labeled_by_horizon': {},
            'pending_by_horizon': {}
        }
        
        try:
            db_stats = self.db.get_statistics()
            stats['total_episodes'] = db_stats.get('total_episodes', 0)
            
            for horizon in self.cfg.horizons_minutes:
                stats['labeled_by_horizon'][horizon] = db_stats.get(f'labeled_{horizon}m', 0)
                stats['pending_by_horizon'][horizon] = stats['total_episodes'] - stats['labeled_by_horizon'][horizon]
                
        except Exception as e:
            logger.error(f"Error getting labeling stats: {e}")
        
        return stats


class SignalTracker:
    """
    Track open trading signals and update their outcomes
    
    Monitors signals sent to trading channel:
    - Check if TP or SL was hit
    - Track TTL expiration
    - Update database with results
    - Send notifications via callback
    """
    
    def __init__(self, db: Database, bybit: BybitAPI, 
                 on_signal_closed: Callable = None):
        self.db = db
        self.bybit = bybit
        self.on_signal_closed = on_signal_closed  # Callback for notifications
        
        self._price_cache: Dict[str, List[Dict]] = {}
    
    def tick(self) -> Dict[str, Any]:
        """Check and update open signals"""
        stats = {
            'checked': 0,
            'closed_tp': 0,
            'closed_sl': 0,
            'expired': 0,
            'still_open': 0,
            'errors': 0,
            'closed': 0
        }
        
        pending_signals = self.db.get_pending_signals(max_age_hours=48)
        
        for signal in pending_signals:
            stats['checked'] += 1
            
            try:
                result = self._check_signal(signal)
                
                if result == 'open':
                    stats['still_open'] += 1
                elif result == 'tp_hit':
                    stats['closed_tp'] += 1
                    stats['closed'] += 1
                elif result == 'sl_hit':
                    stats['closed_sl'] += 1
                    stats['closed'] += 1
                elif result == 'expired':
                    stats['expired'] += 1
                    stats['closed'] += 1
                    
            except Exception as e:
                logger.error(f"Error checking signal {signal.id}: {e}")
                stats['errors'] += 1
        
        if stats['checked'] > 0:
            logger.info(
                f"Signal tracking: checked={stats['checked']}, "
                f"tp={stats['closed_tp']}, sl={stats['closed_sl']}, "
                f"expired={stats['expired']}, open={stats['still_open']}"
            )
        
        return stats
    
    def _check_signal(self, signal) -> str:
        """
        Check if signal hit TP, SL, or expired
        
        Returns: 'open', 'tp_hit', 'sl_hit', 'expired'
        """
        symbol = signal.symbol
        entry_ts_ms = signal.timestamp_ms
        entry_price = signal.entry_price
        take_profit = signal.take_profit
        stop_loss = signal.stop_loss
        side = signal.side
        horizon_minutes = signal.horizon_minutes
        
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        
        # Check TTL
        ttl_ms = horizon_minutes * 60 * 1000
        if now_ms - entry_ts_ms > ttl_ms:
            # Expired - close with current price
            return self._close_signal_expired(signal)
        
        # Get prices since entry
        prices = self._get_prices(symbol, entry_ts_ms, now_ms)
        
        if not prices:
            return 'open'
        
        # Check if TP or SL hit
        tp_hit_time = None
        sl_hit_time = None
        
        for p in prices:
            high = p.get('high', entry_price)
            low = p.get('low', entry_price)
            ts = p.get('timestamp_ms', 0)
            
            if side == 'long':
                # TP hit when high >= take_profit
                if tp_hit_time is None and high >= take_profit:
                    tp_hit_time = ts
                # SL hit when low <= stop_loss
                if sl_hit_time is None and low <= stop_loss:
                    sl_hit_time = ts
            else:  # short
                # TP hit when low <= take_profit
                if tp_hit_time is None and low <= take_profit:
                    tp_hit_time = ts
                # SL hit when high >= stop_loss
                if sl_hit_time is None and high >= stop_loss:
                    sl_hit_time = ts
        
        # Determine result
        if tp_hit_time and sl_hit_time:
            # Both hit - which was first?
            if tp_hit_time <= sl_hit_time:
                result = 'tp_hit'
                exit_price = take_profit
            else:
                result = 'sl_hit'
                exit_price = stop_loss
        elif tp_hit_time:
            result = 'tp_hit'
            exit_price = take_profit
        elif sl_hit_time:
            result = 'sl_hit'
            exit_price = stop_loss
        else:
            return 'open'
        
        # Calculate actual PnL
        if side == 'long':
            actual_pnl = (exit_price - entry_price) / entry_price * 100
        else:
            actual_pnl = (entry_price - exit_price) / entry_price * 100
        
        # Update signal in database
        self.db.update_signal_outcome(
            signal_id=signal.id,
            outcome=result,
            exit_price=exit_price,
            actual_pnl=actual_pnl
        )
        
        logger.info(
            f"Signal {symbol} {side.upper()} closed: {result}, "
            f"PnL={actual_pnl:.2f}%"
        )
        
        # Call notification callback
        if self.on_signal_closed:
            try:
                self.on_signal_closed(signal, result, exit_price, actual_pnl)
            except Exception as e:
                logger.error(f"Error in signal closed callback: {e}")
        
        return result
    
    def _close_signal_expired(self, signal) -> str:
        """Close signal due to TTL expiration"""
        symbol = signal.symbol
        entry_price = signal.entry_price
        side = signal.side
        
        # Get current price
        try:
            tickers = self.bybit.get_tickers(category="linear", symbols=[symbol])
            if tickers:
                current_price = float(tickers[0].get('lastPrice', entry_price))
            else:
                current_price = entry_price
        except Exception:
            current_price = entry_price
        
        # Calculate actual PnL
        if side == 'long':
            actual_pnl = (current_price - entry_price) / entry_price * 100
        else:
            actual_pnl = (entry_price - current_price) / entry_price * 100
        
        # Update signal in database
        self.db.update_signal_outcome(
            signal_id=signal.id,
            outcome='expired',
            exit_price=current_price,
            actual_pnl=actual_pnl
        )
        
        logger.info(
            f"Signal {symbol} {side.upper()} TTL expired: "
            f"PnL={actual_pnl:.2f}%"
        )
        
        # Call notification callback
        if self.on_signal_closed:
            try:
                self.on_signal_closed(signal, 'expired', current_price, actual_pnl)
            except Exception as e:
                logger.error(f"Error in signal closed callback: {e}")
        
        return 'expired'
    
    def _get_prices(self, symbol: str, start_ms: int, end_ms: int) -> List[Dict]:
        """Get price data"""
        try:
            klines = self.bybit.get_klines(symbol, interval="5", limit=500)
            
            if not klines:
                return []
            
            prices = []
            for k in klines:
                ts = k.timestamp_ms
                if start_ms <= ts <= end_ms:
                    prices.append({
                        'timestamp_ms': ts,
                        'high': k.high,
                        'low': k.low,
                        'close': k.close
                    })
            
            return prices
            
        except Exception as e:
            logger.debug(f"Error fetching prices for {symbol}: {e}")
            return []
