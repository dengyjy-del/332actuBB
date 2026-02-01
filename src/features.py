"""
Feature calculation module - 35 features for ML models
"""
import logging
import numpy as np
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field, asdict

try:
    from .bybit_api import MarketData, Kline
except ImportError:
    from bybit_api import MarketData, Kline

logger = logging.getLogger(__name__)


@dataclass
class FeatureSet:
    """Complete feature set for a symbol at a point in time"""
    symbol: str
    timestamp_ms: int
    
    # Current price
    price: float = 0.0
    
    # Price changes (%)
    price_change_5m: float = 0.0
    price_change_15m: float = 0.0
    price_change_60m: float = 0.0
    price_change_120m: float = 0.0  # 2 hours
    price_change_240m: float = 0.0  # 4 hours
    price_change_480m: float = 0.0  # 8 hours
    price_change_1440m: float = 0.0  # 24 hours
    
    # Volume
    volume_24h_usd: float = 0.0
    volume_24h_normalized: float = 0.0  # volume / marketcap
    volume_spike_5m: float = 1.0  # vs 20-period MA
    volume_spike_15m: float = 1.0
    volume_spike_240m: float = 1.0  # 4 hour volume spike
    
    # Open Interest
    oi_usd: float = 0.0
    oi_normalized: float = 0.0  # OI / marketcap
    oi_change_5m: float = 0.0
    oi_change_15m: float = 0.0
    oi_change_60m: float = 0.0
    
    # Funding
    funding_rate: float = 0.0
    funding_rate_pct: float = 0.0  # * 100
    
    # CVD (Cumulative Volume Delta)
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
    imbalance: float = 0.5  # bid / (bid + ask)
    
    # Liquidations
    liquidations_long_15m: float = 0.0
    liquidations_short_15m: float = 0.0
    liq_normalized_long: float = 0.0  # / marketcap
    liq_normalized_short: float = 0.0
    
    # Buy/Sell ratio
    buy_sell_ratio: float = 1.0
    
    # Volatility
    volatility_15m: float = 0.0
    volatility_60m: float = 0.0
    atr_15m: float = 0.0  # Average True Range (15m)
    sigma_15m: float = 0.0  # Standard deviation of returns (15m)
    
    # Trends
    htf_trend: str = "neutral"  # up/down/neutral based on 240m
    market_regime: str = "neutral"  # trending/ranging/breakout
    
    # BTC correlation
    btc_corr_15m: float = 0.0
    btc_price_change_15m: float = 0.0
    
    # Fundamentals
    market_cap_usd: float = 0.0
    fdv_usd: float = 0.0
    
    # Advanced metrics
    poc_location: float = 0.5  # Point of Control location (0=low, 1=high)
    absorption_score: float = 0.0  # Absorption / stealth detection
    volume_rate: float = 0.0  # v/r = volume per price range
    delta_funding_1h: float = 0.0  # Change in funding rate over 1 hour
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)
    
    def to_vector(self) -> List[float]:
        """Convert to feature vector for ML"""
        return [
            self.price_change_5m,
            self.price_change_15m,
            self.price_change_60m,
            self.price_change_120m,
            self.price_change_240m,
            self.price_change_480m,
            self.price_change_1440m,
            self.volume_24h_normalized,
            self.volume_spike_5m,
            self.volume_spike_15m,
            self.volume_spike_240m,
            self.oi_normalized,
            self.oi_change_5m,
            self.oi_change_15m,
            self.oi_change_60m,
            self.funding_rate_pct,
            self.cvd_5m,
            self.cvd_60m,
            self.cvd_slope_30m,
            self.cvd_slope_60m,
            self.bid_depth_normalized,
            self.ask_depth_normalized,
            self.spread_pct,
            self.imbalance,
            self.liq_normalized_long,
            self.liq_normalized_short,
            self.buy_sell_ratio,
            self.volatility_15m,
            self.volatility_60m,
            1.0 if self.htf_trend == "up" else (-1.0 if self.htf_trend == "down" else 0.0),
            1.0 if self.market_regime == "trending" else (2.0 if self.market_regime == "breakout" else 0.0),
            self.btc_corr_15m,
            self.btc_price_change_15m,
            np.log10(self.market_cap_usd + 1) if self.market_cap_usd > 0 else 0.0,
            np.log10(self.fdv_usd + 1) if self.fdv_usd > 0 else 0.0,
            # Advanced metrics
            self.atr_15m,
            self.sigma_15m,
            self.poc_location,
            self.absorption_score,
            self.volume_rate,
            self.delta_funding_1h,
        ]


@dataclass
class FundamentalsData:
    """Fundamentals data for normalization"""
    symbol: str
    coingecko_id: Optional[str] = None
    market_cap_usd: Optional[float] = None
    fdv_usd: Optional[float] = None
    circulating_supply: Optional[float] = None
    total_supply: Optional[float] = None
    max_supply: Optional[float] = None
    volume_24h_usd: Optional[float] = None
    price_usd: Optional[float] = None
    market_cap_rank: Optional[int] = None


class FeatureCalculator:
    """Calculate features from market data and klines"""
    
    # Feature names for ML
    FEATURE_NAMES = [
        'price_change_5m', 'price_change_15m', 'price_change_60m',
        'price_change_120m', 'price_change_240m', 'price_change_480m', 'price_change_1440m',
        'volume_24h_normalized', 'volume_spike_5m', 'volume_spike_15m', 'volume_spike_240m',
        'oi_normalized', 'oi_change_5m', 'oi_change_15m', 'oi_change_60m',
        'funding_rate_pct',
        'cvd_5m', 'cvd_60m', 'cvd_slope_30m', 'cvd_slope_60m',
        'bid_depth_normalized', 'ask_depth_normalized', 'spread_pct', 'imbalance',
        'liq_normalized_long', 'liq_normalized_short',
        'buy_sell_ratio',
        'volatility_15m', 'volatility_60m',
        'htf_trend_encoded', 'market_regime_encoded',
        'btc_corr_15m', 'btc_price_change_15m',
        'log_market_cap', 'log_fdv',
        # Advanced metrics
        'atr_15m', 'sigma_15m', 'poc_location',
        'absorption_score', 'volume_rate', 'delta_funding_1h'
    ]
    
    def __init__(self):
        self._btc_klines: Optional[List[Kline]] = None
    
    def set_btc_klines(self, klines: List[Kline]):
        """Set BTC klines for correlation calculation"""
        self._btc_klines = klines
    
    def calculate(self, symbol: str, market_data: MarketData, 
                  klines: List[Kline], fundamentals: Optional[FundamentalsData] = None,
                  orderbook: Optional[Dict] = None,
                  oi_history: Optional[List[Dict]] = None) -> Optional[FeatureSet]:
        """
        Calculate all features for a symbol
        
        Args:
            symbol: Trading symbol (e.g., "BTCUSDT")
            market_data: Current market data from Bybit
            klines: Historical klines (5-min candles)
            fundamentals: Optional fundamentals data (market cap, fdv, etc.)
            orderbook: Optional orderbook data
            oi_history: Optional historical OI data [{open_interest, timestamp_ms}, ...]
            
        Returns:
            FeatureSet with all calculated features, or None if insufficient data
        """
        if not klines or len(klines) < 20:
            return None
        
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        
        # Get market cap for normalization
        market_cap = 0.0
        fdv = 0.0
        if fundamentals:
            market_cap = fundamentals.market_cap_usd or 0.0
            fdv = fundamentals.fdv_usd or 0.0
        
        # Fallback: estimate from OI value if no fundamentals
        if market_cap == 0 and market_data.open_interest_value > 0:
            # Rough estimate: OI is typically 0.5-5% of market cap
            market_cap = market_data.open_interest_value * 20
        
        features = FeatureSet(
            symbol=symbol,
            timestamp_ms=now_ms,
            price=market_data.last_price,
            market_cap_usd=market_cap,
            fdv_usd=fdv
        )
        
        # Price changes
        self._calc_price_changes(features, klines)
        
        # Volume
        self._calc_volume_features(features, market_data, klines, market_cap)
        
        # Open Interest - используем исторические данные OI
        self._calc_oi_features(features, market_data, klines, market_cap, oi_history)
        
        # Funding
        features.funding_rate = market_data.funding_rate
        features.funding_rate_pct = market_data.funding_rate * 100
        
        # CVD
        self._calc_cvd_features(features, klines)
        
        # Orderbook
        self._calc_orderbook_features(features, market_data, orderbook, market_cap)
        
        # Liquidations
        self._calc_liquidation_features(features, market_data, market_cap)
        
        # Buy/Sell ratio (Long/Short ratio)
        # buy_ratio = longs, sell_ratio = shorts
        # buy_sell_ratio > 1 = more longs, < 1 = more shorts
        if market_data.buy_ratio > 0 and market_data.sell_ratio > 0:
            features.buy_sell_ratio = market_data.buy_ratio / market_data.sell_ratio
        else:
            # Default 0.5/0.5 means no data available - keep default ratio of 1.0
            pass
        
        # Volatility
        self._calc_volatility(features, klines)
        
        # Advanced metrics (POC, absorption, v/r, delta_funding)
        self._calc_advanced_metrics(features, market_data, klines)
        
        # Trends
        self._calc_trends(features, klines)
        
        # BTC correlation
        self._calc_btc_correlation(features, klines)
        
        return features
    
    def _calc_price_changes(self, features: FeatureSet, klines: List[Kline]):
        """
        Calculate price changes for different timeframes
        
        Note: We have 5-minute candles, so:
        - 5m: 1 candle
        - 15m: 3 candles
        - 60m: 12 candles
        - 120m: 24 candles (2 hours)
        - 240m: 48 candles (4 hours)
        - 480m: 96 candles (8 hours)
        - 1440m: 288 candles (24 hours)
        """
        if not klines or len(klines) < 2:
            return
        
        current_price = klines[-1].close
        if current_price <= 0:
            return
        
        # 5m - change from previous candle close
        if len(klines) >= 2 and klines[-2].close > 0:
            features.price_change_5m = ((current_price - klines[-2].close) / klines[-2].close) * 100
        
        # 15m - 3 candles ago
        if len(klines) >= 4 and klines[-4].close > 0:
            features.price_change_15m = ((current_price - klines[-4].close) / klines[-4].close) * 100
        
        # 60m - 12 candles ago
        if len(klines) >= 13 and klines[-13].close > 0:
            features.price_change_60m = ((current_price - klines[-13].close) / klines[-13].close) * 100
        
        # 120m - 24 candles ago (2 hours)
        if len(klines) >= 25 and klines[-25].close > 0:
            features.price_change_120m = ((current_price - klines[-25].close) / klines[-25].close) * 100
        
        # 240m - 48 candles ago (4 hours)
        if len(klines) >= 49 and klines[-49].close > 0:
            features.price_change_240m = ((current_price - klines[-49].close) / klines[-49].close) * 100
        
        # 480m - 96 candles ago (8 hours)
        if len(klines) >= 97 and klines[-97].close > 0:
            features.price_change_480m = ((current_price - klines[-97].close) / klines[-97].close) * 100
        
        # 1440m - 288 candles ago (24 hours)
        if len(klines) >= 289 and klines[-289].close > 0:
            features.price_change_1440m = ((current_price - klines[-289].close) / klines[-289].close) * 100
        elif len(klines) >= 97:
            # Use oldest available if not enough data for 24h
            features.price_change_1440m = ((current_price - klines[0].close) / klines[0].close) * 100
    
    def _calc_volume_features(self, features: FeatureSet, market_data: MarketData,
                              klines: List[Kline], market_cap: float):
        """Calculate volume-related features"""
        features.volume_24h_usd = market_data.turnover_24h
        
        # Normalized volume (volume / market cap)
        if market_cap > 0:
            features.volume_24h_normalized = market_data.turnover_24h / market_cap
        
        # Volume spikes - сравнение текущего объема со средним
        # Используем turnover (в USD) для более точного сравнения
        # Свечи 5-минутные
        if len(klines) >= 21:
            # Средний объем за предыдущие 20 свечей (исключая текущую)
            historical_volumes = [k.turnover for k in klines[-21:-1]]
            avg_volume = np.mean(historical_volumes) if historical_volumes else 0
            
            if avg_volume > 0:
                # volume_spike_5m: объем последней свечи vs средний
                features.volume_spike_5m = klines[-1].turnover / avg_volume
                
                # volume_spike_15m: средний объем последних 3 свечей vs исторический средний
                if len(klines) >= 4:
                    recent_15m_total = sum(k.turnover for k in klines[-3:])
                    historical_15m_avg = avg_volume * 3
                    features.volume_spike_15m = recent_15m_total / historical_15m_avg if historical_15m_avg > 0 else 1.0
                
                # volume_spike_240m: объем за 4 часа (48 свечей) vs исторический средний за 4 часа
                if len(klines) >= 97:
                    # Объем за последние 48 свечей (4 часа)
                    recent_240m_total = sum(k.turnover for k in klines[-48:])
                    # Средний объем за предыдущие 48 свечей (4 часа до этого)
                    prev_240m_total = sum(k.turnover for k in klines[-96:-48])
                    features.volume_spike_240m = recent_240m_total / prev_240m_total if prev_240m_total > 0 else 1.0
                elif len(klines) >= 49:
                    # Если меньше данных, сравниваем с средним
                    recent_240m_total = sum(k.turnover for k in klines[-48:])
                    historical_240m_avg = avg_volume * 48
                    features.volume_spike_240m = recent_240m_total / historical_240m_avg if historical_240m_avg > 0 else 1.0
    
    def _calc_oi_features(self, features: FeatureSet, market_data: MarketData,
                          klines: List[Kline], market_cap: float,
                          oi_history: Optional[List[Dict]] = None):
        """
        Calculate Open Interest features using real historical OI data
        
        Args:
            features: FeatureSet to populate
            market_data: Current market data
            klines: Historical price klines
            market_cap: Market capitalization for normalization
            oi_history: Historical OI data [{open_interest, timestamp_ms}, ...] sorted by time asc
                        Note: open_interest is in contracts (not USD)
        """
        features.oi_usd = market_data.open_interest_value
        
        # Normalized OI
        if market_cap > 0:
            features.oi_normalized = market_data.open_interest_value / market_cap
        
        # OI changes from historical data
        # ВАЖНО: используем open_interest (количество контрактов), а не open_interest_value (USD)
        # потому что API истории возвращает количество контрактов
        if oi_history and len(oi_history) >= 2:
            # Текущий OI в контрактах (не в USD!)
            current_oi = market_data.open_interest
            if current_oi <= 0 and oi_history:
                # Fallback to latest from history
                current_oi = oi_history[-1]['open_interest']
            
            if current_oi <= 0:
                return
            
            # oi_history отсортирован по времени возрастанию (старые -> новые)
            # Каждая запись соответствует 5-минутному интервалу
            
            # 5m change: сравнение с 1 записью назад (5 минут)
            if len(oi_history) >= 2:
                oi_5m_ago = oi_history[-2]['open_interest']
                if oi_5m_ago > 0:
                    features.oi_change_5m = ((current_oi - oi_5m_ago) / oi_5m_ago) * 100
            
            # 15m change: сравнение с 3 записями назад (15 минут)
            if len(oi_history) >= 4:
                oi_15m_ago = oi_history[-4]['open_interest']
                if oi_15m_ago > 0:
                    features.oi_change_15m = ((current_oi - oi_15m_ago) / oi_15m_ago) * 100
            
            # 60m change: сравнение с 12 записями назад (60 минут)
            if len(oi_history) >= 13:
                oi_60m_ago = oi_history[-13]['open_interest']
                if oi_60m_ago > 0:
                    features.oi_change_60m = ((current_oi - oi_60m_ago) / oi_60m_ago) * 100
            elif len(oi_history) >= 4 and features.oi_change_15m != 0:
                # Если истории на 60m недостаточно, но есть 15m - экстраполируем
                features.oi_change_60m = features.oi_change_15m * 4
    
    def _calc_cvd_features(self, features: FeatureSet, klines: List[Kline]):
        """Calculate CVD (Cumulative Volume Delta) features"""
        if len(klines) < 12:
            return
        
        # Estimate CVD from price direction and volume
        # Positive candle = buy volume, negative = sell volume
        cvd_values = []
        cumulative = 0.0
        
        for k in klines:
            if k.close >= k.open:
                delta = k.volume  # Buy
            else:
                delta = -k.volume  # Sell
            cumulative += delta
            cvd_values.append(cumulative)
        
        if cvd_values:
            # Normalize CVD
            max_abs_cvd = max(abs(min(cvd_values)), abs(max(cvd_values))) or 1.0
            
            # 5m CVD (latest)
            features.cvd_5m = cvd_values[-1] / max_abs_cvd if cvd_values else 0.0
            
            # 60m CVD (last 12 candles sum)
            if len(cvd_values) >= 12:
                features.cvd_60m = (cvd_values[-1] - cvd_values[-12]) / max_abs_cvd
            
            # CVD slope (linear regression proxy)
            if len(cvd_values) >= 6:
                # 30m slope
                features.cvd_slope_30m = (cvd_values[-1] - cvd_values[-6]) / 6 / max_abs_cvd
            
            if len(cvd_values) >= 12:
                # 60m slope
                features.cvd_slope_60m = (cvd_values[-1] - cvd_values[-12]) / 12 / max_abs_cvd
    
    def _calc_orderbook_features(self, features: FeatureSet, market_data: MarketData,
                                  orderbook: Optional[Dict], market_cap: float):
        """Calculate orderbook features"""
        if orderbook:
            features.bid_depth_usd = orderbook.get('bid_depth_usd', 0)
            features.ask_depth_usd = orderbook.get('ask_depth_usd', 0)
            features.spread_pct = orderbook.get('spread_pct', 0)
            features.imbalance = orderbook.get('imbalance', 0.5)
        else:
            # Estimate from market data
            features.bid_depth_usd = market_data.bid_size * market_data.best_bid
            features.ask_depth_usd = market_data.ask_size * market_data.best_ask
            
            if market_data.best_bid > 0:
                features.spread_pct = ((market_data.best_ask - market_data.best_bid) / market_data.best_bid) * 100
            
            total_depth = features.bid_depth_usd + features.ask_depth_usd
            if total_depth > 0:
                features.imbalance = features.bid_depth_usd / total_depth
        
        # Normalized depths
        if market_cap > 0:
            features.bid_depth_normalized = features.bid_depth_usd / market_cap
            features.ask_depth_normalized = features.ask_depth_usd / market_cap
    
    def _calc_liquidation_features(self, features: FeatureSet, market_data: MarketData,
                                    market_cap: float):
        """Calculate liquidation features"""
        features.liquidations_long_15m = market_data.liq_long_usd
        features.liquidations_short_15m = market_data.liq_short_usd
        
        if market_cap > 0:
            features.liq_normalized_long = market_data.liq_long_usd / market_cap
            features.liq_normalized_short = market_data.liq_short_usd / market_cap
    
    def _calc_volatility(self, features: FeatureSet, klines: List[Kline]):
        """Calculate volatility features including ATR and sigma"""
        if len(klines) < 4:
            return
        
        # 15-min volatility (3 candles)
        returns_15m = []
        if len(klines) >= 4:
            for i in range(-3, 0):
                if klines[i-1].close > 0:
                    ret = (klines[i].close - klines[i-1].close) / klines[i-1].close
                    returns_15m.append(ret)
            if returns_15m:
                features.volatility_15m = np.std(returns_15m) * 100
                features.sigma_15m = np.std(returns_15m) * 100  # Same as volatility
        
        # 60-min volatility (12 candles)
        if len(klines) >= 13:
            returns_60m = []
            for i in range(-12, 0):
                if klines[i-1].close > 0:
                    ret = (klines[i].close - klines[i-1].close) / klines[i-1].close
                    returns_60m.append(ret)
            if returns_60m:
                features.volatility_60m = np.std(returns_60m) * 100
        
        # ATR 15m (Average True Range over 3 candles)
        if len(klines) >= 4:
            true_ranges = []
            for i in range(-3, 0):
                k = klines[i]
                k_prev = klines[i-1]
                # True Range = max(high - low, abs(high - prev_close), abs(low - prev_close))
                tr1 = k.high - k.low
                tr2 = abs(k.high - k_prev.close)
                tr3 = abs(k.low - k_prev.close)
                true_range = max(tr1, tr2, tr3)
                true_ranges.append(true_range)
            
            if true_ranges and klines[-1].close > 0:
                atr = np.mean(true_ranges)
                # Normalize ATR as percentage of price
                features.atr_15m = (atr / klines[-1].close) * 100
    
    def _calc_advanced_metrics(self, features: FeatureSet, market_data: MarketData,
                                klines: List[Kline]):
        """
        Calculate advanced trading metrics:
        - POC (Point of Control) location
        - Absorption score (detecting stealth accumulation/distribution)
        - Volume Rate (v/r)
        - Delta funding 1h (change in funding rate)
        """
        if not klines or len(klines) < 3:
            return
        
        # === POC Location (Point of Control) ===
        # POC is the price level with highest volume
        # Location: 0 = POC at session low, 1 = POC at session high
        # Use last 12 candles (1 hour) for POC calculation
        poc_candles = klines[-12:] if len(klines) >= 12 else klines
        
        # Find the candle with highest volume - that's our POC approximation
        max_volume = 0
        poc_price = 0
        session_high = max(k.high for k in poc_candles)
        session_low = min(k.low for k in poc_candles)
        
        for k in poc_candles:
            if k.volume > max_volume:
                max_volume = k.volume
                poc_price = (k.high + k.low + k.close) / 3  # VWAP approximation
        
        if session_high > session_low:
            features.poc_location = (poc_price - session_low) / (session_high - session_low)
        
        # === Absorption Score ===
        # Detects when large volume doesn't move price much (stealth activity)
        # High absorption = large volume but small price move (accumulation/distribution)
        # Score = volume_normalized / price_change_normalized
        
        if len(klines) >= 3:
            recent_volume = sum(k.turnover for k in klines[-3:])
            avg_volume = np.mean([k.turnover for k in klines[:-3]]) if len(klines) > 3 else recent_volume
            
            price_range = abs(klines[-1].close - klines[-3].close)
            avg_price = (klines[-1].close + klines[-3].close) / 2
            
            if avg_volume > 0 and avg_price > 0:
                volume_ratio = recent_volume / avg_volume if avg_volume > 0 else 1.0
                price_move_pct = (price_range / avg_price) * 100
                
                # High volume + low price move = absorption
                if price_move_pct > 0.01:  # Minimum threshold
                    features.absorption_score = volume_ratio / price_move_pct
                else:
                    # Price barely moved but there's volume = high absorption
                    features.absorption_score = volume_ratio * 10 if volume_ratio > 1 else 0
        
        # === Volume Rate (v/r) ===
        # Volume per price range - indicates how much volume traded per % move
        if len(klines) >= 3:
            recent_candles = klines[-3:]
            total_volume = sum(k.turnover for k in recent_candles)
            price_range_pct = 0
            
            for k in recent_candles:
                if k.low > 0:
                    candle_range = ((k.high - k.low) / k.low) * 100
                    price_range_pct += candle_range
            
            if price_range_pct > 0:
                features.volume_rate = total_volume / price_range_pct
        
        # === Delta Funding 1h ===
        # Change in funding rate over last hour
        # This requires tracking previous funding rates
        # For now, we'll use the current funding rate's magnitude as a proxy
        # In a full implementation, you'd store historical funding rates
        
        # Current funding rate is stored in market_data.funding_rate
        # We'll estimate delta based on funding rate deviation from typical 0.01% (8h rate)
        typical_funding = 0.0001  # 0.01% per 8h = ~0.00125% per hour
        features.delta_funding_1h = market_data.funding_rate - typical_funding
    
    def _calc_trends(self, features: FeatureSet, klines: List[Kline]):
        """Calculate trend features"""
        if len(klines) < 48:
            return
        
        # HTF trend (based on 240m / 4h)
        if len(klines) >= 48:
            price_48_ago = klines[-48].close
            current_price = klines[-1].close
            
            if price_48_ago > 0:
                change_4h = ((current_price - price_48_ago) / price_48_ago) * 100
                
                if change_4h > 2.0:
                    features.htf_trend = "up"
                elif change_4h < -2.0:
                    features.htf_trend = "down"
                else:
                    features.htf_trend = "neutral"
        
        # Market regime
        if len(klines) >= 20:
            # Calculate ATR-like measure
            ranges = []
            for k in klines[-20:]:
                ranges.append(k.high - k.low)
            
            avg_range = np.mean(ranges)
            recent_range = np.mean([k.high - k.low for k in klines[-5:]])
            
            # Recent price movement
            price_move = abs(features.price_change_15m)
            
            if recent_range > avg_range * 1.5 and price_move > 3.0:
                features.market_regime = "breakout"
            elif features.volatility_15m > 1.0:
                features.market_regime = "trending"
            else:
                features.market_regime = "ranging"
    
    def _calc_btc_correlation(self, features: FeatureSet, klines: List[Kline]):
        """Calculate BTC correlation"""
        if not self._btc_klines or len(self._btc_klines) < 12 or len(klines) < 12:
            return
        
        # BTC price change
        if len(self._btc_klines) >= 3:
            btc_current = self._btc_klines[-1].close
            btc_past = self._btc_klines[-3].close
            if btc_past > 0:
                features.btc_price_change_15m = ((btc_current - btc_past) / btc_past) * 100
        
        # Correlation
        try:
            min_len = min(len(klines), len(self._btc_klines), 15)
            
            symbol_returns = []
            btc_returns = []
            
            for i in range(-min_len + 1, 0):
                if klines[i-1].close > 0 and self._btc_klines[i-1].close > 0:
                    symbol_ret = (klines[i].close - klines[i-1].close) / klines[i-1].close
                    btc_ret = (self._btc_klines[i].close - self._btc_klines[i-1].close) / self._btc_klines[i-1].close
                    symbol_returns.append(symbol_ret)
                    btc_returns.append(btc_ret)
            
            if len(symbol_returns) >= 5:
                # Check for zero variance (all same values) to avoid numpy warning
                symbol_std = np.std(symbol_returns)
                btc_std = np.std(btc_returns)
                
                if symbol_std > 1e-10 and btc_std > 1e-10:
                    # Suppress numpy warnings for edge cases
                    with np.errstate(divide='ignore', invalid='ignore'):
                        corr = np.corrcoef(symbol_returns, btc_returns)[0, 1]
                    if not np.isnan(corr) and not np.isinf(corr):
                        features.btc_corr_15m = float(corr)
        except Exception:
            pass
    
    def features_to_vector(self, features: FeatureSet) -> List[float]:
        """Convert FeatureSet to vector for ML"""
        return features.to_vector()
    
    @staticmethod
    def get_feature_names() -> List[str]:
        """Get list of feature names"""
        return FeatureCalculator.FEATURE_NAMES.copy()
