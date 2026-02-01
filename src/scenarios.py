"""
Scenario detection and signal scoring module
"""
import logging
from enum import Enum
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

try:
    from .features import FeatureSet
    from .config import Config
except ImportError:
    from features import FeatureSet
    from config import Config

logger = logging.getLogger(__name__)


class Scenario(Enum):
    """Trading scenario types"""
    PUMP_START = "pump_start"
    PUMP_OVERHEAT = "pump_overheat"
    SILENT_ACCUMULATION = "silent_accumulation"
    SILENT_DISTRIBUTION = "silent_distribution"
    DUMP_START = "dump_start"
    DUMP_OVERHEAT = "dump_overheat"
    SHORT_SQUEEZE_RISK = "short_squeeze_risk"
    LIQUIDATION_CASCADE = "liquidation_cascade"
    BREAKOUT_UP = "breakout_up"
    BREAKOUT_DOWN = "breakout_down"
    NONE = "none"


class Side(Enum):
    """Trading side"""
    LONG = "long"
    SHORT = "short"
    NONE = "none"


@dataclass
class ScenarioScore:
    """Score for a specific scenario"""
    scenario: Scenario
    score: float
    side: Side
    components: Dict[str, float]
    reason: str


@dataclass
class SignalCandidate:
    """Candidate signal for potential trade"""
    symbol: str
    timestamp_ms: int
    scenario: Scenario
    side: Side
    score: float
    
    entry_price: float
    
    # Suggested levels (can be overridden by ML)
    suggested_tp_pct: float
    suggested_sl_pct: float
    suggested_horizon_minutes: int
    
    # Feature snapshot
    features: FeatureSet
    
    # Score components
    components: Dict[str, float]
    reason: str


def _clamp(value: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    """Clamp value to range"""
    return max(min_val, min(max_val, value))


def _score_pump_start(f: FeatureSet) -> ScenarioScore:
    """
    PUMP_START: Early upward momentum with volume confirmation
    
    Signals:
    - Price moving up on short timeframes
    - Volume spike
    - Positive funding (or neutral, not extreme negative)
    - OI increasing (new positions opening)
    - Orderbook imbalance favoring buys
    """
    components = {}
    
    # Price momentum (0-0.3)
    price_score = 0.0
    if f.price_change_5m > 1.0:  # At least 1% move
        price_score = min(0.3, f.price_change_5m / 10.0)
    components['price'] = price_score
    
    # Volume confirmation (0-0.25)
    vol_score = 0.0
    if f.volume_spike_5m > 2.0:
        vol_score = min(0.25, (f.volume_spike_5m - 1) / 10.0)
    components['volume'] = vol_score
    
    # OI increasing (0-0.2)
    oi_score = 0.0
    if f.oi_change_5m > 1.0:
        oi_score = min(0.2, f.oi_change_5m / 20.0)
    components['oi'] = oi_score
    
    # Orderbook imbalance (0-0.15)
    ob_score = 0.0
    if f.imbalance > 0.55:  # More bids than asks
        ob_score = min(0.15, (f.imbalance - 0.5) * 3)
    components['orderbook'] = ob_score
    
    # Funding not extreme negative (penalty)
    funding_penalty = 0.0
    if f.funding_rate_pct < -0.05:  # Very negative funding
        funding_penalty = min(0.2, abs(f.funding_rate_pct) * 2)
    components['funding_penalty'] = -funding_penalty
    
    # Trend alignment bonus
    trend_bonus = 0.0
    if f.htf_trend == "up":
        trend_bonus = 0.1
    components['trend'] = trend_bonus
    
    total = sum(components.values())
    
    return ScenarioScore(
        scenario=Scenario.PUMP_START,
        score=_clamp(total),
        side=Side.LONG,
        components=components,
        reason=f"price_5m={f.price_change_5m:.2f}%, vol_spike={f.volume_spike_5m:.1f}x"
    )


def _score_dump_start(f: FeatureSet) -> ScenarioScore:
    """
    DUMP_START: Early downward momentum with volume confirmation
    
    Signals:
    - Price moving down on short timeframes
    - Volume spike
    - Negative or extreme positive funding
    - OI changes (could be increasing or decreasing)
    - Orderbook imbalance favoring sells
    """
    components = {}
    
    # Price momentum (0-0.3)
    price_score = 0.0
    if f.price_change_5m < -1.0:
        price_score = min(0.3, abs(f.price_change_5m) / 10.0)
    components['price'] = price_score
    
    # Volume confirmation (0-0.25)
    vol_score = 0.0
    if f.volume_spike_5m > 2.0:
        vol_score = min(0.25, (f.volume_spike_5m - 1) / 10.0)
    components['volume'] = vol_score
    
    # OI (0-0.2)
    oi_score = 0.0
    if abs(f.oi_change_5m) > 1.0:
        oi_score = min(0.2, abs(f.oi_change_5m) / 20.0)
    components['oi'] = oi_score
    
    # Orderbook imbalance (0-0.15)
    ob_score = 0.0
    if f.imbalance < 0.45:  # More asks than bids
        ob_score = min(0.15, (0.5 - f.imbalance) * 3)
    components['orderbook'] = ob_score
    
    # High funding rate bonus (crowded longs)
    funding_bonus = 0.0
    if f.funding_rate_pct > 0.05:
        funding_bonus = min(0.1, f.funding_rate_pct * 1)
    components['funding'] = funding_bonus
    
    # Trend alignment
    trend_bonus = 0.0
    if f.htf_trend == "down":
        trend_bonus = 0.1
    components['trend'] = trend_bonus
    
    total = sum(components.values())
    
    return ScenarioScore(
        scenario=Scenario.DUMP_START,
        score=_clamp(total),
        side=Side.SHORT,
        components=components,
        reason=f"price_5m={f.price_change_5m:.2f}%, vol_spike={f.volume_spike_5m:.1f}x"
    )


def _score_silent_accumulation(f: FeatureSet) -> ScenarioScore:
    """
    SILENT_ACCUMULATION: Smart money accumulating before move
    
    Signals:
    - Price stable or slightly up
    - Volume elevated but not spiking
    - OI increasing steadily
    - Strong bid side (accumulation)
    - Low volatility
    """
    components = {}
    
    # Price stable/slightly up (0-0.2)
    price_score = 0.0
    if -1.0 < f.price_change_60m < 3.0 and f.price_change_5m > -0.5:
        price_score = 0.2
    components['price'] = price_score
    
    # Elevated volume (0-0.2)
    vol_score = 0.0
    if 1.5 < f.volume_spike_15m < 4.0:  # Elevated but not crazy
        vol_score = 0.2
    components['volume'] = vol_score
    
    # OI increasing (0-0.25)
    oi_score = 0.0
    if f.oi_change_60m > 2.0:
        oi_score = min(0.25, f.oi_change_60m / 15.0)
    components['oi'] = oi_score
    
    # Strong bid side (0-0.2)
    ob_score = 0.0
    if f.imbalance > 0.55:
        ob_score = min(0.2, (f.imbalance - 0.5) * 4)
    components['orderbook'] = ob_score
    
    # Low volatility (0-0.15)
    volatility_score = 0.0
    if f.volatility_15m < 1.0:
        volatility_score = 0.15
    elif f.volatility_15m < 2.0:
        volatility_score = 0.1
    components['low_vol'] = volatility_score
    
    total = sum(components.values())
    
    return ScenarioScore(
        scenario=Scenario.SILENT_ACCUMULATION,
        score=_clamp(total),
        side=Side.LONG,
        components=components,
        reason=f"oi_60m={f.oi_change_60m:.1f}%, imbalance={f.imbalance:.2f}"
    )


def _score_silent_distribution(f: FeatureSet) -> ScenarioScore:
    """
    SILENT_DISTRIBUTION: Smart money distributing before drop
    
    Signals:
    - Price stable or slightly down
    - Volume elevated
    - OI decreasing or stable
    - Weak bid side (distribution)
    - Rising funding (crowded longs)
    """
    components = {}
    
    # Price stable/slightly down (0-0.2)
    price_score = 0.0
    if -3.0 < f.price_change_60m < 1.0 and f.price_change_5m < 0.5:
        price_score = 0.2
    components['price'] = price_score
    
    # Elevated volume (0-0.2)
    vol_score = 0.0
    if f.volume_spike_15m > 1.5:
        vol_score = min(0.2, f.volume_spike_15m / 10.0)
    components['volume'] = vol_score
    
    # OI not growing much (0-0.2)
    oi_score = 0.0
    if f.oi_change_60m < 1.0:
        oi_score = 0.2
    components['oi'] = oi_score
    
    # Weak bid side (0-0.2)
    ob_score = 0.0
    if f.imbalance < 0.45:
        ob_score = min(0.2, (0.5 - f.imbalance) * 4)
    components['orderbook'] = ob_score
    
    # High funding (0-0.2)
    funding_score = 0.0
    if f.funding_rate_pct > 0.03:
        funding_score = min(0.2, f.funding_rate_pct * 2)
    components['funding'] = funding_score
    
    total = sum(components.values())
    
    return ScenarioScore(
        scenario=Scenario.SILENT_DISTRIBUTION,
        score=_clamp(total),
        side=Side.SHORT,
        components=components,
        reason=f"oi_60m={f.oi_change_60m:.1f}%, funding={f.funding_rate_pct:.3f}%"
    )


def _score_short_squeeze_risk(f: FeatureSet) -> ScenarioScore:
    """
    SHORT_SQUEEZE_RISK: Potential squeeze of short positions
    
    Signals:
    - Very negative funding (crowded shorts)
    - Price starting to move up
    - High short liquidations
    - Strong bid side
    """
    components = {}
    
    # Very negative funding (0-0.3)
    funding_score = 0.0
    if f.funding_rate_pct < -0.03:
        funding_score = min(0.3, abs(f.funding_rate_pct) * 3)
    components['funding'] = funding_score
    
    # Price uptick (0-0.25)
    price_score = 0.0
    if f.price_change_5m > 0.5:
        price_score = min(0.25, f.price_change_5m / 5.0)
    components['price'] = price_score
    
    # Short liquidations (0-0.25)
    liq_score = 0.0
    if f.liq_normalized_short > 0:
        liq_score = min(0.25, f.liq_normalized_short * 100)
    components['liquidations'] = liq_score
    
    # Strong bid (0-0.2)
    ob_score = 0.0
    if f.imbalance > 0.55:
        ob_score = min(0.2, (f.imbalance - 0.5) * 4)
    components['orderbook'] = ob_score
    
    total = sum(components.values())
    
    return ScenarioScore(
        scenario=Scenario.SHORT_SQUEEZE_RISK,
        score=_clamp(total),
        side=Side.LONG,
        components=components,
        reason=f"funding={f.funding_rate_pct:.3f}%, liq_short_norm={f.liq_normalized_short:.4f}"
    )


def _score_liquidation_cascade(f: FeatureSet) -> ScenarioScore:
    """
    LIQUIDATION_CASCADE: Cascading liquidations driving price
    
    Signals:
    - Large liquidations on one side
    - Strong momentum in opposite direction
    - Volume spike
    """
    components = {}
    
    # Determine dominant liquidation side
    long_liq = f.liq_normalized_long
    short_liq = f.liq_normalized_short
    
    side = Side.SHORT if long_liq > short_liq else Side.LONG
    dominant_liq = max(long_liq, short_liq)
    
    # Liquidation score (0-0.35)
    liq_score = 0.0
    if dominant_liq > 0:
        liq_score = min(0.35, dominant_liq * 100)
    components['liquidations'] = liq_score
    
    # Momentum aligned with liquidations (0-0.3)
    momentum_score = 0.0
    if side == Side.SHORT and f.price_change_5m < -1.0:
        momentum_score = min(0.3, abs(f.price_change_5m) / 10.0)
    elif side == Side.LONG and f.price_change_5m > 1.0:
        momentum_score = min(0.3, f.price_change_5m / 10.0)
    components['momentum'] = momentum_score
    
    # Volume spike (0-0.25)
    vol_score = 0.0
    if f.volume_spike_5m > 3.0:
        vol_score = min(0.25, (f.volume_spike_5m - 1) / 15.0)
    components['volume'] = vol_score
    
    total = sum(components.values())
    
    return ScenarioScore(
        scenario=Scenario.LIQUIDATION_CASCADE,
        score=_clamp(total),
        side=side,
        components=components,
        reason=f"liq_dom={dominant_liq:.4f}, side={side.value}"
    )


def _score_breakout(f: FeatureSet) -> ScenarioScore:
    """
    BREAKOUT: Strong directional move breaking out of range
    
    Signals:
    - Breakout regime detected
    - Volume spike
    - OI increasing
    """
    components = {}
    
    # Regime is breakout (0-0.3)
    regime_score = 0.3 if f.market_regime == "breakout" else 0.0
    components['regime'] = regime_score
    
    # Direction
    if f.price_change_15m > 3.0:
        side = Side.LONG
        price_score = min(0.3, f.price_change_15m / 15.0)
    elif f.price_change_15m < -3.0:
        side = Side.SHORT
        price_score = min(0.3, abs(f.price_change_15m) / 15.0)
    else:
        side = Side.NONE
        price_score = 0.0
    components['price'] = price_score
    
    # Volume (0-0.25)
    vol_score = 0.0
    if f.volume_spike_15m > 2.0:
        vol_score = min(0.25, (f.volume_spike_15m - 1) / 10.0)
    components['volume'] = vol_score
    
    # OI (0-0.15)
    oi_score = 0.0
    if f.oi_change_15m > 2.0:
        oi_score = min(0.15, f.oi_change_15m / 15.0)
    components['oi'] = oi_score
    
    total = sum(components.values())
    
    scenario = Scenario.BREAKOUT_UP if side == Side.LONG else Scenario.BREAKOUT_DOWN
    
    return ScenarioScore(
        scenario=scenario,
        score=_clamp(total),
        side=side,
        components=components,
        reason=f"price_15m={f.price_change_15m:.2f}%, regime={f.market_regime}"
    )


class ScenarioDetector:
    """Detects trading scenarios from features"""
    
    def __init__(self, config: Optional[Config] = None, min_score: float = 0.5):
        self.config = config
        self.score_threshold = min_score
        if config:
            self.score_threshold = config.signals.score_threshold
    
    def detect(self, features: FeatureSet) -> List[ScenarioScore]:
        """Detect all applicable scenarios and score them"""
        
        scores = [
            _score_pump_start(features),
            _score_dump_start(features),
            _score_silent_accumulation(features),
            _score_silent_distribution(features),
            _score_short_squeeze_risk(features),
            _score_liquidation_cascade(features),
            _score_breakout(features),
        ]
        
        # Filter by threshold and sort by score
        valid_scores = [s for s in scores if s.score >= self.score_threshold and s.side != Side.NONE]
        valid_scores.sort(key=lambda x: x.score, reverse=True)
        
        return valid_scores
    
    def get_best_scenario(self, candidates_or_features) -> Optional[ScenarioScore]:
        """Get the best (highest scoring) scenario
        
        Args:
            candidates_or_features: Either a list of ScenarioScore from detect(),
                                   or a FeatureSet to run detection on
        
        Returns:
            Best ScenarioScore or None
        """
        # If passed a list of ScenarioScore, just get the best
        if isinstance(candidates_or_features, list):
            scores = candidates_or_features
        else:
            # Otherwise run detection on the features
            scores = self.detect(candidates_or_features)
        
        return scores[0] if scores else None
    
    def create_signal_candidate(self, features: FeatureSet, 
                                scenario_score: ScenarioScore) -> SignalCandidate:
        """Create signal candidate from features and scenario"""
        
        # Determine suggested levels based on scenario
        if scenario_score.scenario in [Scenario.PUMP_START, Scenario.BREAKOUT_UP]:
            tp_pct = 5.0
            sl_pct = 2.0
            horizon = 60
        elif scenario_score.scenario in [Scenario.DUMP_START, Scenario.BREAKOUT_DOWN]:
            tp_pct = 5.0
            sl_pct = 2.0
            horizon = 60
        elif scenario_score.scenario in [Scenario.SILENT_ACCUMULATION]:
            tp_pct = 10.0
            sl_pct = 3.0
            horizon = 240
        elif scenario_score.scenario in [Scenario.SILENT_DISTRIBUTION]:
            tp_pct = 10.0
            sl_pct = 3.0
            horizon = 240
        elif scenario_score.scenario in [Scenario.SHORT_SQUEEZE_RISK, Scenario.LIQUIDATION_CASCADE]:
            tp_pct = 8.0
            sl_pct = 3.0
            horizon = 120
        else:
            tp_pct = 5.0
            sl_pct = 2.5
            horizon = 60
        
        return SignalCandidate(
            symbol=features.symbol,
            timestamp_ms=features.timestamp_ms,
            scenario=scenario_score.scenario,
            side=scenario_score.side,
            score=scenario_score.score,
            entry_price=features.price,
            suggested_tp_pct=tp_pct,
            suggested_sl_pct=sl_pct,
            suggested_horizon_minutes=horizon,
            features=features,
            components=scenario_score.components,
            reason=scenario_score.reason
        )
