"""
Machine Learning module with CatBoost gradient boosting
"""
import os
import json
import logging
import threading
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict

import numpy as np

try:
    from .config import Config
    from .database import Database, Episode, Outcome
    from .features import FeatureSet, FeatureCalculator
except ImportError:
    from config import Config
    from database import Database, Episode, Outcome
    from features import FeatureSet, FeatureCalculator

logger = logging.getLogger(__name__)

# Try to import CatBoost
try:
    from catboost import CatBoostRegressor, CatBoostClassifier, Pool
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    logger.warning("CatBoost not available - ML features disabled")


@dataclass
class MLPrediction:
    """ML model prediction with direction-agnostic approach"""
    # Predicted side based on model
    predicted_side: str  # "long", "short", or "neutral"
    
    # MFE/MAE predictions for the predicted side
    predicted_mfe: float  # Max Favorable Excursion for predicted_side
    predicted_mae: float  # Max Adverse Excursion for predicted_side
    
    # Probabilities for each direction
    long_probability: float   # P(LONG is profitable)
    short_probability: float  # P(SHORT is profitable)
    
    # Legacy field (deprecated)
    win_probability: float  # Max of long/short probability
    
    # Suggested trade parameters
    suggested_tp_pct: float
    suggested_sl_pct: float
    confidence: float
    horizon_minutes: int
    
    # Model info
    model_version: str


@dataclass
class TrainingResult:
    """Result of model training"""
    success: bool
    model_version: str
    horizon_minutes: int
    
    # Metrics
    mfe_rmse: Optional[float] = None
    mae_rmse: Optional[float] = None
    classifier_accuracy: Optional[float] = None
    
    # Data info
    train_samples: int = 0
    val_samples: int = 0
    
    error: Optional[str] = None


class ModelManager:
    """Manages ML models for predictions"""
    
    def __init__(self, models_dir: str = "models", horizons: List[int] = None,
                 min_samples: int = 100, config: Optional[Config] = None):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        self.horizons = horizons or [15, 60, 240, 1440]
        self.min_samples = min_samples
        self.config = config
        
        # Models per horizon - direction-agnostic approach
        # MFE/MAE for LONG side
        self._mfe_models: Dict[int, Any] = {}  # horizon -> CatBoostRegressor (MFE LONG)
        self._mae_models: Dict[int, Any] = {}  # horizon -> CatBoostRegressor (MAE LONG)
        
        # MFE/MAE for SHORT side
        self._mfe_short_models: Dict[int, Any] = {}  # horizon -> CatBoostRegressor (MFE SHORT)
        self._mae_short_models: Dict[int, Any] = {}  # horizon -> CatBoostRegressor (MAE SHORT)
        
        # Direction classifier (predicts "long", "short", "neutral")
        self._clf_models: Dict[int, Any] = {}  # horizon -> CatBoostClassifier
        
        # Model metadata
        self._metadata: Dict[str, Any] = {}
        self._model_version: str = "none"
        self._last_train_time: Optional[datetime] = None
        
        # Threading
        self._lock = threading.Lock()
        self._training_in_progress = False
        
        # Feature names
        self._feature_names = FeatureCalculator.get_feature_names()
        
        # CatBoost params (defaults or from config)
        if config and hasattr(config, 'ml'):
            self._catboost_iterations = config.ml.catboost_iterations
            self._catboost_depth = config.ml.catboost_depth
            self._catboost_learning_rate = config.ml.catboost_learning_rate
            self._catboost_l2_leaf_reg = config.ml.catboost_l2_leaf_reg
        else:
            self._catboost_iterations = 500
            self._catboost_depth = 6
            self._catboost_learning_rate = 0.05
            self._catboost_l2_leaf_reg = 3.0
    
    def load_models(self):
        """Load existing models from disk"""
        self._load_models()
    
    def _get_model_path(self, model_type: str, horizon: int) -> Path:
        """Get path for a specific model"""
        return self.models_dir / f"{model_type}_h{horizon}.cbm"
    
    def _load_models(self):
        """Load existing models from disk"""
        if not CATBOOST_AVAILABLE:
            return
        
        # Load metadata
        meta_path = self.models_dir / "metadata.json"
        if meta_path.exists():
            try:
                with open(meta_path, 'r') as f:
                    self._metadata = json.load(f)
                self._model_version = self._metadata.get('model_version', 'unknown')
            except Exception as e:
                logger.warning(f"Failed to load model metadata: {e}")
        
        # Load models for each horizon
        for horizon in self.horizons:
            # MFE regressor
            mfe_path = self._get_model_path('mfe_reg', horizon)
            if mfe_path.exists():
                try:
                    model = CatBoostRegressor()
                    model.load_model(str(mfe_path))
                    self._mfe_models[horizon] = model
                    logger.info(f"Loaded MFE model for horizon {horizon}m")
                except Exception as e:
                    logger.warning(f"Failed to load MFE model h{horizon}: {e}")
            
            # MAE regressor
            mae_path = self._get_model_path('mae_reg', horizon)
            if mae_path.exists():
                try:
                    model = CatBoostRegressor()
                    model.load_model(str(mae_path))
                    self._mae_models[horizon] = model
                    logger.info(f"Loaded MAE model for horizon {horizon}m")
                except Exception as e:
                    logger.warning(f"Failed to load MAE model h{horizon}: {e}")
            
            # Classifier
            clf_path = self._get_model_path('barrier_clf', horizon)
            if clf_path.exists():
                try:
                    model = CatBoostClassifier()
                    model.load_model(str(clf_path))
                    self._clf_models[horizon] = model
                    logger.info(f"Loaded classifier for horizon {horizon}m")
                except Exception as e:
                    logger.warning(f"Failed to load classifier h{horizon}: {e}")
        
        logger.info(f"Models loaded: version={self._model_version}, "
                   f"mfe={len(self._mfe_models)}, mae={len(self._mae_models)}, clf={len(self._clf_models)}")
    
    @property
    def version(self) -> str:
        """Get current model version"""
        return self._model_version
    
    def is_ready(self, horizon: int = None) -> bool:
        """Check if models are ready for prediction"""
        if not CATBOOST_AVAILABLE:
            return False
        
        if horizon:
            return horizon in self._mfe_models and horizon in self._mae_models
        
        return len(self._mfe_models) > 0
    
    def predict(self, features, side: str = None, horizon: int = 60) -> Optional[MLPrediction]:
        """
        Make direction-agnostic prediction for given features.
        
        The model predicts which direction (LONG or SHORT) is more profitable
        and returns MFE/MAE for that direction.
        
        Args:
            features: FeatureSet or feature vector
            side: Ignored (kept for backward compatibility)
            horizon: Prediction horizon in minutes
            
        Returns:
            MLPrediction with predicted_side, MFE, MAE for best side
        """
        if not CATBOOST_AVAILABLE:
            return None
        
        if not self.is_ready(horizon):
            # Try to find closest available horizon
            available = sorted(self._mfe_models.keys())
            if not available:
                return None
            horizon = min(available, key=lambda x: abs(x - horizon))
        
        try:
            # Convert features to vector if needed
            if isinstance(features, FeatureSet):
                X = np.array([self._features_to_vector(features)])
            else:
                X = np.array([features])
            
            with self._lock:
                # MFE/MAE models for LONG
                mfe_long_model = self._mfe_models.get(horizon)
                mae_long_model = self._mae_models.get(horizon)
                
                # MFE/MAE models for SHORT (may be separate or same)
                mfe_short_model = self._mfe_short_models.get(horizon, mfe_long_model)
                mae_short_model = self._mae_short_models.get(horizon, mae_long_model)
                
                # Direction classifier
                clf_model = self._clf_models.get(horizon)
            
            if not mfe_long_model or not mae_long_model:
                return None
            
            # Predict MFE/MAE for LONG
            mfe_long = max(0.0, float(mfe_long_model.predict(X)[0]))
            mae_long = max(0.0, float(mae_long_model.predict(X)[0]))
            
            # Predict MFE/MAE for SHORT
            if mfe_short_model and mae_short_model:
                mfe_short = max(0.0, float(mfe_short_model.predict(X)[0]))
                mae_short = max(0.0, float(mae_short_model.predict(X)[0]))
            else:
                # Fallback: assume symmetric
                mfe_short = mae_long
                mae_short = mfe_long
            
            # Get direction probabilities from classifier
            # Classes are: -1 (short), 0 (neutral), 1 (long)
            long_prob = 0.33
            short_prob = 0.33
            neutral_prob = 0.34
            
            if clf_model:
                proba = clf_model.predict_proba(X)[0]
                classes = list(clf_model.classes_)
                
                # Numeric classes: -1=short, 0=neutral, 1=long
                if 1 in classes:
                    long_prob = float(proba[classes.index(1)])
                if -1 in classes:
                    short_prob = float(proba[classes.index(-1)])
                if 0 in classes:
                    neutral_prob = float(proba[classes.index(0)])
            
            # Determine best side based on expected profit
            # Expected profit = MFE * prob - MAE * (1 - prob)
            long_score = mfe_long * long_prob - mae_long * (1 - long_prob)
            short_score = mfe_short * short_prob - mae_short * (1 - short_prob)
            
            # Also consider pure profit potential (MFE - MAE)
            long_profit_potential = mfe_long - mae_long
            short_profit_potential = mfe_short - mae_short
            
            # Confidence calculation: combine probability with profit potential
            # Higher confidence if both probability and profit potential are good
            def calc_confidence(prob: float, mfe: float, mae: float) -> float:
                if mfe <= 0:
                    return 0.0
                # Profit factor: how much better is MFE than MAE
                profit_factor = min(1.0, (mfe - mae) / max(mfe, 1))  # -1 to 1
                # Combine probability with profit factor
                # If prob=0.5 and profit_factor=0.5 → confidence~0.5
                # If prob=0.7 and profit_factor=0.8 → confidence~0.75
                combined = (prob + max(0, profit_factor)) / 2
                return max(0.0, min(1.0, combined))
            
            # Lower threshold for direction decision (was 0.4)
            direction_threshold = 0.35
            
            # Decide direction based on score AND profit potential
            if long_score > short_score and long_score > 0 and long_prob > direction_threshold:
                predicted_side = "long"
                predicted_mfe = mfe_long
                predicted_mae = mae_long
                confidence = calc_confidence(long_prob, mfe_long, mae_long)
            elif short_score > long_score and short_score > 0 and short_prob > direction_threshold:
                predicted_side = "short"
                predicted_mfe = mfe_short
                predicted_mae = mae_short
                confidence = calc_confidence(short_prob, mfe_short, mae_short)
            else:
                # Neutral - but still calculate confidence based on best side
                predicted_side = "neutral"
                predicted_mfe = max(mfe_long, mfe_short)
                predicted_mae = min(mae_long, mae_short)
                # Even for neutral, calculate what confidence WOULD be for best side
                # This allows logging but still marks as neutral
                best_conf = max(
                    calc_confidence(long_prob, mfe_long, mae_long),
                    calc_confidence(short_prob, mfe_short, mae_short)
                )
                confidence = best_conf * 0.5  # Reduced for neutral
            
            # Calculate suggested TP/SL
            suggested_tp = predicted_mfe * 0.7  # Take 70% of expected max
            suggested_sl = predicted_mae * 1.2  # Give 20% buffer on stop
            
            # Minimum values
            suggested_tp = max(5.0, suggested_tp)
            suggested_sl = max(2.0, suggested_sl)
            
            return MLPrediction(
                predicted_side=predicted_side,
                predicted_mfe=predicted_mfe,
                predicted_mae=predicted_mae,
                long_probability=long_prob,
                short_probability=short_prob,
                win_probability=max(long_prob, short_prob),
                suggested_tp_pct=suggested_tp,
                suggested_sl_pct=suggested_sl,
                confidence=confidence,
                horizon_minutes=horizon,
                model_version=self._model_version
            )
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return None
    
    def _features_to_vector(self, features: FeatureSet) -> List[float]:
        """Convert FeatureSet to ML-ready vector"""
        # Encode categorical features
        htf_trend_numeric = 1.0 if features.htf_trend == "up" else (-1.0 if features.htf_trend == "down" else 0.0)
        market_regime_numeric = 1.0 if features.market_regime == "trending" else (2.0 if features.market_regime == "breakout" else 0.0)
        
        return [
            features.price_change_5m,
            features.price_change_15m,
            features.price_change_60m,
            features.price_change_120m,  # 2h
            features.price_change_240m,  # 4h
            features.price_change_480m,  # 8h
            features.price_change_1440m, # 24h
            
            features.volume_24h_normalized,
            features.volume_spike_5m,
            features.volume_spike_15m,
            features.volume_spike_240m,  # 4h
            
            features.oi_normalized,
            features.oi_change_5m,
            features.oi_change_15m,
            features.oi_change_60m,
            
            features.funding_rate_pct,
            
            features.cvd_5m,
            features.cvd_60m,
            features.cvd_slope_30m,
            features.cvd_slope_60m,
            
            features.bid_depth_normalized,
            features.ask_depth_normalized,
            features.spread_pct,
            features.imbalance,
            
            features.liq_normalized_long,
            features.liq_normalized_short,
            
            features.buy_sell_ratio,
            
            features.volatility_15m,
            features.volatility_60m,
            
            htf_trend_numeric,
            market_regime_numeric,
            
            features.btc_corr_15m,
            features.btc_price_change_15m,
            
            np.log10(features.market_cap_usd + 1) if features.market_cap_usd > 0 else 0.0,
            np.log10(features.fdv_usd + 1) if features.fdv_usd > 0 else 0.0,
            
            # Advanced metrics
            features.atr_15m,
            features.sigma_15m,
            features.poc_location,
            features.absorption_score,
            features.volume_rate,
            features.delta_funding_1h,
        ]
    
    def train(self, horizon: int, X: np.ndarray, y_mfe: np.ndarray, 
              y_mae: np.ndarray, y_barrier: np.ndarray) -> TrainingResult:
        """
        Train models for a specific horizon with provided data.
        
        Args:
            horizon: Prediction horizon in minutes
            X: Feature matrix (n_samples, n_features)
            y_mfe: MFE labels (Maximum Favorable Excursion)
            y_mae: MAE labels (Maximum Adverse Excursion)
            y_barrier: Direction labels (1=long, 0=neutral, -1=short)
        """
        if not CATBOOST_AVAILABLE:
            return TrainingResult(
                success=False,
                model_version=self._model_version,
                horizon_minutes=horizon,
                error="CatBoost not available"
            )
        
        if len(X) < self.min_samples:
            return TrainingResult(
                success=False,
                model_version=self._model_version,
                horizon_minutes=horizon,
                error=f"Not enough samples: {len(X)} < {self.min_samples}"
            )
        
        try:
            # Split train/val
            split_idx = int(len(X) * 0.8)
            
            # Log class distribution
            unique_classes, class_counts = np.unique(y_barrier, return_counts=True)
            class_dist = dict(zip(unique_classes.tolist(), class_counts.tolist()))
            logger.info(f"Horizon {horizon}m: Training with {len(X)} samples, classes: {class_dist}")
            
            # Check if we have at least 2 classes
            if len(unique_classes) < 2:
                return TrainingResult(
                    success=False,
                    model_version=self._model_version,
                    horizon_minutes=horizon,
                    error=f"Need at least 2 classes, got only: {class_dist}"
                )
            
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_mfe_train, y_mfe_val = y_mfe[:split_idx], y_mfe[split_idx:]
            y_mae_train, y_mae_val = y_mae[:split_idx], y_mae[split_idx:]
            y_barrier_train, y_barrier_val = y_barrier[:split_idx], y_barrier[split_idx:]
            
            # Ensure val set has at least 2 different classes
            unique_val_classes = np.unique(y_barrier_val)
            if len(unique_val_classes) < 2:
                logger.warning(f"Validation set has only {len(unique_val_classes)} class(es), adjusting split...")
                # Use 70/30 split instead
                split_idx = int(len(X) * 0.7)
                X_train, X_val = X[:split_idx], X[split_idx:]
                y_mfe_train, y_mfe_val = y_mfe[:split_idx], y_mfe[split_idx:]
                y_mae_train, y_mae_val = y_mae[:split_idx], y_mae[split_idx:]
                y_barrier_train, y_barrier_val = y_barrier[:split_idx], y_barrier[split_idx:]
            
            # Train MFE regressor
            mfe_model = CatBoostRegressor(
                iterations=self._catboost_iterations,
                depth=self._catboost_depth,
                learning_rate=self._catboost_learning_rate,
                l2_leaf_reg=self._catboost_l2_leaf_reg,
                verbose=False,
                random_seed=42
            )
            mfe_model.fit(
                Pool(X_train, y_mfe_train, feature_names=self._feature_names),
                eval_set=Pool(X_val, y_mfe_val, feature_names=self._feature_names),
                use_best_model=True
            )
            
            # Train MAE regressor
            mae_model = CatBoostRegressor(
                iterations=self._catboost_iterations,
                depth=self._catboost_depth,
                learning_rate=self._catboost_learning_rate,
                l2_leaf_reg=self._catboost_l2_leaf_reg,
                verbose=False,
                random_seed=43
            )
            mae_model.fit(
                Pool(X_train, y_mae_train, feature_names=self._feature_names),
                eval_set=Pool(X_val, y_mae_val, feature_names=self._feature_names),
                use_best_model=True
            )
            
            # Train barrier classifier (direction classifier)
            # Classes: -1 (short), 0 (neutral), 1 (long)
            # Use auto class weights for imbalanced classes
            clf_model = CatBoostClassifier(
                iterations=self._catboost_iterations,
                depth=self._catboost_depth,
                learning_rate=self._catboost_learning_rate,
                l2_leaf_reg=self._catboost_l2_leaf_reg,
                verbose=False,
                random_seed=44,
                auto_class_weights='Balanced'  # Auto-balance class weights
            )
            clf_model.fit(
                Pool(X_train, y_barrier_train, feature_names=self._feature_names),
                eval_set=Pool(X_val, y_barrier_val, feature_names=self._feature_names),
                use_best_model=True
            )
            
            # Calculate metrics
            mfe_pred = mfe_model.predict(X_val)
            mae_pred = mae_model.predict(X_val)
            clf_pred = clf_model.predict(X_val)
            
            mfe_rmse = float(np.sqrt(np.mean((y_mfe_val - mfe_pred) ** 2)))
            mae_rmse = float(np.sqrt(np.mean((y_mae_val - mae_pred) ** 2)))
            clf_accuracy = float(np.mean(y_barrier_val == clf_pred))
            
            # Save models
            mfe_model.save_model(str(self._get_model_path('mfe_reg', horizon)))
            mae_model.save_model(str(self._get_model_path('mae_reg', horizon)))
            clf_model.save_model(str(self._get_model_path('barrier_clf', horizon)))
            
            # Update in-memory models
            with self._lock:
                self._mfe_models[horizon] = mfe_model
                self._mae_models[horizon] = mae_model
                self._clf_models[horizon] = clf_model
            
            # Update version and metadata
            new_version = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            self._model_version = new_version
            self._metadata = {
                'model_version': new_version,
                'trained_at': datetime.now(timezone.utc).isoformat(),
                'horizons': self.horizons,
                'samples': {str(horizon): len(X)},
                'metrics': {
                    str(horizon): {
                        'mfe_rmse': mfe_rmse,
                        'mae_rmse': mae_rmse,
                        'clf_accuracy': clf_accuracy
                    }
                }
            }
            
            # Save metadata
            with open(self.models_dir / "metadata.json", 'w') as f:
                json.dump(self._metadata, f, indent=2)
            
            logger.info(f"Models trained for horizon {horizon}m: "
                       f"MFE_RMSE={mfe_rmse:.3f}, MAE_RMSE={mae_rmse:.3f}, CLF_ACC={clf_accuracy:.3f}")
            
            return TrainingResult(
                success=True,
                model_version=new_version,
                horizon_minutes=horizon,
                mfe_rmse=mfe_rmse,
                mae_rmse=mae_rmse,
                classifier_accuracy=clf_accuracy,
                train_samples=len(X_train),
                val_samples=len(X_val)
            )
            
        except Exception as e:
            logger.error(f"Training error for horizon {horizon}m: {e}")
            return TrainingResult(
                success=False,
                model_version=self._model_version,
                horizon_minutes=horizon,
                error=str(e)
            )
    
    def train_from_episodes(self, db: Database, horizon: int) -> TrainingResult:
        """Train models using episodes from database"""
        if not CATBOOST_AVAILABLE:
            return TrainingResult(
                success=False,
                model_version=self._model_version,
                horizon_minutes=horizon,
                error="CatBoost not available"
            )
        
        # Get labeled episodes
        episodes = db.get_labeled_episodes(horizon, limit=10000)
        
        if len(episodes) < self.min_samples:
            return TrainingResult(
                success=False,
                model_version=self._model_version,
                horizon_minutes=horizon,
                error=f"Not enough labeled episodes: {len(episodes)} < {self.min_samples}"
            )
        
        # Prepare data
        X = []
        y_mfe = []
        y_mae = []
        y_barrier = []
        
        mfe_col = f"mfe_{horizon}m"
        mae_col = f"mae_{horizon}m"
        label_col = f"label_{horizon}m"
        
        for ep in episodes:
            mfe_val = getattr(ep, mfe_col, None)
            mae_val = getattr(ep, mae_col, None)
            label = getattr(ep, label_col, None)
            
            if mfe_val is None or mae_val is None or label is None:
                continue
            
            # Create feature vector from episode
            feature_vector = self._episode_to_features(ep)
            if feature_vector:
                X.append(feature_vector)
                y_mfe.append(mfe_val)
                y_mae.append(mae_val)
                y_barrier.append(1 if label == "win" else 0)
        
        if len(X) < self.min_samples:
            return TrainingResult(
                success=False,
                model_version=self._model_version,
                horizon_minutes=horizon,
                error=f"Not enough valid samples: {len(X)} < {self.min_samples}"
            )
        
        return self.train(
            horizon=horizon,
            X=np.array(X),
            y_mfe=np.array(y_mfe),
            y_mae=np.array(y_mae),
            y_barrier=np.array(y_barrier)
        )
    
    def _episode_to_features(self, ep: Episode) -> Optional[List[float]]:
        """Convert Episode to feature vector"""
        try:
            htf_numeric = 1.0 if ep.htf_trend == "up" else (-1.0 if ep.htf_trend == "down" else 0.0)
            regime_numeric = 1.0 if ep.market_regime == "trending" else (2.0 if ep.market_regime == "breakout" else 0.0)
            
            return [
                ep.price_change_5m or 0.0,
                ep.price_change_15m or 0.0,
                ep.price_change_60m or 0.0,
                ep.price_change_120m or 0.0,  # 2h
                ep.price_change_240m or 0.0,  # 4h
                ep.price_change_480m or 0.0,  # 8h
                ep.price_change_1440m or 0.0, # 24h
                
                ep.volume_24h_normalized or 0.0,
                ep.volume_spike_5m or 1.0,
                ep.volume_spike_15m or 1.0,
                ep.volume_spike_240m or 1.0,  # 4h
                
                ep.oi_normalized or 0.0,
                ep.oi_change_5m or 0.0,
                ep.oi_change_15m or 0.0,
                ep.oi_change_60m or 0.0,
                
                ep.funding_rate_pct or 0.0,
                
                ep.cvd_5m or 0.0,
                ep.cvd_60m or 0.0,
                ep.cvd_slope_30m or 0.0,
                ep.cvd_slope_60m or 0.0,
                
                ep.bid_depth_normalized or 0.0,
                ep.ask_depth_normalized or 0.0,
                ep.spread_pct or 0.0,
                ep.imbalance or 0.5,
                
                ep.liq_normalized_long or 0.0,
                ep.liq_normalized_short or 0.0,
                
                ep.buy_sell_ratio or 1.0,
                
                ep.volatility_15m or 0.0,
                ep.volatility_60m or 0.0,
                
                htf_numeric,
                regime_numeric,
                
                ep.btc_corr_15m or 0.0,
                ep.btc_price_change_15m or 0.0,
                
                np.log10((ep.market_cap_usd or 0) + 1),
                np.log10((ep.fdv_usd or 0) + 1),
                
                # Advanced metrics
                ep.atr_15m or 0.0,
                ep.sigma_15m or 0.0,
                ep.poc_location or 0.5,
                ep.absorption_score or 0.0,
                ep.volume_rate or 0.0,
                ep.delta_funding_1h or 0.0,
            ]
        except Exception as e:
            logger.debug(f"Error converting episode to features: {e}")
            return None
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about loaded models"""
        return {
            'version': self._model_version,
            'horizons_loaded': list(self._mfe_models.keys()),
            'catboost_available': CATBOOST_AVAILABLE,
            'metadata': self._metadata
        }
