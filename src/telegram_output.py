"""
Telegram output module for formatted messages
Sends beautiful, readable messages to snapshots and trading channels
"""
import logging
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import httpx

logger = logging.getLogger(__name__)


@dataclass
class TelegramConfig:
    """Telegram configuration"""
    # Snapshots channel
    snapshots_enabled: bool = True
    snapshots_bot_token: str = ""
    snapshots_chat_id: str = ""
    snapshots_thread_id: Optional[int] = None
    
    # Trading signals channel
    trading_enabled: bool = True
    trading_bot_token: str = ""
    trading_chat_id: str = ""
    trading_thread_id: Optional[int] = None
    
    # Rate limiting
    max_messages_per_minute: int = 20
    message_delay_seconds: float = 0.5


class TelegramSender:
    """
    Sends messages to Telegram channels
    
    Features:
    - Rate limiting to avoid Telegram bans
    - Beautiful formatting for snapshots and trading signals
    - Retry logic for failed sends
    """
    
    API_URL = "https://api.telegram.org/bot{token}/sendMessage"
    
    def __init__(self, config: TelegramConfig):
        self.cfg = config
        self._message_times: List[float] = []
        self._client = httpx.Client(timeout=30.0)
    
    def _can_send(self) -> bool:
        """Check if we can send without exceeding rate limit"""
        now = time.time()
        # Remove messages older than 1 minute
        self._message_times = [t for t in self._message_times if now - t < 60]
        return len(self._message_times) < self.cfg.max_messages_per_minute
    
    def _wait_for_rate_limit(self):
        """Wait until rate limit allows sending"""
        while not self._can_send():
            time.sleep(0.5)
    
    def _send_message(self, token: str, chat_id: str, text: str, 
                      thread_id: Optional[int] = None, parse_mode: str = "HTML") -> Optional[int]:
        """
        Send a single message to Telegram
        
        Returns:
            message_id if successful, None otherwise
        """
        if not token or not chat_id:
            logger.debug("Telegram not configured, skipping send")
            return None
        
        self._wait_for_rate_limit()
        
        url = self.API_URL.format(token=token)
        
        data = {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": parse_mode,
            "disable_web_page_preview": True
        }
        
        if thread_id:
            data["message_thread_id"] = thread_id
        
        try:
            response = self._client.post(url, json=data)
            response.raise_for_status()
            
            self._message_times.append(time.time())
            time.sleep(self.cfg.message_delay_seconds)
            
            # Extract message_id from response
            result = response.json()
            if result.get('ok') and result.get('result'):
                return result['result'].get('message_id')
            return None
            
        except Exception as e:
            logger.error(f"Failed to send Telegram message: {e}")
            return None
    
    def _edit_message(self, token: str, chat_id: str, message_id: int, 
                      text: str, parse_mode: str = "HTML") -> bool:
        """Edit an existing Telegram message"""
        if not token or not chat_id or not message_id:
            return False
        
        self._wait_for_rate_limit()
        
        url = f"https://api.telegram.org/bot{token}/editMessageText"
        
        data = {
            "chat_id": chat_id,
            "message_id": message_id,
            "text": text,
            "parse_mode": parse_mode,
            "disable_web_page_preview": True
        }
        
        try:
            response = self._client.post(url, json=data)
            response.raise_for_status()
            
            self._message_times.append(time.time())
            time.sleep(self.cfg.message_delay_seconds)
            return True
            
        except Exception as e:
            logger.error(f"Failed to edit Telegram message: {e}")
            return False
    
    def send_snapshot(self, data: Dict) -> bool:
        """
        Send formatted snapshot to snapshots channel
        
        Creates a beautiful, readable message with all market data
        """
        if not self.cfg.snapshots_enabled:
            return False
        
        message = self._format_snapshot_message(data)
        
        result = self._send_message(
            self.cfg.snapshots_bot_token,
            self.cfg.snapshots_chat_id,
            message,
            self.cfg.snapshots_thread_id
        )
        return result is not None
    
    def send_trading_signal(self, signal, symbol_stats: Dict = None) -> Tuple[bool, Optional[int]]:
        """
        Send formatted trading signal to trading channel
        
        Args:
            signal: Either a Dict or TradingSignalMessage object
            symbol_stats: Optional statistics for this symbol
        
        Returns:
            Tuple of (success, message_id)
        """
        if not self.cfg.trading_enabled:
            return False, None
        
        # Convert to dict if it's a TradingSignalMessage object
        if hasattr(signal, 'to_dict'):
            signal_data = signal.to_dict()
        elif isinstance(signal, dict):
            signal_data = signal
        else:
            # Try to convert dataclass to dict
            try:
                from dataclasses import asdict
                signal_data = asdict(signal)
            except Exception:
                signal_data = vars(signal) if hasattr(signal, '__dict__') else {}
        
        message = self._format_trading_signal(signal_data, symbol_stats)
        
        message_id = self._send_message(
            self.cfg.trading_bot_token,
            self.cfg.trading_chat_id,
            message,
            self.cfg.trading_thread_id
        )
        
        return message_id is not None, message_id
    
    def send_signal_close(self, signal_data: Dict, outcome: str, 
                          exit_price: float, actual_pnl: float) -> bool:
        """
        Send notification about signal closure
        
        Args:
            signal_data: Original signal data
            outcome: 'tp_hit', 'sl_hit', or 'expired'
            exit_price: Price at which position was closed
            actual_pnl: Actual PnL percentage
        """
        if not self.cfg.trading_enabled:
            return False
        
        message = self._format_signal_close(signal_data, outcome, exit_price, actual_pnl)
        
        result = self._send_message(
            self.cfg.trading_bot_token,
            self.cfg.trading_chat_id,
            message,
            self.cfg.trading_thread_id
        )
        return result is not None
    
    def edit_signal_as_closed(self, message_id: int, original_signal: Dict, 
                               outcome: str, actual_pnl: float) -> bool:
        """
        Edit original signal message to mark it as closed
        
        Args:
            message_id: Telegram message ID to edit
            original_signal: Original signal data
            outcome: 'tp_hit', 'sl_hit', or 'expired'
            actual_pnl: Actual PnL percentage
        """
        if not self.cfg.trading_enabled or not message_id:
            return False
        
        # Format the edited message with closure header
        original_text = self._format_trading_signal(original_signal)
        
        # Add closure header
        if outcome == 'tp_hit':
            header = "✅ ЗАКРЫТО ПО TP"
            pnl_emoji = "🟢"
        elif outcome == 'sl_hit':
            header = "❌ ЗАКРЫТО ПО SL"
            pnl_emoji = "🔴"
        else:
            header = "⏰ ИСТЁК TTL"
            pnl_emoji = "⚪"
        
        edited_message = f"""
{'═' * 25}
<b>{header}</b>
{pnl_emoji} PnL: {actual_pnl:+.2f}%
{'═' * 25}

<s>{original_text}</s>
""".strip()
        
        return self._edit_message(
            self.cfg.trading_bot_token,
            self.cfg.trading_chat_id,
            message_id,
            edited_message
        )
    
    def send_daily_stats(self, stats: Dict) -> Tuple[bool, Optional[int]]:
        """
        Send daily statistics summary to trading channel
        
        Returns:
            Tuple of (success, message_id)
        """
        if not self.cfg.trading_enabled:
            return False, None
        
        message = self._format_daily_stats(stats)
        
        message_id = self._send_message(
            self.cfg.trading_bot_token,
            self.cfg.trading_chat_id,
            message,
            self.cfg.trading_thread_id
        )
        
        return message_id is not None, message_id
    
    def pin_message(self, message_id: int) -> bool:
        """Pin a message in the trading channel"""
        if not self.cfg.trading_enabled or not message_id:
            return False
        
        self._wait_for_rate_limit()
        
        url = f"https://api.telegram.org/bot{self.cfg.trading_bot_token}/pinChatMessage"
        
        data = {
            "chat_id": self.cfg.trading_chat_id,
            "message_id": message_id,
            "disable_notification": True  # Don't notify users about pin
        }
        
        try:
            response = self._client.post(url, json=data)
            response.raise_for_status()
            
            self._message_times.append(time.time())
            time.sleep(self.cfg.message_delay_seconds)
            return True
            
        except Exception as e:
            logger.debug(f"Failed to pin message: {e}")
            return False
    
    def send_signal_update(self, update: Dict) -> bool:
        """Send signal outcome update to trading channel"""
        if not self.cfg.trading_enabled:
            return False
        
        message = self._format_signal_update(update)
        
        result = self._send_message(
            self.cfg.trading_bot_token,
            self.cfg.trading_chat_id,
            message,
            self.cfg.trading_thread_id
        )
        return result is not None
    
    def _format_snapshot_message(self, data: Dict) -> str:
        """
        Format snapshot data into beautiful Telegram message
        
        Direction-agnostic: no LONG/SHORT in snapshots
        Model will determine direction after training
        """
        symbol = data.get('symbol', 'UNKNOWN')
        timestamp = data.get('timestamp')
        if isinstance(timestamp, datetime):
            ts_str = timestamp.strftime('%Y-%m-%d %H:%M UTC')
        else:
            ts_str = str(timestamp) if timestamp else datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
        
        scenario = data.get('scenario', '')
        score = data.get('score', 0)
        current_price = data.get('price', 0)
        
        # Build message parts
        lines = []
        
        # Header - direction-agnostic (no LONG/SHORT)
        lines.append(f"📊 <b>{symbol}</b>")
        lines.append(f"💵 Price: {current_price:.8g}")
        lines.append(f"🔍 Pattern: {scenario} | Score: {score:.2f}")
        lines.append(f"🕐 {ts_str}")
        lines.append("")
        
        # Price movements
        lines.append("📈 <b>Price Movement</b>")
        price_5m = data.get('price_change_5m', 0)
        price_15m = data.get('price_change_15m', 0)
        price_60m = data.get('price_change_60m', 0)
        price_2h = data.get('price_change_120m', 0)
        price_4h = data.get('price_change_240m', 0)
        price_8h = data.get('price_change_480m', 0)
        price_24h = data.get('price_change_1440m', 0)
        
        lines.append(f"  5m: {self._fmt_pct(price_5m)} | 15m: {self._fmt_pct(price_15m)} | 1h: {self._fmt_pct(price_60m)}")
        lines.append(f"  2h: {self._fmt_pct(price_2h)} | 4h: {self._fmt_pct(price_4h)} | 8h: {self._fmt_pct(price_8h)} | 24h: {self._fmt_pct(price_24h)}")
        lines.append("")
        
        # Volume
        lines.append("📊 <b>Volume</b>")
        vol_24h = data.get('volume_24h_usd', 0)
        vol_norm = data.get('volume_24h_normalized', 0)
        vol_spike_5m = data.get('volume_spike_5m', 0)
        vol_spike_15m = data.get('volume_spike_15m', 0)
        vol_spike_4h = data.get('volume_spike_240m', 0)
        
        lines.append(f"  24h: {self._fmt_usd(vol_24h)} ({vol_norm*100:.1f}% of MCap)")
        # Показываем spike всегда, с эмодзи если высокий
        spike_emoji = "⚡ " if vol_spike_4h > 1.5 else ""
        lines.append(f"  {spike_emoji}Spike: 5m: x{vol_spike_5m:.2f} | 15m: x{vol_spike_15m:.2f} | 4h: x{vol_spike_4h:.2f}")
        lines.append("")
        
        # Open Interest
        lines.append("📉 <b>Open Interest</b>")
        oi = data.get('oi_usd', 0)
        oi_norm = data.get('oi_normalized', 0)
        oi_5m = data.get('oi_change_5m', 0)
        oi_15m = data.get('oi_change_15m', 0)
        oi_60m = data.get('oi_change_60m', 0)
        
        lines.append(f"  OI: {self._fmt_usd(oi)} ({oi_norm*100:.1f}% of MCap)")
        lines.append(f"  Δ: 5m: {self._fmt_pct(oi_5m)} | 15m: {self._fmt_pct(oi_15m)} | 1h: {self._fmt_pct(oi_60m)}")
        lines.append("")
        
        # Funding - показываем ВСЕГДА для perpetual контрактов
        funding = data.get('funding_rate', 0)
        lines.append("💰 <b>Funding</b>")
        funding_pct = funding * 100
        emoji = "🟢" if funding > 0 else ("🔴" if funding < 0 else "⚪")
        lines.append(f"  {emoji} Rate: {funding_pct:+.4f}%")
        lines.append("")
        
        # CVD
        cvd_5m = data.get('cvd_5m', 0)
        cvd_60m = data.get('cvd_60m', 0)
        if abs(cvd_5m) > 0.1 or abs(cvd_60m) > 0.1:
            lines.append("📊 <b>CVD</b>")
            lines.append(f"  5m: {cvd_5m:.2f} | 60m: {cvd_60m:.2f}")
            lines.append("")
        
        # Orderbook
        imbalance = data.get('imbalance', 0.5)
        spread = data.get('spread_pct', 0)
        bid_depth = data.get('bid_depth_usd', 0)
        ask_depth = data.get('ask_depth_usd', 0)
        
        lines.append("📖 <b>Orderbook</b>")
        imb_str = f"{'Bid' if imbalance > 0.5 else 'Ask'}-heavy ({imbalance*100:.0f}%)"
        lines.append(f"  {imb_str} | Spread: {spread:.3f}%")
        lines.append(f"  Bid: {self._fmt_usd(bid_depth)} | Ask: {self._fmt_usd(ask_depth)}")
        lines.append("")
        
        # Long/Short Ratio (buy_sell_ratio)
        buy_sell = data.get('buy_sell_ratio', 1.0)
        lines.append("⚖️ <b>Long/Short Ratio</b>")
        if buy_sell > 1.0:
            lines.append(f"  🟢 Longs dominate: {buy_sell:.3f}")
        elif buy_sell < 1.0:
            lines.append(f"  🔴 Shorts dominate: {buy_sell:.3f}")
        else:
            lines.append(f"  ⚪ Balanced: {buy_sell:.3f}")
        lines.append("")
        
        # Liquidations
        liq_long = data.get('liquidations_long_15m', 0)
        liq_short = data.get('liquidations_short_15m', 0)
        if liq_long > 0 or liq_short > 0:
            lines.append("💥 <b>Liquidations (15m)</b>")
            lines.append(f"  Longs: {self._fmt_usd(liq_long)} | Shorts: {self._fmt_usd(liq_short)}")
            lines.append("")
        
        # Advanced Metrics
        poc_location = data.get('poc_location', 0.5)
        absorption = data.get('absorption_score', 0)
        volume_rate = data.get('volume_rate', 0)
        atr_15m = data.get('atr_15m', 0)
        sigma_15m = data.get('sigma_15m', 0)
        delta_funding = data.get('delta_funding_1h', 0)
        
        lines.append("📐 <b>Advanced Metrics</b>")
        # POC location
        poc_str = "low" if poc_location < 0.33 else ("mid" if poc_location < 0.67 else "high")
        lines.append(f"  Clusters/POC: {poc_location:.2f} ({poc_str})")
        
        # Absorption / Stealth
        if absorption > 0:
            abs_emoji = "🔵" if absorption > 5 else ("⚪" if absorption > 2 else "")
            lines.append(f"  {abs_emoji}Absorption: {absorption:.2f}")
        
        # v/r (volume rate)
        if volume_rate > 0:
            lines.append(f"  v/r: {volume_rate:.2f}")
        
        # ATR and Sigma
        lines.append(f"  ATR 15m: {atr_15m:.2f}% | σ 15m: {sigma_15m:.2f}%")
        
        # Delta funding
        df_emoji = "🟢" if delta_funding > 0 else ("🔴" if delta_funding < 0 else "⚪")
        lines.append(f"  {df_emoji}Δfunding 1h: {delta_funding*100:+.4f}%")
        lines.append("")
        
        # Context
        htf_trend = data.get('htf_trend', 'neutral')
        market_regime = data.get('market_regime', 'neutral')
        btc_corr = data.get('btc_corr_15m', 0)
        
        lines.append("🌍 <b>Context</b>")
        lines.append(f"  Trend: {htf_trend} | Regime: {market_regime}")
        lines.append(f"  BTC Corr: {btc_corr:.2f}")
        
        # Fundamentals if available
        mcap = data.get('market_cap_usd')
        fdv = data.get('fdv_usd')
        if mcap:
            lines.append("")
            lines.append("💎 <b>Fundamentals</b>")
            lines.append(f"  MCap: {self._fmt_usd(mcap)}")
            if fdv:
                lines.append(f"  FDV: {self._fmt_usd(fdv)}")
        
        return "\n".join(lines)
    
    def _format_trading_signal(self, signal: Dict, symbol_stats: Dict = None) -> str:
        """Format trading signal into actionable message with optional symbol history"""
        symbol = signal.get('symbol', 'UNKNOWN')
        side = signal.get('side', '').upper()
        entry = signal.get('entry_price', 0)
        tp = signal.get('take_profit', 0)
        sl = signal.get('stop_loss', 0)
        confidence = signal.get('confidence', 0)
        horizon = signal.get('horizon_minutes', 60)
        scenario = signal.get('scenario', '')
        
        # Calculate percentages
        if entry > 0:
            if side == 'LONG':
                tp_pct = (tp - entry) / entry * 100
                sl_pct = (entry - sl) / entry * 100
            else:
                tp_pct = (entry - tp) / entry * 100
                sl_pct = (sl - entry) / entry * 100
            rr = tp_pct / sl_pct if sl_pct > 0 else 0
        else:
            tp_pct = sl_pct = rr = 0
        
        emoji = "🚀" if side == "LONG" else "📉"
        conf_emoji = "🟢" if confidence >= 0.75 else "🟡" if confidence >= 0.5 else "🔴"
        
        # Format entry price smartly
        if entry >= 1:
            entry_str = f"${entry:.4f}"
            tp_str = f"${tp:.4f}"
            sl_str = f"${sl:.4f}"
        elif entry >= 0.001:
            entry_str = f"${entry:.6f}"
            tp_str = f"${tp:.6f}"
            sl_str = f"${sl:.6f}"
        else:
            entry_str = f"${entry:.8f}"
            tp_str = f"${tp:.8f}"
            sl_str = f"${sl:.8f}"
        
        lines = [
            f"{emoji} <b>{side} {symbol}</b>",
            "",
            f"📍 Entry: {entry_str}",
            f"🎯 TP: {tp_str} (+{tp_pct:.1f}%)",
            f"🛑 SL: {sl_str} (-{sl_pct:.1f}%)",
            f"⚖️ R:R: {rr:.1f}",
            "",
            f"{conf_emoji} Confidence: {confidence*100:.0f}%",
            f"⏱ Horizon: {horizon}m",
        ]
        
        # Add scenario if present
        if scenario:
            lines.append(f"📊 {scenario}")
        
        # Add predicted MFE/MAE if available
        mfe = signal.get('predicted_mfe')
        mae = signal.get('predicted_mae')
        if mfe and mae:
            lines.append("")
            lines.append(f"📈 Pred MFE: {mfe:.1f}% | MAE: {mae:.1f}%")
        
        # Add symbol statistics - ALWAYS show this section
        lines.append("")
        lines.append("━" * 25)
        lines.append(f"📊 <b>История {symbol}</b>")
        
        if symbol_stats and isinstance(symbol_stats, dict):
            total = symbol_stats.get('total_signals', 0)
            tp_count = symbol_stats.get('tp_count', 0)
            sl_count = symbol_stats.get('sl_count', 0)
            win_rate = symbol_stats.get('win_rate', 0)
            
            # PnL by period
            day_pnl = symbol_stats.get('day_pnl', 0) or 0
            week_pnl = symbol_stats.get('week_pnl', 0) or 0
            month_pnl = symbol_stats.get('month_pnl', 0) or 0
            
            if total > 0:
                lines.append(f"📋 Всего сигналов: {total}")
                lines.append(f"✅ TP: {tp_count} | ❌ SL: {sl_count}")
                
                # Win rate only if we have closed signals
                if tp_count + sl_count > 0:
                    lines.append(f"📊 Win Rate: {win_rate:.1f}%")
                
                # PnL section
                day_emoji = "🟢" if day_pnl > 0 else "🔴" if day_pnl < 0 else "⚪"
                week_emoji = "🟢" if week_pnl > 0 else "🔴" if week_pnl < 0 else "⚪"
                month_emoji = "🟢" if month_pnl > 0 else "🔴" if month_pnl < 0 else "⚪"
                
                lines.append("")
                lines.append("<b>PnL:</b>")
                lines.append(f"  {day_emoji} День: {day_pnl:+.2f}%")
                lines.append(f"  {week_emoji} Неделя: {week_pnl:+.2f}%")
                lines.append(f"  {month_emoji} Месяц: {month_pnl:+.2f}%")
            else:
                lines.append("🆕 Первый сигнал по этой монете!")
        else:
            lines.append("🆕 Первый сигнал по этой монете!")
        
        # Add timestamp
        lines.append("")
        lines.append(f"🕐 {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC")
        
        return "\n".join(lines)
    
    def _format_signal_close(self, signal: Dict, outcome: str, 
                             exit_price: float, actual_pnl: float) -> str:
        """Format signal closure notification"""
        symbol = signal.get('symbol', 'UNKNOWN')
        side = signal.get('side', '').upper()
        entry = signal.get('entry_price', 0)
        tp = signal.get('take_profit', 0)
        sl = signal.get('stop_loss', 0)
        horizon = signal.get('horizon_minutes', 60)
        
        # Determine outcome emoji and text
        if outcome == 'tp_hit':
            outcome_emoji = "✅"
            outcome_text = "ЗАКРЫТО ПО TP"
            result_emoji = "🎉"
        elif outcome == 'sl_hit':
            outcome_emoji = "❌"
            outcome_text = "ЗАКРЫТО ПО SL"
            result_emoji = "😔"
        else:
            outcome_emoji = "⏰"
            outcome_text = "ИСТЁК TTL"
            result_emoji = "⌛"
        
        pnl_emoji = "🟢" if actual_pnl > 0 else "🔴" if actual_pnl < 0 else "⚪"
        
        # Format prices smartly
        if entry >= 1:
            entry_str = f"${entry:.4f}"
            exit_str = f"${exit_price:.4f}"
        elif entry >= 0.001:
            entry_str = f"${entry:.6f}"
            exit_str = f"${exit_price:.6f}"
        else:
            entry_str = f"${entry:.8f}"
            exit_str = f"${exit_price:.8f}"
        
        lines = [
            f"{outcome_emoji} <b>{outcome_text}</b> {result_emoji}",
            "",
            f"💰 <b>{side} {symbol}</b>",
            "",
            f"📍 Entry: {entry_str}",
            f"🏁 Exit: {exit_str}",
            "",
            f"{pnl_emoji} <b>PnL: {actual_pnl:+.2f}%</b>",
            "",
            f"⏱ Horizon: {horizon}m",
            f"🕐 {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC",
        ]
        
        return "\n".join(lines)
    
    def _format_daily_stats(self, stats: Dict) -> str:
        """Format daily statistics summary"""
        date = stats.get('date', 'Unknown')
        total = stats.get('total_signals', 0)
        tp_count = stats.get('tp_count', 0)
        sl_count = stats.get('sl_count', 0)
        expired = stats.get('expired_count', 0)
        open_count = stats.get('open_count', 0)
        total_pnl = stats.get('total_pnl', 0)
        avg_pnl = stats.get('avg_pnl', 0)
        
        # All-time stats
        alltime_total = stats.get('alltime_total', 0)
        alltime_pnl = stats.get('alltime_pnl', 0)
        alltime_win_rate = stats.get('alltime_win_rate', 0)
        
        # Win rate
        closed = tp_count + sl_count
        win_rate = (tp_count / closed * 100) if closed > 0 else 0
        
        pnl_emoji = "🟢" if total_pnl > 0 else "🔴" if total_pnl < 0 else "⚪"
        alltime_emoji = "🟢" if alltime_pnl > 0 else "🔴" if alltime_pnl < 0 else "⚪"
        
        lines = [
            "📊 <b>ЕЖЕДНЕВНАЯ СТАТИСТИКА</b>",
            f"📅 {date}",
            "",
            "═" * 25,
            "",
            f"📋 <b>Сигналы за день:</b> {total}",
            f"  ✅ По TP: {tp_count}",
            f"  ❌ По SL: {sl_count}",
            f"  ⏰ По TTL: {expired}",
            f"  🔄 Открытых: {open_count}",
            "",
            f"📊 <b>Win Rate:</b> {win_rate:.1f}%",
            "",
            f"{pnl_emoji} <b>PnL за день:</b> {total_pnl:+.2f}%",
            f"📈 Средний PnL: {avg_pnl:+.2f}%",
        ]
        
        # Best/Worst signals
        best = stats.get('best_signal')
        worst = stats.get('worst_signal')
        
        if best or worst:
            lines.append("")
            lines.append("<b>Лучший/Худший:</b>")
            if best:
                lines.append(f"  🏆 {best['symbol']} ({best['side']}): {best['pnl']:+.2f}%")
            if worst:
                lines.append(f"  💀 {worst['symbol']} ({worst['side']}): {worst['pnl']:+.2f}%")
        
        # All-time stats
        lines.append("")
        lines.append("═" * 25)
        lines.append("<b>📈 Всё время:</b>")
        lines.append(f"  📋 Всего сигналов: {alltime_total}")
        lines.append(f"  {alltime_emoji} Общий PnL: {alltime_pnl:+.2f}%")
        lines.append(f"  📊 Win Rate: {alltime_win_rate:.1f}%")
        lines.append("")
        lines.append(f"🕐 {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC")
        
        return "\n".join(lines)
    
    def _format_signal_update(self, update: Dict) -> str:
        """Format signal outcome update"""
        symbol = update.get('symbol', 'UNKNOWN')
        side = update.get('side', '').upper()
        outcome = update.get('outcome', 'unknown')
        pnl = update.get('actual_pnl', 0)
        entry = update.get('entry_price', 0)
        exit_price = update.get('exit_price', 0)
        
        if outcome == 'tp_hit':
            emoji = "✅"
            outcome_str = "TP HIT"
        elif outcome == 'sl_hit':
            emoji = "❌"
            outcome_str = "SL HIT"
        else:
            emoji = "⏰"
            outcome_str = "EXPIRED"
        
        pnl_emoji = "🟢" if pnl > 0 else "🔴" if pnl < 0 else "⚪"
        
        lines = [
            f"{emoji} <b>Signal Update: {symbol}</b>",
            "",
            f"📊 {side} | {outcome_str}",
            f"{pnl_emoji} PnL: {pnl:+.2f}%",
            "",
            f"Entry: ${entry:.8f}",
            f"Exit: ${exit_price:.8f}",
        ]
        
        return "\n".join(lines)
    
    def _fmt_pct(self, value: float) -> str:
        """Format percentage with color emoji"""
        if value > 0:
            return f"🟢 +{value:.2f}%"
        elif value < 0:
            return f"🔴 {value:.2f}%"
        else:
            return f"⚪ {value:.2f}%"
    
    def _fmt_usd(self, value: float) -> str:
        """Format USD amount (full with commas)"""
        if value >= 1_000_000_000:
            return f"${value/1_000_000_000:.2f}B"
        elif value >= 1_000_000:
            return f"${value/1_000_000:.2f}M"
        else:
            return f"${value:,.0f}"
    
    def close(self):
        """Close HTTP client"""
        self._client.close()


class SnapshotMessage:
    """Helper class to build snapshot message data from features"""
    
    @staticmethod
    def from_features(symbol: str, features, scenario: str, 
                      side: str, score: float, timestamp: datetime = None) -> Dict:
        """
        Convert FeatureSet to snapshot message data
        """
        if timestamp is None:
            timestamp = datetime.now(timezone.utc)
        
        return {
            'symbol': symbol,
            'timestamp': timestamp,
            'scenario': scenario,
            'side': side,
            'score': score,
            'price': getattr(features, 'price', 0),
            
            # Price changes
            'price_change_5m': getattr(features, 'price_change_5m', 0),
            'price_change_15m': getattr(features, 'price_change_15m', 0),
            'price_change_60m': getattr(features, 'price_change_60m', 0),
            'price_change_120m': getattr(features, 'price_change_120m', 0),
            'price_change_240m': getattr(features, 'price_change_240m', 0),
            'price_change_480m': getattr(features, 'price_change_480m', 0),
            'price_change_1440m': getattr(features, 'price_change_1440m', 0),
            
            # Volume
            'volume_24h_usd': getattr(features, 'volume_24h_usd', 0),
            'volume_24h_normalized': getattr(features, 'volume_24h_normalized', 0),
            'volume_spike_5m': getattr(features, 'volume_spike_5m', 0),
            'volume_spike_15m': getattr(features, 'volume_spike_15m', 0),
            'volume_spike_240m': getattr(features, 'volume_spike_240m', 0),
            
            # OI
            'oi_usd': getattr(features, 'oi_usd', 0),
            'oi_normalized': getattr(features, 'oi_normalized', 0),
            'oi_change_5m': getattr(features, 'oi_change_5m', 0),
            'oi_change_15m': getattr(features, 'oi_change_15m', 0),
            'oi_change_60m': getattr(features, 'oi_change_60m', 0),
            
            # Funding
            'funding_rate': getattr(features, 'funding_rate', 0),
            
            # CVD
            'cvd_5m': getattr(features, 'cvd_5m', 0),
            'cvd_60m': getattr(features, 'cvd_60m', 0),
            
            # Orderbook
            'bid_depth_usd': getattr(features, 'bid_depth_usd', 0),
            'ask_depth_usd': getattr(features, 'ask_depth_usd', 0),
            'spread_pct': getattr(features, 'spread_pct', 0),
            'imbalance': getattr(features, 'imbalance', 0),
            
            # Liquidations
            'liquidations_long_15m': getattr(features, 'liquidations_long_15m', 0),
            'liquidations_short_15m': getattr(features, 'liquidations_short_15m', 0),
            
            # Buy/Sell
            'buy_sell_ratio': getattr(features, 'buy_sell_ratio', 1.0),
            
            # Context
            'htf_trend': getattr(features, 'htf_trend', 'neutral'),
            'market_regime': getattr(features, 'market_regime', 'neutral'),
            'btc_corr_15m': getattr(features, 'btc_corr_15m', 0),
            'btc_price_change_15m': getattr(features, 'btc_price_change_15m', 0),
            
            # Advanced metrics
            'atr_15m': getattr(features, 'atr_15m', 0),
            'sigma_15m': getattr(features, 'sigma_15m', 0),
            'poc_location': getattr(features, 'poc_location', 0.5),
            'absorption_score': getattr(features, 'absorption_score', 0),
            'volume_rate': getattr(features, 'volume_rate', 0),
            'delta_funding_1h': getattr(features, 'delta_funding_1h', 0),
            
            # Fundamentals
            'market_cap_usd': getattr(features, 'market_cap_usd', None),
            'fdv_usd': getattr(features, 'fdv_usd', None),
        }


@dataclass
class TradingSignalMessage:
    """Trading signal data for Telegram"""
    symbol: str
    side: str
    entry_price: float
    take_profit: float
    stop_loss: float
    tp_pct: float = 0.0
    sl_pct: float = 0.0
    risk_reward: float = 0.0
    confidence: float = 0.0
    horizon_minutes: int = 60
    predicted_mfe: float = 0.0
    predicted_mae: float = 0.0
    scenario: str = ""
    score: float = 0.0
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now(timezone.utc)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'symbol': self.symbol,
            'side': self.side,
            'entry_price': self.entry_price,
            'take_profit': self.take_profit,
            'stop_loss': self.stop_loss,
            'tp_pct': self.tp_pct,
            'sl_pct': self.sl_pct,
            'risk_reward': self.risk_reward,
            'confidence': self.confidence,
            'predicted_mfe': self.predicted_mfe,
            'predicted_mae': self.predicted_mae,
            'horizon_minutes': self.horizon_minutes,
            'scenario': self.scenario,
            'score': self.score,
            'timestamp': self.timestamp
        }
    
    @staticmethod
    def from_prediction(symbol: str, side: str, entry_price: float,
                        prediction, scenario: str, score: float) -> 'TradingSignalMessage':
        """
        Create TradingSignalMessage from ML prediction
        """
        suggested_tp = getattr(prediction, 'suggested_tp_pct', 5.0)
        suggested_sl = getattr(prediction, 'suggested_sl_pct', 2.0)
        
        # Calculate actual TP/SL prices
        if side == 'long':
            take_profit = entry_price * (1 + suggested_tp / 100)
            stop_loss = entry_price * (1 - suggested_sl / 100)
        else:
            take_profit = entry_price * (1 - suggested_tp / 100)
            stop_loss = entry_price * (1 + suggested_sl / 100)
        
        # Risk/Reward
        risk_reward = suggested_tp / suggested_sl if suggested_sl > 0 else 0
        
        return TradingSignalMessage(
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            take_profit=take_profit,
            stop_loss=stop_loss,
            tp_pct=suggested_tp,
            sl_pct=suggested_sl,
            risk_reward=risk_reward,
            confidence=getattr(prediction, 'confidence', 0),
            predicted_mfe=getattr(prediction, 'predicted_mfe', 0),
            predicted_mae=getattr(prediction, 'predicted_mae', 0),
            horizon_minutes=getattr(prediction, 'horizon_minutes', 60),
            scenario=scenario,
            score=score
        )
