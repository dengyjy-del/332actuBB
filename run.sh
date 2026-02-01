#!/bin/bash
# =============================================================================
# Bybit Trading Bot - Startup Script
# =============================================================================

# Set working directory to script location
cd "$(dirname "$0")"

# Activate virtual environment if exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Create required directories
mkdir -p data logs models/gb

# Run bot
python3 -m src.main --config config.yaml --log-level INFO --log-file logs/bot.log "$@"
