# City Pulse — Omnichannel Retail Analytics

## Project Overview
City Pulse is a multi-city omnichannel retail analytics pipeline built with Python (`pandas` and `numpy`) across **Mumbai, Pune, Bengaluru, Delhi, and Hyderabad** for 2025 transaction logs (`data/raw_data.csv`).

## Setup & Execution
1. Run `bash setup.sh` in the project root.
2. Select `./.venv/bin/python` in VS Code (`Python: Select Interpreter`).
3. Run the cleaning and analysis scripts sequentially:
   ```bash
   python scripts/clean.py
   python scripts/analysis.py