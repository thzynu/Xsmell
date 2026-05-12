# logging_config.py

import logging
import os


# ==========================================
# CREATE LOGS FOLDER
# ==========================================

os.makedirs("logs", exist_ok=True)


# ==========================================
# LOG FILE PATH
# ==========================================

LOG_FILE = "logs/xsmell.log"


# ==========================================
# LOGGING CONFIGURATION
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ]
)


# ==========================================
# LOGGER INSTANCE
# ==========================================

logger = logging.getLogger("XSMELL")


# ==========================================
# TEST RUN
# ==========================================

if __name__ == "__main__":
    logger.info("Logging system initialized successfully.")
    print("Logging config loaded successfully.")