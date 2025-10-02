import logging
import os
from datetime import datetime

def setup_logger(doc_name, logger_name):
    """Sets up a logger that writes to a timestamped file in the document's log directory."""
    log_dir = os.path.join("v2", "output", doc_name, "logs")
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = os.path.join(log_dir, f"{logger_name}_{timestamp}.log")
    
    logger = logging.getLogger(f"{doc_name}_{logger_name}")
    logger.setLevel(logging.INFO)
    
    # Prevent duplicate handlers if called multiple times
    if not logger.handlers:
        # File handler
        fh = logging.FileHandler(log_filename)
        fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        logger.addHandler(fh)
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter('%(levelname)s - %(message)s'))
        logger.addHandler(ch)
        
    return logger
