import logging
import os
import json
from datetime import datetime

def setup_curl_logger(doc_name):
    """Sets up a logger specifically for cURL commands and responses."""
    # Get project root (parent of v2 folder)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log_dir = os.path.join(project_root, "log")
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = os.path.join(log_dir, f"curl_{doc_name}_{timestamp}.sh")

    logger = logging.getLogger(f"{doc_name}_curl_{timestamp}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Clear any existing handlers to prevent duplicates
    logger.handlers.clear()

    fh = logging.FileHandler(log_filename)
    fh.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(fh)

    return logger

def log_openai_curl(logger, model, messages):
    """Logs the equivalent cURL command for an OpenAI request."""
    api_key = os.getenv("OPENAI_API_KEY", "YOUR_API_KEY")
    data = {
        "model": model,
        "messages": messages,
        "stream": True
    }

    curl_command = f"""#!/bin/bash
# OpenAI API Call - {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

curl https://api.openai.com/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer {api_key}" \\
  -d '{json.dumps(data, indent=2)}'
"""
    logger.info(curl_command)

def log_ollama_curl(logger, model, prompt):
    """Logs the equivalent cURL command for an Ollama request."""
    data = {
        "model": model,
        "prompt": prompt,
        "stream": True
    }

    curl_command = f"""#!/bin/bash
# Ollama API Call - {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

curl http://localhost:11434/api/generate \\
  -d '{json.dumps(data, indent=2)}'
"""
    logger.info(curl_command)

