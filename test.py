import os
import re
import json
import time
import hashlib
from dataclasses import dataclass
from typing import Optional, Tuple, Dict
from urllib.parse import urlparse
import settings
import pandas as pd
import requests
from tqdm import tqdm
from dotenv import load_dotenv
load_dotenv()
def norm_text(x) -> str:
    """Normalize text fields: None/NaN -> '', trim, collapse whitespace."""
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass
    s = str(x).strip()
    s = re.sub(r"\s+", " ", s)
    return s

if __name__ == "__main__":
    x="Hello! Nice to meet you. My name is Jeff."
    print(norm_text(x))
    y=None
    print(norm_text(y))

    print("OPENAI_API_KEY:", (os.getenv("OPENAI_API_KEY")))
    print("GEMINI_API_KEY:", (os.getenv("GEMINI_API_KEY")))
    print("OPENAI_MODEL:", os.getenv("OPENAI_MODEL"))
    print("GEMINI_MODEL:", os.getenv("GEMINI_MODEL"))
    print("PREFER_PROVIDER:", os.getenv("PREFER_PROVIDER"))




