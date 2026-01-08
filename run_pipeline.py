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


# ----------------------------
# Config
# ----------------------------

@dataclass
class Config:
    input_excel: str = "./data/input.xlsx"
    out_dir: str = "./data/outputs"
    image_dir: str = "./data/images"

    # Download behavior
    timeout_sec: int = 15
    retries: int = 3
    backoff_sec: float = 1.0
    max_image_mb: int = 4
    user_agent: str = "CaseChecker/0.1 (+local PoC)"

    # Save strategy
    # "case_id" -> images saved as Case_001.ext
    # "category/case_id" -> images saved as <category>/Case_001.ext
    save_mode: str = "case_id"  # or "category/case_id"


# ----------------------------
# Helpers
# ----------------------------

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


def is_probably_url(s: str) -> bool:
    if not s:
        return False
    try:
        u = urlparse(s)
        return u.scheme in ("http", "https") and bool(u.netloc)
    except Exception:
        return False


def safe_filename(name: str) -> str:
    """Make a string safe for folder/file names."""
    name = name.strip()
    # Replace spaces and forbidden characters on Windows/macOS/Linux
    name = re.sub(r'[\\/:*?"<>|]+', "_", name)
    name = re.sub(r"\s+", "_", name)
    return name[:80] if len(name) > 80 else name


def guess_ext_from_content_type(content_type: str) -> Optional[str]:
    """Map common image content-type to file extension."""
    ct = (content_type or "").lower()
    if "image/jpeg" in ct or "image/jpg" in ct:
        return ".jpg"
    if "image/png" in ct:
        return ".png"
    if "image/webp" in ct:
        return ".webp"
    if "image/gif" in ct:
        return ".gif"
    # Sometimes servers return octet-stream; fallback later
    return None


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ----------------------------
# Core: Excel extraction
# ----------------------------

def load_and_extract_cases(excel_path: str) -> pd.DataFrame:
    df = pd.read_excel(excel_path)

    required_cols = ["變異類型", "內容描述", "現地照片(URL)"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}\nAvailable columns: {list(df.columns)}")

    cases = pd.DataFrame({
        "source_row": df.index.astype(int),
        "變異類型": df["變異類型"].map(norm_text),
        "內容描述": df["內容描述"].map(norm_text),
        "現地照片(URL)": df["現地照片(URL)"].map(norm_text),
    })

    cases.insert(0, "case_id", [f"Case {i:03d}" for i in range(1, len(cases) + 1)])

    # Validation flags
    cases["has_category"] = cases["變異類型"].ne("")
    cases["has_description"] = cases["內容描述"].ne("")
    cases["url_is_valid"] = cases["現地照片(URL)"].map(is_probably_url)

    return cases


# ----------------------------
# Core: Image download
# ----------------------------

def download_image(url: str, cfg: Config) -> Tuple[Optional[bytes], Dict]:
    """
    Returns (image_bytes or None, meta dict).
    meta contains status, http code, content-type, error.
    """
    headers = {"User-Agent": cfg.user_agent}
    last_err = None

    for attempt in range(1, cfg.retries + 1):
        try:
            r = requests.get(url, headers=headers, timeout=cfg.timeout_sec, stream=True)
            status_code = r.status_code

            if status_code != 200:
                last_err = f"HTTP {status_code}"
                time.sleep(cfg.backoff_sec * attempt)
                continue

            content_type = r.headers.get("Content-Type", "")
            # read content
            data = r.content

            # size check
            if len(data) > cfg.max_image_mb * 1024 * 1024:
                return None, {
                    "download_ok": False,
                    "status_code": status_code,
                    "content_type": content_type,
                    "error": f"Image too large: {len(data)/1024/1024:.2f} MB > {cfg.max_image_mb} MB",
                }

            # quick sanity check: should be an image
            if "image" not in (content_type or "").lower():
                # Some servers mislabel content-type, but still returns image bytes.
                # We'll still allow it, but mark warning.
                return data, {
                    "download_ok": True,
                    "status_code": status_code,
                    "content_type": content_type,
                    "warning": "Content-Type is not image; saved anyway",
                }

            return data, {
                "download_ok": True,
                "status_code": status_code,
                "content_type": content_type,
            }

        except Exception as e:
            last_err = str(e)
            time.sleep(cfg.backoff_sec * attempt)

    return None, {"download_ok": False, "error": last_err}


def save_image_bytes(case_id: str, category: str, url: str, image_bytes: bytes, meta: Dict, cfg: Config) -> Tuple[str, str]:
    """
    Save bytes to disk. Returns (saved_path, sha256).
    Extension guessed from content-type, else from URL, else '.jpg'.
    """
    os.makedirs(cfg.image_dir, exist_ok=True)

    content_type = meta.get("content_type", "")
    ext = guess_ext_from_content_type(content_type)

    # fallback: try to infer ext from URL path
    if not ext:
        path = urlparse(url).path.lower()
        for cand in [".jpg", ".jpeg", ".png", ".webp", ".gif"]:
            if path.endswith(cand):
                ext = ".jpg" if cand == ".jpeg" else cand
                break

    if not ext:
        ext = ".jpg"

    sha = hash_bytes(image_bytes)

    if cfg.save_mode == "category/case_id":
        cat_dir = os.path.join(cfg.image_dir, safe_filename(category) or "UNKNOWN")
        os.makedirs(cat_dir, exist_ok=True)
        filename = f"{case_id.replace(' ', '_')}{ext}"
        save_path = os.path.join(cat_dir, filename)
    else:
        filename = f"{case_id.replace(' ', '_')}{ext}"
        save_path = os.path.join(cfg.image_dir, filename)

    with open(save_path, "wb") as f:
        f.write(image_bytes)

    return save_path, sha


# ----------------------------
# Pipeline runner
# ----------------------------

def run(cfg: Config):
    os.makedirs(cfg.out_dir, exist_ok=True)
    os.makedirs(cfg.image_dir, exist_ok=True)

    print(f"[1/3] Loading Excel: {cfg.input_excel}")
    cases = load_and_extract_cases(cfg.input_excel)

    # Save extracted baseline
    extracted_path = os.path.join(cfg.out_dir, "cases_extracted.xlsx")
    cases.to_excel(extracted_path, index=False)
    print(f"Saved extracted cases -> {extracted_path}")

    # Download images
    print(f"[2/3] Downloading images -> {cfg.image_dir}")
    logs_path = os.path.join(cfg.out_dir, "download_log.jsonl")

    # Add result columns
    cases["image_download_ok"] = False
    cases["image_path"] = ""
    cases["image_sha256"] = ""
    cases["download_error"] = ""
    cases["http_status"] = ""
    cases["content_type"] = ""

    with open(logs_path, "w", encoding="utf-8") as logf:
        for i, row in tqdm(cases.iterrows(), total=len(cases)):
            case_id = row["case_id"]
            category = row["變異類型"]
            url = row["現地照片(URL)"]

            record = {
                "case_id": case_id,
                "source_row": int(row["source_row"]),
                "category": category,
                "url": url
            }

            if not (row["has_category"] and row["has_description"] and row["url_is_valid"]):
                err = "Missing required field(s) or invalid URL"
                cases.at[i, "download_error"] = err
                record["download_ok"] = False
                record["error"] = err
                logf.write(json.dumps(record, ensure_ascii=False) + "\n")
                continue

            img_bytes, meta = download_image(url, cfg)
            record.update(meta)

            if img_bytes is None:
                cases.at[i, "image_download_ok"] = False
                cases.at[i, "download_error"] = meta.get("error", "Unknown error")
                cases.at[i, "http_status"] = str(meta.get("status_code", ""))
                cases.at[i, "content_type"] = str(meta.get("content_type", ""))
                logf.write(json.dumps(record, ensure_ascii=False) + "\n")
                continue

            try:
                img_path, sha = save_image_bytes(case_id, category, url, img_bytes, meta, cfg)
                cases.at[i, "image_download_ok"] = True
                cases.at[i, "image_path"] = img_path
                cases.at[i, "image_sha256"] = sha
                cases.at[i, "http_status"] = str(meta.get("status_code", ""))
                cases.at[i, "content_type"] = str(meta.get("content_type", ""))
                logf.write(json.dumps(record | {"image_path": img_path, "sha256": sha}, ensure_ascii=False) + "\n")
            except Exception as e:
                cases.at[i, "image_download_ok"] = False
                cases.at[i, "download_error"] = f"Save error: {e}"
                logf.write(json.dumps(record | {"download_ok": False, "error": f"Save error: {e}"}, ensure_ascii=False) + "\n")

    # Save outputs with image paths
    out_excel = os.path.join(cfg.out_dir, "cases_extracted_with_images.xlsx")
    cases.to_excel(out_excel, index=False)
    print(f"[3/3] Done. Saved -> {out_excel}")
    print(f"Download log -> {logs_path}")
    
    from category_stats import write_category_stats_from_cases_df

    stats_path = write_category_stats_from_cases_df(cases, out_dir=cfg.out_dir)
    print(f"Category stats saved -> {stats_path}")

    # Summary
    ok = int(cases["image_download_ok"].sum())
    print(f"Image download success: {ok}/{len(cases)} ({ok/len(cases)*100:.1f}%)")


if __name__ == "__main__":
    cfg = Config(
        input_excel="./data/input.xlsx",
        out_dir="./data/outputs",
        image_dir="./data/images",
        save_mode="case_id",  # change to "category/case_id" if you want subfolders by category
    )
    run(cfg)
