from __future__ import annotations
import os
import json
import argparse
from typing import Optional
import settings
import pandas as pd
from tqdm import tqdm

from llm_clients import call_with_fallback, ALLOWED_CATEGORIES
from llm_schema import CaseCheckResult


def format_report(case_id: str, category: str, desc: str, image_path: str, r: CaseCheckResult) -> str:
    # This mimics your preferred “Case format” so you can quickly inspect results.
    lines = []
    lines.append(f"【實驗編號】{case_id}")
    lines.append("")
    lines.append("【變異類型】")
    lines.append(category or "")
    lines.append("")
    lines.append("【內容描述】")
    lines.append(desc or "")
    lines.append("")
    lines.append("【現地照片】")
    lines.append(image_path or "")
    lines.append("")
    lines.append("【比對結果】")
    lines.append(f"- type_vs_desc: {r.type_vs_desc}")
    lines.append(f"- desc_vs_photo: {r.desc_vs_photo}")
    lines.append(f"- overall: {r.overall}")
    if r.suggested_category:
        lines.append(f"- suggested_category: {r.suggested_category}")
    lines.append(f"- confidence: {r.confidence:.3f}")
    if r.photo_observations:
        lines.append("- photo_observations:")
        for x in r.photo_observations:
            lines.append(f"  - {x}")
    if r.issues:
        lines.append("- issues:")
        for x in r.issues:
            lines.append(f"  - {x}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="./data/outputs/cases_extracted_with_images.xlsx")
    parser.add_argument("--output", default="./data/outputs/cases_with_llm_results.xlsx")
    parser.add_argument("--log", default="./data/outputs/llm_results.jsonl")
    parser.add_argument("--limit", type=int, default=0, help="0 means all rows; otherwise only first N")
    parser.add_argument("--prefer", choices=["openai", "gemini"], default="openai")
    parser.add_argument("--openai_model", default=os.environ.get("OPENAI_MODEL", "gpt-4o-2024-08-06"))
    parser.add_argument("--gemini_model", default=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"))
    args = parser.parse_args()

    df = pd.read_excel(args.input)
    if args.limit and args.limit > 0:
        df = df.head(args.limit).copy()

    # Ensure required columns exist
    required = ["case_id", "變異類型", "內容描述", "image_path", "image_download_ok"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in input file: {missing}\n"
                         f"Make sure you run run_pipeline.py first to generate cases_extracted_with_images.xlsx")

    # Add result columns
    cols = [
        "llm_provider",
        "llm_error",
        "type_vs_desc",
        "desc_vs_photo",
        "overall",
        "suggested_category",
        "confidence",
        "issues",
        "photo_observations",
        "formatted_report",
    ]
    for c in cols:
        if c not in df.columns:
            df[c] = ""

    with open(args.log, "w", encoding="utf-8") as logf:
        for i, row in tqdm(df.iterrows(), total=len(df)):
            case_id = str(row["case_id"])
            category = str(row["變異類型"] or "").strip()
            desc = str(row["內容描述"] or "").strip()

            # Load image bytes if available
            image_bytes: Optional[bytes] = None
            img_path = str(row.get("image_path") or "").strip()
            ok = bool(row.get("image_download_ok"))

            if ok and img_path and os.path.exists(img_path):
                with open(img_path, "rb") as f:
                    image_bytes = f.read()

            # Call LLM with fallback
            result, provider, err = call_with_fallback(
                case_id=case_id,
                category=category,
                desc=desc,
                image_bytes=image_bytes,
                prefer=args.prefer,
                openai_model=args.openai_model,
                gemini_model=args.gemini_model,
            )

            df.at[i, "llm_provider"] = provider
            df.at[i, "llm_error"] = err or ""

            if result is None:
                logf.write(json.dumps({"case_id": case_id, "provider": provider, "error": err}, ensure_ascii=False) + "\n")
                continue

            # Enforce suggested_category to allowed list (safety)
            if result.suggested_category and result.suggested_category not in ALLOWED_CATEGORIES:
                result.suggested_category = None

            df.at[i, "type_vs_desc"] = result.type_vs_desc
            df.at[i, "desc_vs_photo"] = result.desc_vs_photo
            df.at[i, "overall"] = result.overall
            df.at[i, "suggested_category"] = result.suggested_category or ""
            df.at[i, "confidence"] = float(result.confidence)
            df.at[i, "issues"] = " | ".join(result.issues)
            df.at[i, "photo_observations"] = " | ".join(result.photo_observations)

            df.at[i, "formatted_report"] = format_report(
                case_id=case_id,
                category=category,
                desc=desc,
                image_path=img_path,
                r=result,
            )

            logf.write(result.model_dump_json(ensure_ascii=False) + "\n")

    df.to_excel(args.output, index=False)
    print(f"Saved -> {args.output}")
    print(f"Log -> {args.log}")


if __name__ == "__main__":
    main()
