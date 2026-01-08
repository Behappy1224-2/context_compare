from __future__ import annotations
from typing import List, Optional, Literal
from pydantic import BaseModel, Field


# You can tighten these labels later; keep them simple for evaluation now.
TypeVsDesc = Literal["match", "mismatch", "uncertain"]
DescVsPhoto = Literal["match", "mismatch", "uncertain", "no_image"]
Overall = Literal["consistent", "inconsistent", "uncertain"]


class CaseCheckResult(BaseModel):
    case_id: str = Field(description="Case ID, e.g., Case 001")
    provided_category: str = Field(description="原始變異類型")
    suggested_category: Optional[str] = Field(
        default=None,
        description="若判斷不一致，建議的變異類型（必須從允許清單中選一個或留空）",
    )

    type_vs_desc: TypeVsDesc = Field(description="變異類型 vs 內容描述")
    desc_vs_photo: DescVsPhoto = Field(description="內容描述 vs 現地照片")
    overall: Overall = Field(description="整體一致性")

    issues: List[str] = Field(description="不一致/可疑點（簡短條列）")
    photo_observations: List[str] = Field(description="照片可見的客觀重點（簡短條列；無圖則空）")

    confidence: float = Field(description="0~1 信心分數")
