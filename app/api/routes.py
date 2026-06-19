"""FastAPI 라우트.

- POST /analyze        : 공시 분석 (text / dart)
- POST /analyze/pdf    : 공시 분석 (PDF 업로드)
- GET  /analyses       : 분석 목록
- GET  /analyses/{id}  : 분석 상세
"""
from __future__ import annotations

import json

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile

from app.schemas.disclosure import (
    AnalysisListResponse,
    AnalysisResult,
    AnalyzeRequest,
    AskRequest,
    AskResponse,
    DisclosureSource,
)
from app.services import pipeline
from app.storage import db

router = APIRouter()


@router.post("/analyze", response_model=AnalysisResult)
def analyze(req: AnalyzeRequest) -> AnalysisResult:
    """공시 분석 (source=text 또는 dart)."""
    if req.source == DisclosureSource.PDF:
        raise HTTPException(400, "PDF 는 /analyze/pdf 엔드포인트를 사용하세요.")
    return pipeline.analyze(req)


@router.post("/analyze/pdf", response_model=AnalysisResult)
async def analyze_pdf(
    file: UploadFile = File(..., description="공시 PDF"),
    company_name: str | None = Form(None),
    title: str | None = Form(None),
    questions: str | None = Form(None, description="질문 JSON 배열 문자열"),
) -> AnalysisResult:
    """공시 PDF 업로드 분석."""
    try:
        q_list = json.loads(questions) if questions else []
        if not isinstance(q_list, list):
            raise ValueError
    except ValueError:
        raise HTTPException(400, "questions 는 JSON 배열 문자열이어야 합니다.")

    data = await file.read()
    req = AnalyzeRequest(
        source=DisclosureSource.PDF,
        company_name=company_name,
        title=title or file.filename,
        questions=q_list,
    )
    return pipeline.analyze(req, pdf_bytes=data)


@router.get("/analyses", response_model=AnalysisListResponse)
def list_analyses(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    company: str | None = Query(None, description="기업명 필터 (마이페이지 탭)"),
) -> AnalysisListResponse:
    """마이페이지 목록 (장기 메모리 조회). company 로 기업별 필터."""
    items, total = db.list_analyses(limit=limit, offset=offset, company=company)
    return AnalysisListResponse(items=items, total=total)


@router.get("/companies", response_model=list[str])
def list_companies() -> list[str]:
    """마이페이지 탭 구성용 — 분석된 기업 목록."""
    return db.list_companies()


@router.get("/analyses/{analysis_id}", response_model=AnalysisResult)
def get_analysis(analysis_id: str) -> AnalysisResult:
    result = db.get_analysis(analysis_id)
    if not result:
        raise HTTPException(404, "분석을 찾을 수 없습니다.")
    return result


@router.post("/analyses/{analysis_id}/ask", response_model=AskResponse)
def ask(analysis_id: str, req: AskRequest) -> AskResponse:
    """분석된 공시에 대한 후속 질문 (대화형, 단기 메모리).

    req.history 를 주면 그 맥락을 쓰고, 비어 있으면 서버 저장 대화 내역을 사용한다.
    """
    try:
        return pipeline.ask(analysis_id, req.question, history=req.history)
    except ValueError as e:
        raise HTTPException(404, str(e))
