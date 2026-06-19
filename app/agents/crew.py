"""CrewAI 기반 3-Agent 구성.

- Summary Agent      : 공시 핵심 요약
- QA Agent           : 근거(RAG) 기반 질의응답
- Verification Agent : 답변의 근거 충실도 검증

개선:
- QA 단계에서 Agent의 tool 호출에만 의존하지 않고,
  run_qa() 내부에서 먼저 VectorStore.search()를 실행해 근거를 확보한다.
- 확보한 citations를 QA 프롬프트에 직접 주입한다.
- QAResult.citations가 비어 있으면 사전 검색한 citations로 보정한다.
"""
from __future__ import annotations

import os

import litellm
from crewai import Agent, Crew, LLM, Process, Task

# o4-mini 같은 추론 모델은 'stop'/'temperature' 등 일부 파라미터를 거부한다.
# litellm 이 지원하지 않는 파라미터를 자동으로 제거하도록 설정.
litellm.drop_params = True

from app.agents.tools import make_disclosure_search_tool
from app.config import get_settings
from app.rag.vectorstore import get_vector_store
from app.schemas.disclosure import (
    ChatTurn,
    Citation,
    QAResult,
    SummaryResult,
    VerificationResult,
)

# 요약 시 에이전트에 직접 넣어줄 본문 최대 길이
_MAX_OVERVIEW_CHARS = 12000

# QA 프롬프트에 넣을 citation quote 길이 제한
_MAX_CITATION_CHARS = 1400


def _llm(model: str) -> LLM:
    settings = get_settings()
    os.environ["OPENAI_API_KEY"] = settings.openai_api_key
    return LLM(
        model=model,
        api_key=settings.openai_api_key,
        additional_drop_params=["stop"],
    )


# ============================================================
# Summary Agent
# ============================================================
def run_summary(analysis_id: str, full_text: str) -> SummaryResult:
    settings = get_settings()
    overview = full_text[:_MAX_OVERVIEW_CHARS]
    search_tool = make_disclosure_search_tool(analysis_id, settings.top_k)

    agent = Agent(
        role="공시 요약 전문가",
        goal="공시의 핵심을 정확하고 간결하게 요약한다. 수치·일자·계약상대방 같은 사실은 반드시 원문 근거로 뒷받침한다.",
        backstory="너는 금융감독원 전자공시를 오래 분석해 온 애널리스트다. 과장이나 추측 없이 사실만 요약한다.",
        llm=_llm(settings.litellm_summary_model),
        tools=[search_tool],
        verbose=False,
        allow_delegation=False,
    )

    task = Task(
        description=(
            "다음 공시 원문을 분석해 구조화된 요약을 작성하라.\n"
            "- headline: 한 줄 핵심\n"
            "- key_points: 투자자가 알아야 할 핵심 3~6개\n"
            "- summary: 3~5문장 본문 요약\n"
            "- citations: 핵심 수치/사실의 근거. disclosure_search 툴로 검색해 "
            "실제 chunk_id 와 quote 를 채워라. 근거가 없으면 비워라.\n\n"
            "=== 공시 원문(일부) ===\n{overview}"
        ),
        expected_output="SummaryResult 스키마에 맞는 구조화 결과",
        agent=agent,
        output_pydantic=SummaryResult,
    )

    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
    result = crew.kickoff(inputs={"overview": overview})
    return _as_pydantic(result, SummaryResult)


# ============================================================
# QA Agent
# ============================================================
def run_qa(
    analysis_id: str,
    question: str,
    history: list[ChatTurn] | None = None,
) -> QAResult:
    """근거 기반 질의응답.

    개선 방식:
    - QA Agent 실행 전에 먼저 VectorStore.search()로 근거 문단을 가져온다.
    - 가져온 근거를 프롬프트에 직접 삽입한다.
    - Agent가 citations를 비워도, 사전 검색한 citations를 결과에 보정한다.
    """
    settings = get_settings()

    # 1) 먼저 RAG 검색을 직접 수행한다.
    citations = get_vector_store().search(
        analysis_id,
        question,
        top_k=settings.top_k,
        candidate_k=settings.candidate_k,
        rerank=settings.rerank_enabled,
    )

    history_block = _format_history(history)
    evidence_block = _format_citations_for_prompt(citations)

    # 기존 tool도 유지한다. 다만 이제 tool 호출에만 의존하지 않는다.
    search_tool = make_disclosure_search_tool(analysis_id, settings.top_k)

    agent = Agent(
        role="공시 질의응답 전문가",
        goal="제공된 공시 근거에만 기반해 질문에 답한다. 근거가 없으면 모른다고 답한다.",
        backstory="너는 근거 없는 추측을 절대 하지 않는다. 모든 답변은 제공된 원문 인용으로 뒷받침한다.",
        llm=_llm(settings.litellm_qa_model),
        tools=[search_tool],
        verbose=False,
        allow_delegation=False,
    )

    task = Task(
        description=(
            "{history_block}"
            "다음 질문에 답하라.\n"
            "현재 질문: {question}\n\n"
            "=== 사전 검색된 공시 근거 ===\n"
            "{evidence_block}\n\n"
            "답변 규칙:\n"
            "1. 위 '사전 검색된 공시 근거' 안에서 확인되는 내용만 사용하라.\n"
            "2. 근거 안에 질문의 답이 명시되어 있으면 반드시 답하라.\n"
            "3. 답이 수치라면 숫자와 단위를 그대로 제시하라.\n"
            "4. 근거가 부족할 때만 answerable=false로 두고, answer에는 '공시에서 확인할 수 없음'이라고 적어라.\n"
            "5. citations에는 실제 사용한 근거의 chunk_id, section_title, quote를 넣어라.\n"
            "6. 이전 대화는 질문 해석에만 사용하고, 사실 근거는 반드시 공시 근거에서 가져와라.\n"
            "7. 필요한 경우 disclosure_search 툴을 추가로 사용할 수 있지만, 위 사전 검색 근거를 우선 사용하라."
        ),
        expected_output="QAResult 스키마에 맞는 구조화 결과",
        agent=agent,
        output_pydantic=QAResult,
    )

    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
    result = crew.kickoff(
        inputs={
            "question": question,
            "history_block": history_block,
            "evidence_block": evidence_block,
        }
    )

    qa = _as_pydantic(result, QAResult)

    if not qa.question:
        qa.question = question

    # 2) citations 보정
    # Agent가 근거를 보고도 citations를 비우는 경우가 있어, 사전 검색 citations를 보정한다.
    if citations and not qa.citations:
        qa.citations = citations

    # 3) answerable 보정
    # citations가 있는데 answerable=false로 나오는 경우가 있어, 단정적으로 바꾸지는 않고
    # "공시에서 확인할 수 없음" 답변이면 그대로 두되 citations만 보존한다.
    if not citations:
        qa.answerable = False
        if not qa.answer:
            qa.answer = "공시에서 확인할 수 없음"

    return qa


def _format_citations_for_prompt(citations: list[Citation]) -> str:
    """QA 프롬프트에 넣을 근거 블록을 만든다."""
    if not citations:
        return "(검색된 근거 없음)"

    blocks: list[str] = []

    for i, c in enumerate(citations, 1):
        quote = (c.quote or "").strip()
        if len(quote) > _MAX_CITATION_CHARS:
            quote = quote[:_MAX_CITATION_CHARS] + " ..."

        blocks.append(
            "\n".join(
                [
                    f"[근거 {i}]",
                    f"chunk_id: {c.chunk_id}",
                    f"section_title: {c.section_title or '-'}",
                    f"score: {c.score if c.score is not None else '-'}",
                    "quote:",
                    quote,
                ]
            )
        )

    return "\n\n".join(blocks)


def _format_history(history: list[ChatTurn] | None) -> str:
    if not history:
        return ""

    lines = []
    for t in history:
        who = "사용자" if t.role == "user" else "AI"
        lines.append(f"{who}: {t.content}")

    return "=== 이전 대화 ===\n" + "\n".join(lines) + "\n\n"


# ============================================================
# Verification Agent
# ============================================================
def run_verification(
    target: str,
    answer: str,
    citations: list[Citation],
    golden_answer: str | None = None,
) -> VerificationResult:
    settings = get_settings()

    cite_text = "\n".join(
        f"[{c.chunk_id}] ({c.section_title or '-'}) {c.quote}" for c in citations
    ) or "(제공된 근거 없음)"

    golden_block = (
        f"\n\n=== 골든셋 정답(참고) ===\n{golden_answer}" if golden_answer else ""
    )

    agent = Agent(
        role="공시 답변 검증관",
        goal="답변이 제공된 근거에 충실한지 엄격히 검증한다. 근거를 벗어난 주장(환각)을 잡아낸다.",
        backstory="너는 깐깐한 감사관이다. 근거에 명시되지 않은 내용은 모두 문제로 표시한다.",
        llm=_llm(settings.litellm_verification_model),
        verbose=False,
        allow_delegation=False,
    )

    task = Task(
        description=(
            "아래 답변이 근거에 충실한지 검증하라.\n\n"
            f"=== 검증 대상 ===\n{target}\n\n"
            f"=== 답변 ===\n{answer}\n\n"
            f"=== 근거 ===\n{cite_text}{golden_block}\n\n"
            "판정 기준:\n"
            "- verdict: pass(근거에 부합) / partial(일부만 근거 있음) / fail(근거 없음·환각)\n"
            "- grounded_score: 0~1 근거 충실도\n"
            "- reason: 판정 이유\n"
            "- issues: 근거를 벗어난 구체적 문제점 목록 (없으면 빈 배열)\n"
            "골든셋 정답이 주어졌다면 답변이 그와 사실적으로 일치하는지도 함께 평가하라."
        ),
        expected_output="VerificationResult 스키마에 맞는 구조화 결과",
        agent=agent,
        output_pydantic=VerificationResult,
    )

    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
    result = crew.kickoff()

    vr = _as_pydantic(result, VerificationResult)
    if not vr.target:
        vr.target = target

    return vr


# ============================================================
# 헬퍼
# ============================================================
def _as_pydantic(crew_output, model_cls):
    """CrewOutput 에서 pydantic 결과를 안전하게 꺼낸다."""
    obj = getattr(crew_output, "pydantic", None)
    if isinstance(obj, model_cls):
        return obj

    data = getattr(crew_output, "json_dict", None)
    if isinstance(data, dict):
        return model_cls.model_validate(data)

    raise ValueError(f"{model_cls.__name__} 결과 파싱 실패: {crew_output!r}")