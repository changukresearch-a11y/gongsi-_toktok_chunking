"""공시 원문을 검색 가능한 청크로 분할한다.

개선 목적:
- DART 사업보고서 표 안의 날짜/숫자/퍼센트 값이 section_title로 오인식되는 문제 방지
- 의미 있는 섹션 제목만 section_title 메타데이터로 남김
- 긴 섹션은 문자 수 기준 슬라이딩 윈도우로 분할하되, 기존 인터페이스는 유지

주의:
- 이 파일을 수정한 뒤에는 기존 corpus_eval_* 컬렉션을 반드시 재적재해야 한다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Chunk:
    chunk_id: str
    text: str
    section_title: str | None = None
    order: int = 0
    meta: dict = field(default_factory=dict)


# 섹션 제목으로 인정할 수 있는 대표 패턴
# 예:
#   1. 회사의 개요
#   2) 주요 제품 및 서비스
#   가. 연결대상 종속회사 현황
#   나. 보고기간종료일 현재 자기주식의 내역은 다음과 같습니다.
#   II. 사업의 내용
#   제1조 목적
_SECTION_MARKER_RE = re.compile(
    r"^\s*("
    r"제\s*\d+\s*[조항호]"          # 제1조, 제2항
    r"|[0-9]{1,2}[\.\)]"            # 1. 1)
    r"|[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]+[\.\)]"    # Ⅰ. Ⅱ.
    r"|[IVX]{1,5}[\.\)]"            # I. II.
    r"|[가-힣][\.\)]"               # 가. 나.
    r")\s+"
)

# 제목 없이 단독으로 나오면 섹션이 아니라 표 값일 가능성이 큰 패턴
_DATE_RE = re.compile(r"^\s*\d{4}[./-]\d{1,2}[./-]\d{1,2}\s*$")
_DATE_RANGE_RE = re.compile(
    r"^\s*\d{4}[./-]\d{1,2}[./-]\d{1,2}\s*~\s*\d{4}[./-]\d{1,2}[./-]\d{1,2}\s*$"
)
_PERCENT_RE = re.compile(r"^\s*[-+]?\d+(?:\.\d+)?\s*%\s*$")
_NUMBER_ONLY_RE = re.compile(r"^\s*[-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*$")
_SIMPLE_YEAR_MONTH_RE = re.compile(r"^\s*\d{4}[./-]\d{1,2}\s*$")

# 표 안에서 섹션처럼 오인식되기 쉬운 짧은 숫자/날짜류
_NUMERIC_LIKE_CHARS_RE = re.compile(r"^[0-9,\.\-\+\s%~/()]+$")


def split_into_chunks(
    text: str,
    *,
    chunk_size: int = 800,
    overlap: int = 120,
    id_prefix: str = "c",
) -> list[Chunk]:
    """텍스트를 섹션 인식 + 슬라이딩 윈도우로 청킹한다."""
    text = _normalize(text)
    if not text:
        return []

    # 1) 섹션 경계로 1차 분할
    blocks: list[tuple[str | None, str]] = []
    current_title: str | None = None
    buffer: list[str] = []

    for raw_line in text.split("\n"):
        line = raw_line.strip()

        if _looks_like_section(line):
            if buffer:
                blocks.append((current_title, "\n".join(buffer).strip()))
                buffer = []
            current_title = line
        else:
            buffer.append(raw_line)

    if buffer:
        blocks.append((current_title, "\n".join(buffer).strip()))

    # 2) 각 블록을 chunk_size 기준으로 2차 분할
    chunks: list[Chunk] = []
    idx = 0

    for section_title, body in blocks:
        if not body:
            continue

        for piece in _window(body, chunk_size, overlap):
            chunks.append(
                Chunk(
                    chunk_id=f"{id_prefix}-{idx:04d}",
                    text=piece,
                    section_title=section_title,
                    order=idx,
                )
            )
            idx += 1

    return chunks


def _looks_like_section(line: str) -> bool:
    """한 줄이 섹션 제목인지 보수적으로 판단한다.

    기존 문제:
    - 1975.12.01
    - 2026.01.02 ~ 2026.01.31
    - 30.1%
    - 99.0
    같은 표 안의 날짜/숫자가 section_title로 오인식됨.

    개선 원칙:
    - 숫자/날짜/퍼센트만 있는 줄은 섹션으로 보지 않는다.
    - 너무 긴 줄은 섹션으로 보지 않는다.
    - 의미 있는 한글 또는 영문 제목 성분이 있어야 한다.
    - 섹션 머리표가 있거나, 주요 보고서 제목 키워드가 있어야 한다.
    """
    line = (line or "").strip()
    if not line:
        return False

    # 너무 긴 문장은 제목이 아니라 본문/표 행일 가능성이 큼
    if len(line) > 90:
        return False

    # 날짜, 날짜 범위, 퍼센트, 단순 숫자, 연월은 섹션이 아님
    if _is_numeric_like_line(line):
        return False

    # 한글/영문이 너무 적으면 표 값일 가능성이 큼
    if not _has_meaningful_letters(line):
        return False

    # 주요 보고서 대제목/중제목 키워드
    if _has_report_heading_keyword(line):
        return True

    # 일반 섹션 머리표 + 의미 있는 제목
    if _SECTION_MARKER_RE.match(line):
        # 머리표 뒤에도 한글/영문 단어가 있어야 함
        tail = _SECTION_MARKER_RE.sub("", line, count=1).strip()
        if len(tail) < 2:
            return False
        if _is_numeric_like_line(tail):
            return False
        return _has_meaningful_letters(tail)

    return False


def _is_numeric_like_line(line: str) -> bool:
    """섹션 제목이 아니라 표 숫자/날짜 값으로 보이는지 판단."""
    s = (line or "").strip()
    if not s:
        return True

    if _DATE_RE.match(s):
        return True
    if _DATE_RANGE_RE.match(s):
        return True
    if _PERCENT_RE.match(s):
        return True
    if _NUMBER_ONLY_RE.match(s):
        return True
    if _SIMPLE_YEAR_MONTH_RE.match(s):
        return True

    # 숫자/기호만으로 구성된 줄은 섹션이 아님
    if _NUMERIC_LIKE_CHARS_RE.match(s):
        return True

    # 예: "2025.04.07 ~ 2026.01.31" 주변 변형 대응
    no_space = re.sub(r"\s+", "", s)
    if re.match(r"^\d{4}[./-]\d{1,2}[./-]\d{1,2}~\d{4}[./-]\d{1,2}[./-]\d{1,2}$", no_space):
        return True

    return False


def _has_meaningful_letters(line: str) -> bool:
    """섹션 제목으로 볼 만한 한글/영문 글자가 충분히 있는지 판단."""
    korean = re.findall(r"[가-힣]", line)
    english = re.findall(r"[A-Za-z]", line)

    # 한글 2자 이상이면 의미 있는 제목 가능성
    if len(korean) >= 2:
        return True

    # 영문 제목도 일부 허용. 예: DX, DS, Harman 등
    if len(english) >= 3:
        return True

    return False


def _has_report_heading_keyword(line: str) -> bool:
    """보고서에서 자주 나오는 제목 키워드 기반 보조 판정."""
    keywords = (
        "회사의 개요",
        "사업의 내용",
        "재무에 관한 사항",
        "감사인의 감사의견",
        "이사회",
        "주주에 관한 사항",
        "임원 및 직원",
        "계열회사",
        "타법인출자",
        "주식의 총수",
        "의결권",
        "배당",
        "자본금",
        "연결대상",
        "종속회사",
        "종속기업",
        "생산능력",
        "생산실적",
        "가동률",
        "수주상황",
        "우발부채",
        "자기주식",
        "기타자본항목",
        "사업결합",
        "연결재무제표",
        "재무제표",
        "주석",
    )
    return any(k in line for k in keywords)


def _window(text: str, size: int, overlap: int) -> list[str]:
    """문자 수 기준 슬라이딩 윈도우.

    현재 단계에서는 기존 구조를 유지한다.
    표 전처리 개선은 app/data/dart.py에서 별도 진행하는 것이 안전하다.
    """
    text = text.strip()
    if not text:
        return []

    if len(text) <= size:
        return [text]

    step = max(size - overlap, 1)
    out: list[str] = []

    for start in range(0, len(text), step):
        piece = text[start : start + size].strip()
        if piece:
            out.append(piece)
        if start + size >= len(text):
            break

    return out


def _normalize(text: str) -> str:
    """기본 공백 정규화."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
