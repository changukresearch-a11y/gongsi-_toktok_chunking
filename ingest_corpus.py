"""공시 코퍼스 적재 — 여러 기업의 다개년 공시를 Chroma에 저장.

프로젝트 선별 기준:
- A 정기공시: 포함
- B 주요사항보고: 포함
- C 발행공시: 포함
- F 외부감사관련: 포함
- I 거래소공시: 포함
- D 지분공시: 아래 보고서명만 포함
  1) 주식등의 대량보유상황보고서
  2) 최대주주등소유주식변동신고서
- E/G/H/J: 기본 제외

추가 기준:
- report_year 기준으로 --year-min ~ --year-max 범위만 적재
- pblntf_ty가 I여도 보고서명이 최대주주/대량보유 관련이면 report_group=ownership으로 재분류

목표:
- 2개 기업 × 최근 3개년 공시 적재
- 하나의 collection에 여러 기업 공시를 함께 저장
- corp_code, corp_name, report_year, report_group metadata 저장
- dry-run으로 적재 대상 공시 목록 먼저 확인

사용 예시:
    python ingest_corpus.py --dry-run

    python ingest_corpus.py `
      --companies 삼성전자,현대자동차 `
      --bgn 20240101 `
      --end 20260331 `
      --year-min 2023 `
      --year-max 2025 `
      --collection-name finance_disclosures_2corp_3y `
      --report-groups annual,semi,quarter,major,ownership,buyback,issuance,audit,exchange `
      --dry-run

    python ingest_corpus.py `
      --companies 삼성전자,현대자동차 `
      --bgn 20240101 `
      --end 20260331 `
      --year-min 2023 `
      --year-max 2025 `
      --collection-name finance_disclosures_2corp_3y `
      --report-groups annual,semi,quarter,major,ownership,buyback,issuance,audit,exchange `
      --reset
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from typing import Any

from app.config import get_settings
from app.data import dart
from app.rag.chunker import split_into_chunks
from app.rag.vectorstore import get_vector_store


DEFAULT_COMPANIES = ["삼성전자", "현대자동차"]

# 처리 순서: 비교적 작은 공시부터 처리하고, 큰 정기공시(A)는 마지막에 처리한다.
# 프로젝트 포함 기준: I/B/C/F/A + D 일부
PBLNTF_TYPE_ORDER = ["I", "B", "C", "F", "D", "A"]

D_INCLUDE_REPORT_NAMES = (
    "주식등의 대량보유상황보고서",
    "최대주주등소유주식변동신고서",
)

D_EXCLUDE_REPORT_NAMES = (
    "임원ㆍ주요주주특정증권등소유상황보고서",
    "임원·주요주주특정증권등소유상황보고서",
)

BUYBACK_KEYWORDS = (
    "자기주식",
    "자사주",
    "주식소각",
    "주식 소각",
    "소각결정",
    "취득결정",
    "처분결정",
)

REPORT_GROUP_TO_PBLNTF_TYPES = {
    "annual": {"A"},
    "semi": {"A"},
    "quarter": {"A"},
    "regular": {"A"},
    "major": {"B"},
    "buyback": {"B"},
    "issuance": {"C"},
    "audit": {"F"},
    "exchange": {"I"},
    # 최대주주등소유주식변동신고서가 I로 잡히는 경우가 있어 ownership은 D와 I를 모두 조회한다.
    "ownership": {"D", "I"},
}

DEFAULT_REPORT_GROUPS = [
    "annual",
    "semi",
    "quarter",
    "major",
    "ownership",
    "buyback",
    "issuance",
    "audit",
    "exchange",
]

DEFAULT_YEAR_MIN = 2023
DEFAULT_YEAR_MAX = 2025


@dataclass(frozen=True)
class CorpTarget:
    corp_code: str
    corp_name: str


def parse_csv(value: str | None) -> list[str]:
    if value is None:
        return []

    items: list[str] = []
    for raw in str(value).split(","):
        item = raw.strip()
        if item:
            items.append(item)

    return items


def normalize_report_groups(raw_groups: str | None) -> set[str]:
    groups = parse_csv(raw_groups)

    if not groups:
        groups = list(DEFAULT_REPORT_GROUPS)

    allowed = set(REPORT_GROUP_TO_PBLNTF_TYPES)
    invalid = [group for group in groups if group not in allowed]

    if invalid:
        raise ValueError(
            "지원하지 않는 report_group입니다: "
            + ", ".join(invalid)
            + "\n허용값: "
            + ", ".join(sorted(allowed))
        )

    return set(groups)


def pblntf_types_for_groups(groups: set[str]) -> list[str]:
    selected_types: set[str] = set()

    for group in groups:
        selected_types.update(REPORT_GROUP_TO_PBLNTF_TYPES[group])

    return [code for code in PBLNTF_TYPE_ORDER if code in selected_types]


def safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def compact_text(value: Any) -> str:
    text = safe_str(value)
    text = text.replace(" ", "")
    text = text.replace("\u3000", "")
    return text


def resolve_corp_targets(companies_raw: str | None, corp_codes_raw: str | None) -> list[CorpTarget]:
    companies = parse_csv(companies_raw)
    corp_codes = parse_csv(corp_codes_raw)

    if not companies and not corp_codes:
        companies = list(DEFAULT_COMPANIES)

    targets: list[CorpTarget] = []

    if corp_codes:
        if companies and len(companies) != len(corp_codes):
            raise ValueError(
                "--corp-codes와 --companies를 함께 쓸 때는 개수가 같아야 합니다. "
                f"corp_codes={len(corp_codes)}, companies={len(companies)}"
            )

        for idx, corp_code in enumerate(corp_codes):
            corp_name = companies[idx] if companies else corp_code
            targets.append(CorpTarget(corp_code=corp_code, corp_name=corp_name))

        return targets

    for company in companies:
        candidates = dart.find_corp_code(company)

        if not candidates:
            print(f"❌ {company} corp_code 없음")
            continue

        first = candidates[0]
        corp_code = safe_str(first.get("corp_code"))
        corp_name = safe_str(first.get("corp_name")) or company

        if not corp_code:
            print(f"❌ {company} corp_code 값이 비어 있습니다.")
            continue

        targets.append(CorpTarget(corp_code=corp_code, corp_name=corp_name))

    return targets


def list_all(corp_code: str, bgn: str, end: str, pblntf_ty: str) -> list[dict]:
    """DART 목록 API에서 페이지네이션을 포함해 전체 목록을 가져온다."""
    out: list[dict] = []
    page = 1

    while True:
        data = dart.list_disclosures(
            corp_code=corp_code,
            bgn_de=bgn,
            end_de=end,
            pblntf_ty=pblntf_ty,
            page_no=page,
            page_count=100,
        )

        out.extend(data.get("list", []))

        total_page = int(data.get("total_page", 1) or 1)
        if page >= total_page:
            break

        page += 1

    return out


def report_name_contains(report_nm: str, filters: list[str]) -> bool:
    if not filters:
        return True

    compact_report_nm = compact_text(report_nm)

    for keyword in filters:
        if compact_text(keyword) in compact_report_nm:
            return True

    return False


def is_buyback_report(report_nm: str) -> bool:
    report_nm_text = safe_str(report_nm)
    return any(keyword in report_nm_text for keyword in BUYBACK_KEYWORDS)


def is_included_ownership_report(report_nm: str) -> bool:
    """지분/최대주주 공시 중 프로젝트 기준에 맞는 보고서명만 포함한다."""
    report_nm_text = safe_str(report_nm)

    if any(excluded in report_nm_text for excluded in D_EXCLUDE_REPORT_NAMES):
        return False

    return any(included in report_nm_text for included in D_INCLUDE_REPORT_NAMES)


def classify_report_group(report_nm: str, pblntf_ty: str) -> str:
    """DART 공시유형과 보고서명으로 내부 report_group을 분류한다."""
    report_nm_text = safe_str(report_nm)

    # pblntf_ty가 I여도 최대주주/대량보유 관련이면 ownership으로 분류한다.
    if is_included_ownership_report(report_nm_text):
        return "ownership"

    if pblntf_ty == "A":
        if "사업보고서" in report_nm_text:
            return "annual"
        if "반기보고서" in report_nm_text:
            return "semi"
        if "분기보고서" in report_nm_text:
            return "quarter"
        return "regular"

    if pblntf_ty == "B":
        if is_buyback_report(report_nm_text):
            return "buyback"
        return "major"

    if pblntf_ty == "C":
        return "issuance"

    if pblntf_ty == "D":
        return "ownership"

    if pblntf_ty == "F":
        return "audit"

    if pblntf_ty == "I":
        return "exchange"

    return "excluded"


def should_include_disclosure(report_nm: str, pblntf_ty: str, selected_groups: set[str]) -> bool:
    """프로젝트 선별 기준에 따라 공시 포함 여부를 결정한다."""
    report_group = classify_report_group(report_nm, pblntf_ty)

    if report_group not in selected_groups:
        return False

    if report_group == "ownership":
        return is_included_ownership_report(report_nm)

    if pblntf_ty == "D":
        return False

    return pblntf_ty in {"A", "B", "C", "F", "I"}


def extract_year_from_report_name(report_nm: str) -> int | None:
    """보고서명 안의 기준연도 추출.

    예:
    - 사업보고서 (2025.12) -> 2025
    - 반기보고서 (2025.06) -> 2025
    - 분기보고서 (2025.09) -> 2025
    """
    text = safe_str(report_nm)

    patterns = [
        r"\((20\d{2})\.\d{1,2}\)",
        r"\((20\d{2})년\s*\d{1,2}월\)",
        r"(20\d{2})\.\d{1,2}",
        r"(20\d{2})년\s*\d{1,2}월",
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return int(match.group(1))

    return None


def extract_year_from_date_yyyymmdd(value: str) -> int | None:
    text = safe_str(value)

    if len(text) >= 4 and text[:4].isdigit():
        return int(text[:4])

    return None


def infer_report_year(report_nm: str, rcept_dt: str, report_group: str) -> int | None:
    """분석용 report_year 추정.

    정기보고서는 보고서명 기준연도를 우선한다.
    사업보고서는 보통 다음 해 3월 제출되므로, 보고서명에서 못 뽑으면 접수연도-1을 보조값으로 쓴다.
    주요사항/지분/자기주식/발행/감사/거래소 공시는 접수연도를 쓴다.
    """
    year_from_name = extract_year_from_report_name(report_nm)
    if year_from_name:
        return year_from_name

    year_from_rcept = extract_year_from_date_yyyymmdd(rcept_dt)
    if year_from_rcept is None:
        return None

    rcept_dt_text = safe_str(rcept_dt)

    if report_group == "annual":
        month: int | None = None
        if len(rcept_dt_text) >= 6 and rcept_dt_text[4:6].isdigit():
            month = int(rcept_dt_text[4:6])

        if month is not None and month <= 4:
            return year_from_rcept - 1

    return year_from_rcept


def is_in_year_range(report_year: int | None, year_min: int | None, year_max: int | None) -> bool:
    if report_year is None:
        return False

    if year_min is not None and report_year < year_min:
        return False

    if year_max is not None and report_year > year_max:
        return False

    return True


def collect_targets(
    corp: CorpTarget,
    bgn: str,
    end: str,
    selected_groups: set[str],
    report_name_filters: list[str],
    year_min: int | None,
    year_max: int | None,
) -> list[dict]:
    """선별 기준과 연도 기준을 통과한 공시만 추린다. rcept_no 기준 중복 제거."""
    seen: set[str] = set()
    targets: list[dict] = []

    for pblntf_ty in pblntf_types_for_groups(selected_groups):
        disclosures = list_all(corp.corp_code, bgn, end, pblntf_ty)

        for row in disclosures:
            rcept_no = safe_str(row.get("rcept_no"))
            report_nm = safe_str(row.get("report_nm"))
            rcept_dt = safe_str(row.get("rcept_dt"))

            if not rcept_no:
                continue

            if rcept_no in seen:
                continue

            if not should_include_disclosure(
                report_nm=report_nm,
                pblntf_ty=pblntf_ty,
                selected_groups=selected_groups,
            ):
                continue

            if not report_name_contains(report_nm, report_name_filters):
                continue

            report_group = classify_report_group(report_nm, pblntf_ty)
            report_year = infer_report_year(
                report_nm=report_nm,
                rcept_dt=rcept_dt,
                report_group=report_group,
            )

            if not is_in_year_range(report_year, year_min, year_max):
                continue

            item = dict(row)
            item["_ty"] = pblntf_ty
            item["corp_code"] = corp.corp_code
            item["corp_name"] = corp.corp_name
            item["report_nm"] = report_nm
            item["rcept_dt"] = rcept_dt
            item["report_group"] = report_group
            item["report_year"] = report_year

            seen.add(rcept_no)
            targets.append(item)

    targets.sort(
        key=lambda item: (
            safe_str(item.get("corp_name")),
            safe_str(item.get("report_year")),
            safe_str(item.get("report_group")),
            safe_str(item.get("rcept_dt")),
            safe_str(item.get("rcept_no")),
        )
    )

    return targets


def print_target_summary(corp: CorpTarget, targets: list[dict], bgn: str, end: str) -> None:
    by_group: dict[str, int] = {}
    by_year: dict[str, int] = {}
    by_type: dict[str, int] = {}

    for target in targets:
        group = safe_str(target.get("report_group")) or "unknown"
        year = safe_str(target.get("report_year")) or "unknown"
        pblntf_ty = safe_str(target.get("_ty")) or "unknown"

        by_group[group] = by_group.get(group, 0) + 1
        by_year[year] = by_year.get(year, 0) + 1
        by_type[pblntf_ty] = by_type.get(pblntf_ty, 0) + 1

    print(f"\n=== {corp.corp_name} ({corp.corp_code}) {bgn}~{end} ===")
    print(f"  선별 통과: {len(targets)}건")
    print(f"  pblntf_ty별: {dict(sorted(by_type.items()))}")
    print(f"  report_group별: {dict(sorted(by_group.items()))}")
    print(f"  report_year별: {dict(sorted(by_year.items()))}")

    preview_count = min(len(targets), 18)

    for target in targets[:preview_count]:
        print(
            "    "
            f"[{target.get('_ty')}/{target.get('report_group')}/{target.get('report_year')}] "
            f"{target.get('rcept_dt')} "
            f"{target.get('report_nm')}"
        )

    if len(targets) > preview_count:
        print(f"    ... 외 {len(targets) - preview_count}건")


def reset_collection_if_needed(collection_name: str, reset: bool) -> None:
    if not reset:
        return

    store = get_vector_store()

    try:
        store.client.delete_collection(collection_name)
        print(f"🧹 기존 collection 삭제: {collection_name}")
    except Exception:
        print(f"ℹ️ 삭제할 기존 collection 없음: {collection_name}")


def ingest_targets(collection_name: str, targets: list[dict]) -> tuple[int, int, int]:
    settings = get_settings()
    store = get_vector_store()

    done = 0
    skipped = 0
    total_chunks = 0

    for idx, target in enumerate(targets, 1):
        rcept_no = safe_str(target.get("rcept_no"))

        if not rcept_no:
            print(f"  [{idx}/{len(targets)}] 스킵: rcept_no 없음")
            skipped += 1
            continue

        if store.has_disclosure(collection_name, rcept_no):
            skipped += 1
            print(
                f"  [{idx}/{len(targets)}] 스킵 "
                f"{rcept_no} "
                f"{target.get('corp_name')} "
                f"{target.get('report_nm')}"
            )
            continue

        try:
            text = dart.fetch_document_text(rcept_no)

            chunks = split_into_chunks(
                text,
                chunk_size=settings.chunk_size,
                overlap=settings.chunk_overlap,
            )

            base_meta = {
                "corp_code": safe_str(target.get("corp_code")),
                "corp_name": safe_str(target.get("corp_name")),
                "pblntf_ty": safe_str(target.get("_ty")),
                "report_nm": safe_str(target.get("report_nm")),
                "rcept_dt": safe_str(target.get("rcept_dt")),
                "report_year": safe_str(target.get("report_year")),
                "report_group": safe_str(target.get("report_group")),
            }

            chunk_count = store.index_corpus_disclosure(
                collection_name=collection_name,
                rcept_no=rcept_no,
                chunks=chunks,
                base_meta=base_meta,
            )

            total_chunks += chunk_count
            done += 1

            print(
                f"  [{idx}/{len(targets)}] "
                f"{target.get('corp_name')} "
                f"{target.get('report_year')} "
                f"{target.get('report_group')} "
                f"{safe_str(target.get('report_nm'))[:36]} "
                f"→ {chunk_count}청크 "
                f"(누적 {total_chunks})"
            )

        except Exception as exc:
            print(f"  [{idx}/{len(targets)}] 실패 {rcept_no}: {exc}")

    return done, skipped, total_chunks


def run(
    companies_raw: str | None,
    corp_codes_raw: str | None,
    bgn: str,
    end: str,
    year_min: int | None,
    year_max: int | None,
    collection_name: str,
    report_groups_raw: str | None,
    report_name_raw: str | None,
    dry_run: bool,
    reset: bool,
) -> None:
    selected_groups = normalize_report_groups(report_groups_raw)
    report_name_filters = parse_csv(report_name_raw)
    corps = resolve_corp_targets(companies_raw, corp_codes_raw)

    if not corps:
        print("❌ 적재할 기업이 없습니다.")
        return

    print("[설정]")
    print(f"  companies={','.join(corp.corp_name for corp in corps)}")
    print(f"  corp_codes={','.join(corp.corp_code for corp in corps)}")
    print(f"  bgn={bgn}")
    print(f"  end={end}")
    print(f"  year_min={year_min}")
    print(f"  year_max={year_max}")
    print(f"  collection_name={collection_name}")
    print(f"  report_groups={','.join(sorted(selected_groups))}")
    print(f"  report_name_filters={','.join(report_name_filters) if report_name_filters else '(없음)'}")
    print(f"  dry_run={dry_run}")
    print(f"  reset={reset}")

    all_targets: list[dict] = []

    for corp in corps:
        targets = collect_targets(
            corp=corp,
            bgn=bgn,
            end=end,
            selected_groups=selected_groups,
            report_name_filters=report_name_filters,
            year_min=year_min,
            year_max=year_max,
        )

        print_target_summary(corp, targets, bgn, end)
        all_targets.extend(targets)

    print("\n=== 전체 선별 결과 ===")
    print(f"  총 {len(all_targets)}건")

    if dry_run:
        print("\nDry-run이므로 실제 임베딩/적재는 수행하지 않습니다.")
        return

    reset_collection_if_needed(collection_name, reset)

    done, skipped, total_chunks = ingest_targets(
        collection_name=collection_name,
        targets=all_targets,
    )

    print("\n적재 완료.")
    print(f"  collection={collection_name}")
    print(f"  신규 적재={done}건")
    print(f"  스킵={skipped}건")
    print(f"  신규 chunk={total_chunks}개")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--companies",
        default=",".join(DEFAULT_COMPANIES),
        help="쉼표로 구분한 기업명. 예: 삼성전자,현대자동차",
    )
    parser.add_argument(
        "--corp-codes",
        default=None,
        help="쉼표로 구분한 DART corp_code. 지정하면 기업명 검색을 생략합니다.",
    )
    parser.add_argument(
        "--bgn",
        "--start-date",
        dest="bgn",
        default="20240101",
        help=(
            "DART 검색 시작일 YYYYMMDD. "
            "2023~2025 사업연도 사업보고서를 보려면 2024년부터 포함 권장."
        ),
    )
    parser.add_argument(
        "--end",
        "--end-date",
        dest="end",
        default="20260331",
        help="DART 검색 종료일 YYYYMMDD.",
    )
    parser.add_argument(
        "--year-min",
        type=int,
        default=DEFAULT_YEAR_MIN,
        help="적재할 최소 report_year. 기본값: 2023",
    )
    parser.add_argument(
        "--year-max",
        type=int,
        default=DEFAULT_YEAR_MAX,
        help="적재할 최대 report_year. 기본값: 2025",
    )
    parser.add_argument(
        "--collection-name",
        default="finance_disclosures_2corp_3y",
        help="Chroma collection 이름.",
    )
    parser.add_argument(
        "--report-groups",
        default=",".join(DEFAULT_REPORT_GROUPS),
        help=(
            "쉼표로 구분한 report_group. "
            "허용값: annual,semi,quarter,regular,major,buyback,issuance,audit,exchange,ownership"
        ),
    )
    parser.add_argument(
        "--report-name",
        default=None,
        help="보고서명 포함 필터. 쉼표로 여러 개 지정 가능. 예: 사업보고서,반기보고서",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="목록만 확인하고 실제 적재하지 않습니다.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="실제 적재 전에 collection을 삭제하고 새로 적재합니다. dry-run에서는 적용되지 않습니다.",
    )

    args = parser.parse_args()

    if args.year_min is not None and args.year_max is not None and args.year_min > args.year_max:
        raise ValueError("--year-min은 --year-max보다 클 수 없습니다.")

    run(
        companies_raw=args.companies,
        corp_codes_raw=args.corp_codes,
        bgn=args.bgn,
        end=args.end,
        year_min=args.year_min,
        year_max=args.year_max,
        collection_name=args.collection_name,
        report_groups_raw=args.report_groups,
        report_name_raw=args.report_name,
        dry_run=args.dry_run,
        reset=args.reset,
    )


if __name__ == "__main__":
    main()