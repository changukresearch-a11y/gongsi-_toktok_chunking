"""청킹 파라미터 실험용 적재 — chunk_size별 평가용 컬렉션 생성.

개선판:
  - 운영 코퍼스 corpus_<corp_code>는 건드리지 않음
  - 평가용 corpus_eval_400/800/1200만 삭제 후 재생성
  - --report-name / --report-group으로 평가 대상 공시를 명시적으로 제한 가능

예:
    python eval/ingest_eval.py --company 삼성전자 --bgn 20260310 --end 20260310 --sizes 400 800 1200 --report-name 사업보고서

    python eval/ingest_eval.py --company 삼성전자 --bgn 20250616 --end 20260616 --report-group annual
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import get_settings
from app.data import dart
from app.rag.chunker import split_into_chunks
from app.rag.vectorstore import get_vector_store
from ingest_corpus import collect_targets

RATIO = 0.15


def eval_collection(size: int) -> str:
    return f"corpus_eval_{size}"


def _report_group_match(report_nm: str, group: str | None) -> bool:
    if not group:
        return True

    name = (report_nm or "").strip()

    if group == "annual":
        return "사업보고서" in name
    if group == "quarter":
        return "분기보고서" in name
    if group == "half":
        return "반기보고서" in name
    if group == "regular":
        return any(k in name for k in ("사업보고서", "반기보고서", "분기보고서"))
    if group == "ownership":
        return any(k in name for k in ("최대주주", "대량보유", "주식등의대량보유상황보고서"))
    if group == "treasury":
        return any(k in name for k in ("자기주식", "자사주"))
    if group == "all":
        return True

    return True


def _filter_targets(
    targets: list[dict],
    *,
    report_name: str | None,
    report_group: str | None,
) -> list[dict]:
    out: list[dict] = []

    for t in targets:
        report_nm = (t.get("report_nm") or "").strip()

        if report_name and report_name not in report_nm:
            continue

        if not _report_group_match(report_nm, report_group):
            continue

        out.append(t)

    return out


def run(
    company: str,
    bgn: str,
    end: str,
    sizes: list[int],
    report_name: str | None,
    report_group: str | None,
    dry_run: bool,
) -> None:
    settings = get_settings()

    if settings.embedding_provider != "openai":
        print(
            f"⚠️  EMBEDDING_PROVIDER 가 'openai' 가 아닙니다 "
            f"(현재: {settings.embedding_provider}). .env 를 확인하세요."
        )
        return

    store = get_vector_store()

    cands = dart.find_corp_code(company)
    if not cands:
        print(f"❌ {company} corp_code 없음")
        return

    corp = cands[0]["corp_code"]
    targets = collect_targets(corp, bgn, end)
    targets = _filter_targets(targets, report_name=report_name, report_group=report_group)

    by_ty: dict[str, int] = {}
    for t in targets:
        by_ty[t["_ty"]] = by_ty.get(t["_ty"], 0) + 1

    print(f"=== {company} ({corp}) {bgn}~{end} ===")
    print(f"    report_name={report_name or '-'} / report_group={report_group or '-'}")
    print(f"    선별 {len(targets)}건  유형별={by_ty}")
    print(f"    chunk_size={sizes} / overlap=" + ", ".join(f"{s}:{round(s*RATIO)}" for s in sizes))

    if not targets:
        print("❌ 필터 조건에 맞는 공시가 없습니다.")
        return

    print("\n선별 공시 목록:")
    for t in targets:
        print(f"  [{t['_ty']}] {t['rcept_dt']} {t['rcept_no']} {t['report_nm'].strip()}")

    if dry_run:
        print("\nDRY RUN 종료: 실제 적재하지 않았습니다.")
        return

    # 컬렉션 초기화
    for size in sizes:
        try:
            store.client.delete_collection(eval_collection(size))
            print(f"  기존 컬렉션 삭제: {eval_collection(size)}")
        except Exception:
            pass

    totals = {s: 0 for s in sizes}

    for i, t in enumerate(targets, 1):
        rcept = t["rcept_no"]

        try:
            text = dart.fetch_document_text(rcept)
        except Exception as e:
            print(f"  [{i}/{len(targets)}] fetch 실패 {rcept}: {e}")
            continue

        base_meta = {
            "corp_name": company,
            "pblntf_ty": t["_ty"],
            "report_nm": t["report_nm"].strip(),
            "rcept_dt": t["rcept_dt"],
        }

        for size in sizes:
            overlap = round(size * RATIO)
            chunks = split_into_chunks(text, chunk_size=size, overlap=overlap)
            n = store.index_corpus_disclosure(eval_collection(size), rcept, chunks, base_meta)
            totals[size] += n

        print(f"  [{i}/{len(targets)}] {t['report_nm'].strip()[:40]} ✓")

    print("\n적재 완료:")
    for size in sizes:
        print(
            f"  chunk_size={size:>4} (overlap={round(size*RATIO)}) "
            f"→ {totals[size]:>6}청크   collection={eval_collection(size)}"
        )

    print("\n다음:")
    print("  python eval/eval_chunking.py --top-k 5 --debug-out eval/miss_debug_top5.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--company", default="삼성전자")
    ap.add_argument("--bgn", default="20250616", help="시작일 YYYYMMDD")
    ap.add_argument("--end", default="20260616", help="종료일 YYYYMMDD")
    ap.add_argument("--sizes", nargs="+", type=int, default=[400, 800, 1200])
    ap.add_argument("--report-name", default=None, help="보고서명 부분 일치 필터. 예: 사업보고서")
    ap.add_argument(
        "--report-group",
        default=None,
        choices=["annual", "quarter", "half", "regular", "ownership", "treasury", "all"],
        help="평가 대상 공시군 필터",
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    run(
        company=args.company,
        bgn=args.bgn,
        end=args.end,
        sizes=args.sizes,
        report_name=args.report_name,
        report_group=args.report_group,
        dry_run=args.dry_run,
    )