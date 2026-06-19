"""청킹 파라미터 평가 — 골든셋으로 컬렉션별 Hit@k / MRR 비교.

개선판:
  - 숫자형 expected_phrase 정규화
  - 실패 문항 top-k 결과 CSV 저장
  - rerank 실험 옵션 추가

핵심 실험:
  vector search top20
  → 질문 키워드/섹션명 기반 rerank
  → final top5 기준 Hit@5/MRR 평가

실행 예:
    python eval/eval_chunking.py --top-k 5
    python eval/eval_chunking.py --top-k 20

    # rerank 실험: vector 후보 20개를 가져온 뒤 재정렬해서 최종 5개만 평가
    python eval/eval_chunking.py --sizes 1200 --top-k 5 --candidate-k 20 --rerank --debug-out eval/rerank_1200_top5_from20.csv

    # 전체 크기 비교
    python eval/eval_chunking.py --top-k 5 --candidate-k 20 --rerank --debug-out eval/rerank_all_top5_from20.csv
"""
import argparse
import csv
import json
import os
import re
import sys
import unicodedata
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.rag.vectorstore import get_vector_store

RATIO = 0.15


STOPWORDS = {
    "삼성전자",
    "2025",
    "2025년",
    "사업보고서",
    "기준",
    "몇",
    "얼마",
    "인가요",
    "인가",
    "주세요",
    "알려줘",
    "알려주세요",
    "제57기",
    "제57기말",
    "당기",
    "말",
    "수",
    "개",
    "주",
    "원",
    "퍼센트",
}


DOMAIN_EXPANSIONS = {
    "연결대상": {"연결대상", "종속기업", "종속회사", "연결", "기말", "증가", "감소"},
    "종속기업": {"연결대상", "종속기업", "종속회사", "주요 종속회사", "기말"},
    "종속회사": {"연결대상", "종속기업", "종속회사", "주요 종속회사", "기말"},
    "주요": {"주요", "종속회사", "종속기업"},
    "비상장": {"비상장", "종속기업", "종속회사"},
    "보통주": {"보통주", "주식", "발행주식", "발행주식총수", "자기주식", "의결권"},
    "우선주": {"우선주", "주식", "발행주식", "발행주식총수", "자기주식", "의결권"},
    "발행주식총수": {"발행주식총수", "발행주식", "주식총수", "주식의 총수"},
    "유통주식수": {"유통주식수", "유통주식", "자기주식", "의결권", "발행주식총수"},
    "자기주식수": {"자기주식수", "자기주식", "보유주식", "의결권"},
    "자기주식": {"자기주식", "자사주", "보유주식", "취득", "처분", "소각"},
    "의결권": {"의결권", "행사", "제한", "주식수", "자기주식"},
    "자본금": {"자본금", "보통주자본금", "우선주자본금", "합계"},
    "생산능력": {"생산능력", "생산", "능력", "제57기"},
    "생산실적": {"생산실적", "생산", "실적", "제57기"},
    "가동률": {"가동률", "가동", "가능시간", "실제가동시간"},
    "가동": {"가동률", "가동", "가능시간", "실제가동시간"},
    "수주": {"수주", "계약", "계약금액", "공급계약"},
    "계약": {"수주", "계약", "계약금액", "공급계약"},
    "증여": {"증여", "주식", "보통주", "홍라희", "이재용"},
}


IMPORTANT_PHRASES = [
    "연결대상 종속기업",
    "연결대상 종속회사",
    "주요 종속회사",
    "비상장 종속기업",
    "보통주 발행주식총수",
    "우선주 발행주식총수",
    "보통주 유통주식수",
    "우선주 유통주식수",
    "보통주 자기주식수",
    "의결권 행사 가능",
    "의결권 행사가 제한",
    "합계 자본금",
    "보통주 자본금",
    "우선주 자본금",
    "생산능력",
    "생산실적",
    "가동률",
    "가동 가능 시간",
    "실제 가동 시간",
    "계약금액",
    "지분 증여",
]


def norm_text(s: str) -> str:
    """일반 문자열 비교용 정규화."""
    if s is None:
        return ""
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"\s+", "", s)
    return s.lower()


def norm_number_like(s: str) -> str:
    """숫자형 expected_phrase 비교용 정규화."""
    if s is None:
        return ""
    s = unicodedata.normalize("NFKC", str(s))
    s = s.replace(",", "")
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"[^0-9.\-]", "", s)
    return s


def tokenize_for_rerank(s: str) -> set[str]:
    """질문/문서에서 rerank용 토큰 추출."""
    if s is None:
        return set()

    s = unicodedata.normalize("NFKC", str(s)).lower()

    tokens: set[str] = set()

    # 한글/영문/숫자 토큰 추출
    for tok in re.findall(r"[가-힣A-Za-z0-9.%]+", s):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok in STOPWORDS:
            continue
        if len(tok) < 2:
            continue
        tokens.add(tok)

    # 중요 복합어 보존
    compact = norm_text(s)
    for phrase in IMPORTANT_PHRASES:
        if norm_text(phrase) in compact:
            tokens.add(phrase)

    # 도메인 확장
    expanded = set(tokens)
    for tok in list(tokens):
        if tok in DOMAIN_EXPANSIONS:
            expanded.update(DOMAIN_EXPANSIONS[tok])

    return expanded


def expected_candidates(item: dict[str, Any]) -> list[str]:
    """expected_phrase + expected_aliases를 후보로 사용."""
    out: list[str] = []

    main = item.get("expected_phrase", "")
    if main:
        out.append(str(main))

    aliases = item.get("expected_aliases", [])
    if isinstance(aliases, list):
        for a in aliases:
            if a is not None:
                out.append(str(a))

    deduped: list[str] = []
    seen: set[str] = set()
    for x in out:
        if x not in seen:
            seen.add(x)
            deduped.append(x)
    return deduped


def eval_collection(size: int) -> str:
    return f"corpus_eval_{size}"


def search(store, coll_name: str, query: str, k: int):
    try:
        coll = store.client.get_collection(coll_name)
    except Exception:
        return None

    q = store.embedder.embed_query(query)
    res = coll.query(
        query_embeddings=[q],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    rows = []
    for rank, (cid, doc, meta, dist) in enumerate(zip(ids, docs, metas, dists), 1):
        score = 1 - float(dist) if dist is not None else 0.0
        rows.append(
            {
                "original_rank": rank,
                "rank": rank,
                "id": cid,
                "doc": doc or "",
                "meta": meta or {},
                "distance": float(dist) if dist is not None else None,
                "score": score,
                "rerank_score": score,
                "lexical_score": 0.0,
                "section_score": 0.0,
                "phrase_score": 0.0,
            }
        )
    return rows


def rerank_results(query: str, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """후보 chunk를 질문 키워드/섹션명/중요 구문 기반으로 재정렬한다.

    주의:
    - expected_phrase는 사용하지 않는다. 평가 정답 누출 방지.
    - 운영 전 도입 전 단계의 가벼운 실험용 rerank다.
    """
    q_terms = tokenize_for_rerank(query)
    q_compact = norm_text(query)

    if not results:
        return []

    max_base = max(float(r.get("score") or 0.0) for r in results) or 1.0

    reranked = []

    for row in results:
        doc = row["doc"] or ""
        meta = row.get("meta") or {}
        section = str(meta.get("section_title") or "")

        doc_terms = tokenize_for_rerank(doc)
        section_terms = tokenize_for_rerank(section)

        if q_terms:
            lexical_score = len(q_terms & doc_terms) / max(len(q_terms), 1)
            section_score = len(q_terms & section_terms) / max(len(q_terms), 1)
        else:
            lexical_score = 0.0
            section_score = 0.0

        doc_compact = norm_text(doc)
        phrase_hits = 0
        phrase_total = 0

        for phrase in IMPORTANT_PHRASES:
            p = norm_text(phrase)
            if p and p in q_compact:
                phrase_total += 1
                if p in doc_compact:
                    phrase_hits += 1

        phrase_score = phrase_hits / phrase_total if phrase_total else 0.0

        base_score = float(row.get("score") or 0.0) / max_base

        # 가중치:
        # - base_score: 기존 vector 순위 유지
        # - lexical_score: 질문 키워드와 chunk 본문 겹침
        # - section_score: 질문 키워드와 section_title 겹침
        # - phrase_score: "보통주 발행주식총수" 같은 핵심구 직접 포함
        rerank_score = (
            0.45 * base_score
            + 0.35 * lexical_score
            + 0.10 * section_score
            + 0.10 * phrase_score
        )

        new_row = dict(row)
        new_row["lexical_score"] = lexical_score
        new_row["section_score"] = section_score
        new_row["phrase_score"] = phrase_score
        new_row["rerank_score"] = rerank_score
        reranked.append(new_row)

    reranked.sort(
        key=lambda r: (
            float(r.get("rerank_score") or 0.0),
            float(r.get("score") or 0.0),
        ),
        reverse=True,
    )

    for i, row in enumerate(reranked, 1):
        row["rank"] = i

    return reranked


def match_doc(doc: str, item: dict[str, Any]) -> tuple[bool, str]:
    """문서 chunk가 정답 후보를 포함하는지 검사."""
    doc_text = norm_text(doc)
    doc_num = norm_number_like(doc)

    for cand in expected_candidates(item):
        cand_text = norm_text(cand)
        if cand_text and cand_text in doc_text:
            return True, f"text:{cand}"

        cand_num = norm_number_like(cand)
        if cand_num and len(cand_num) >= 3 and cand_num in doc_num:
            return True, f"num:{cand}"

    return False, ""


def hit_rank(results: list[dict[str, Any]], item: dict[str, Any], final_k: int) -> tuple[int, str]:
    """정답 phrase가 처음 등장한 순위(1-base). 없으면 0."""
    if not results:
        return 0, ""

    for row in results[:final_k]:
        ok, match_type = match_doc(row["doc"], item)
        if ok:
            return int(row["rank"]), match_type

    return 0, ""


def write_debug_rows(path: str, debug_rows: list[dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    fields = [
        "chunk_size",
        "top_k",
        "candidate_k",
        "rerank",
        "question_id",
        "question",
        "expected_phrase",
        "rank",
        "original_rank",
        "distance",
        "score",
        "rerank_score",
        "lexical_score",
        "section_score",
        "phrase_score",
        "chunk_id",
        "corp_name",
        "report_nm",
        "rcept_dt",
        "rcept_no",
        "pblntf_ty",
        "section_title",
        "text_match",
        "num_match",
        "chunk_text_preview",
    ]

    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in debug_rows:
            w.writerow({k: row.get(k, "") for k in fields})


def run(
    golden_path: str,
    sizes: list[int],
    top_k: int,
    candidate_k: int | None,
    use_rerank: bool,
    debug_out: str | None = None,
    dump_all: bool = False,
) -> None:
    store = get_vector_store()

    with open(golden_path, encoding="utf-8") as f:
        golden = json.load(f)

    golden = [g for g in golden if not g.get("_example")]
    if not golden:
        print("❌ golden_set.json 에 평가할 문항이 없습니다.")
        return

    if candidate_k is None:
        candidate_k = max(top_k, 20) if use_rerank else top_k

    if candidate_k < top_k:
        print("❌ candidate_k는 top_k보다 작을 수 없습니다.")
        return

    print(
        f"골든셋 {len(golden)}문항, "
        f"top_k={top_k}, candidate_k={candidate_k}, rerank={'ON' if use_rerank else 'OFF'}\n"
    )

    rows = []
    debug_rows: list[dict[str, Any]] = []

    for size in sizes:
        coll = eval_collection(size)

        if search(store, coll, "테스트", 1) is None:
            print(f"⚠️  컬렉션 없음: {coll}  (먼저 python eval/ingest_eval.py 실행)")
            continue

        hits = 0
        mrr_sum = 0.0
        top1_sum = 0.0
        misses = []

        for item in golden:
            raw_results = search(store, coll, item["question"], candidate_k) or []

            if use_rerank:
                results = rerank_results(item["question"], raw_results)
            else:
                results = raw_results

            r, match_type = hit_rank(results, item, top_k)

            if r:
                hits += 1
                mrr_sum += 1.0 / r
            else:
                misses.append(str(item.get("id", "?")))

            if results and results[0].get("score") is not None:
                top1_sum += float(results[0]["score"])

            should_dump = dump_all or not r

            if should_dump:
                for row in results[:candidate_k]:
                    doc = row["doc"]
                    meta = row["meta"]

                    text_ok = any(norm_text(c) in norm_text(doc) for c in expected_candidates(item))
                    num_ok = any(
                        len(norm_number_like(c)) >= 3
                        and norm_number_like(c) in norm_number_like(doc)
                        for c in expected_candidates(item)
                    )

                    debug_rows.append(
                        {
                            "chunk_size": size,
                            "top_k": top_k,
                            "candidate_k": candidate_k,
                            "rerank": use_rerank,
                            "question_id": item.get("id", ""),
                            "question": item.get("question", ""),
                            "expected_phrase": item.get("expected_phrase", ""),
                            "rank": row.get("rank", ""),
                            "original_rank": row.get("original_rank", ""),
                            "distance": row.get("distance", ""),
                            "score": row.get("score", ""),
                            "rerank_score": row.get("rerank_score", ""),
                            "lexical_score": row.get("lexical_score", ""),
                            "section_score": row.get("section_score", ""),
                            "phrase_score": row.get("phrase_score", ""),
                            "chunk_id": row.get("id", ""),
                            "corp_name": meta.get("corp_name", ""),
                            "report_nm": meta.get("report_nm", ""),
                            "rcept_dt": meta.get("rcept_dt", ""),
                            "rcept_no": meta.get("rcept_no", ""),
                            "pblntf_ty": meta.get("pblntf_ty", ""),
                            "section_title": meta.get("section_title", ""),
                            "text_match": text_ok,
                            "num_match": num_ok,
                            "chunk_text_preview": doc[:1000].replace("\n", " "),
                        }
                    )

        n = len(golden)
        hit_rate = hits / n if n else 0
        mrr = mrr_sum / n if n else 0
        top1_avg = top1_sum / n if n else 0

        rows.append((size, hit_rate, mrr, top1_avg, misses))

        print(
            f"chunk_size={size:>4} (overlap={round(size * RATIO)}): "
            f"Hit@{top_k}={hits}/{n}={hit_rate:.0%}   "
            f"MRR={mrr:.3f}   평균top1참고점수={top1_avg:.3f}"
        )

        if misses:
            print(f"        놓친 문항 id: {', '.join(misses)}")

    if debug_out:
        write_debug_rows(debug_out, debug_rows)
        print(f"\n🧪 디버그 CSV 저장: {debug_out}")

    if rows:
        best = max(rows, key=lambda x: (x[1], x[2]))

        print(
            f"\n👉 추천: chunk_size={best[0]} "
            f"(Hit@{top_k}={best[1]:.0%}, MRR={best[2]:.3f})"
        )

        if use_rerank:
            print(
                "   ※ rerank 실험 결과입니다. 운영 반영 전, 기존 vector-only 결과와 반드시 비교하세요."
            )
        else:
            print(
                "   ※ 평균top1참고점수는 Chroma distance 기반 참고값입니다. "
                "최종 판단은 Hit@k/MRR/답변 검증을 우선하세요."
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=os.path.join(os.path.dirname(__file__), "golden_set.json"))
    ap.add_argument("--sizes", nargs="+", type=int, default=[400, 800, 1200])
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--candidate-k", type=int, default=None)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--debug-out", default=None)
    ap.add_argument("--dump-all", action="store_true")
    args = ap.parse_args()

    run(
        golden_path=args.golden,
        sizes=args.sizes,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        use_rerank=args.rerank,
        debug_out=args.debug_out,
        dump_all=args.dump_all,
    )