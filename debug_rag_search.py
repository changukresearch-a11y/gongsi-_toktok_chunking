from __future__ import annotations

import argparse
import re
import unicodedata
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import get_settings
from app.rag.embedder import get_embedder
from app.rag.vectorstore import _collection_name, _rerank_rows


TARGETS = [
    {
        "label": "제57기말 보통주 발행주식총수",
        "number": "5,919,637,922",
        "phrases": ["보통주", "발행주식총수", "주식의 총수"],
    },
    {
        "label": "제57기말 보통주 유통주식수",
        "number": "5,827,808,935",
        "phrases": ["보통주", "유통주식수", "자기주식수"],
    },
]


QUERY_SETS = [
    "삼성전자 2025년 사업보고서 기준 제57기말 보통주 발행주식총수는 몇 주인가요?",
    "제57기말 보통주 발행주식총수",
    "보통주 발행주식총수 5,919,637,922",
    "삼성전자 2025년 사업보고서 기준 보통주 유통주식수는 몇 주인가요?",
    "제57기말 보통주 유통주식수",
    "보통주 유통주식수 5,827,808,935",
]


def norm_text(value: Any) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r"\s+", "", text)
    return text.lower()


def norm_number(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"[^0-9]", "", str(value))


def short(text: str, limit: int = 420) -> str:
    text = str(text or "").replace("\r", " ")
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def get_collection(client: chromadb.PersistentClient, analysis_id_or_collection: str):
    candidates = []

    raw = analysis_id_or_collection.strip()
    if raw:
        candidates.append(raw)

    if raw and not raw.startswith("disc_"):
        candidates.append(_collection_name(raw))

    seen = set()
    for name in candidates:
        if name in seen:
            continue
        seen.add(name)
        try:
            return client.get_collection(name), name
        except Exception:
            pass

    names = []
    try:
        for item in client.list_collections():
            names.append(getattr(item, "name", str(item)))
    except Exception:
        names = []

    print("[ERROR] collection을 찾지 못했습니다.")
    print(f"입력값: {analysis_id_or_collection}")
    print("현재 Chroma collection 목록:")
    for name in names:
        print(f"  - {name}")

    raise SystemExit(1)


def scan_all_documents(collection, batch_size: int = 500) -> list[dict]:
    rows: list[dict] = []
    offset = 0

    while True:
        got = collection.get(
            limit=batch_size,
            offset=offset,
            include=["documents", "metadatas"],
        )

        ids = got.get("ids") or []
        docs = got.get("documents") or []
        metas = got.get("metadatas") or []

        if not ids:
            break

        for cid, doc, meta in zip(ids, docs, metas):
            rows.append(
                {
                    "id": cid,
                    "doc": doc or "",
                    "meta": meta or {},
                }
            )

        if len(ids) < batch_size:
            break

        offset += batch_size

    return rows


def score_target_match(doc: str, target: dict) -> int:
    doc_norm = norm_text(doc)
    doc_num_norm = norm_number(doc)
    target_num = target["number"]
    target_num_norm = norm_number(target_num)

    score = 0

    if target_num in doc:
        score += 100

    if target_num_norm and target_num_norm in doc_num_norm:
        score += 80

    for phrase in target["phrases"]:
        if norm_text(phrase) in doc_norm:
            score += 15

    return score


def print_collection_target_scan(rows: list[dict]) -> None:
    print("\n" + "=" * 80)
    print("[1] collection 내부 정답 숫자/문구 존재 여부 검사")
    print("=" * 80)

    print(f"총 문서 chunk 수: {len(rows)}")

    for target in TARGETS:
        matches = []
        for row in rows:
            score = score_target_match(row["doc"], target)
            if score > 0:
                new_row = dict(row)
                new_row["target_score"] = score
                matches.append(new_row)

        matches.sort(key=lambda r: r["target_score"], reverse=True)

        print("\n" + "-" * 80)
        print(f"대상: {target['label']}")
        print(f"정답 숫자: {target['number']}")
        print(f"매칭 chunk 수: {len(matches)}")

        if not matches:
            print("판정: collection 안에서 해당 숫자/핵심문구를 찾지 못했습니다.")
            print("해석: app/data/dart.py 표 전처리 또는 chunker 단계에서 표 정보가 손실됐을 가능성이 큽니다.")
            continue

        print("상위 매칭 chunk:")
        for idx, row in enumerate(matches[:10], start=1):
            meta = row["meta"] or {}
            print(f"\n[{idx}] id={row['id']} target_score={row['target_score']}")
            print(f"    section={meta.get('section_title')}")
            print(f"    order={meta.get('order')}")
            print(short(row["doc"]))


def vector_query(collection, query: str, candidate_k: int) -> list[dict]:
    embedder = get_embedder()
    q_emb = embedder.embed_query(query)

    res = collection.query(
        query_embeddings=[q_emb],
        n_results=candidate_k,
        include=["documents", "metadatas", "distances"],
    )

    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    rows: list[dict] = []

    for cid, doc, meta, dist in zip(ids, docs, metas, dists):
        score = 1 - float(dist) if dist is not None else 0.0
        rows.append(
            {
                "id": cid,
                "doc": doc or "",
                "meta": meta or {},
                "distance": float(dist) if dist is not None else None,
                "score": score,
            }
        )

    return rows


def target_flags(doc: str) -> str:
    flags = []
    doc_norm = norm_text(doc)
    doc_num_norm = norm_number(doc)

    for target in TARGETS:
        label = target["label"]
        number = target["number"]
        number_norm = norm_number(number)

        if number in doc or number_norm in doc_num_norm:
            flags.append(f"NUMBER:{label}")

        phrase_hits = []
        for phrase in target["phrases"]:
            if norm_text(phrase) in doc_norm:
                phrase_hits.append(phrase)

        if phrase_hits:
            flags.append(f"PHRASE:{label}={','.join(phrase_hits)}")

    return " | ".join(flags) if flags else "-"


def print_rows(title: str, rows: list[dict], limit: int) -> None:
    print("\n" + title)
    print("-" * 80)

    for idx, row in enumerate(rows[:limit], start=1):
        meta = row.get("meta") or {}
        score = row.get("score")
        rerank_score = row.get("rerank_score")

        if rerank_score is None:
            score_text = f"vector_score={score:.4f}" if score is not None else "vector_score=None"
        else:
            score_text = (
                f"rerank_score={rerank_score:.4f} "
                f"vector_score={score:.4f} "
                f"lexical={row.get('lexical_score', 0.0):.4f} "
                f"section={row.get('section_score', 0.0):.4f} "
                f"phrase={row.get('phrase_score', 0.0):.4f}"
            )

        print(f"\n[{idx}] id={row.get('id')} {score_text}")
        print(f"    section={meta.get('section_title')}")
        print(f"    order={meta.get('order')}")
        print(f"    flags={target_flags(row.get('doc') or '')}")
        print(short(row.get("doc") or ""))


def print_vector_and_rerank(collection, candidate_k: int, top_k: int) -> None:
    print("\n" + "=" * 80)
    print("[2] vector search topN / rerank topK 검사")
    print("=" * 80)

    for query in QUERY_SETS:
        print("\n" + "#" * 80)
        print(f"QUERY: {query}")
        print("#" * 80)

        rows = vector_query(collection, query, candidate_k=candidate_k)
        reranked = _rerank_rows(query, rows)

        print_rows(f"vector top {min(candidate_k, 20)}", rows, limit=min(candidate_k, 20))
        print_rows(f"rerank top {top_k}", reranked, limit=top_k)

        correct_in_vector = [
            row for row in rows
            if "NUMBER:" in target_flags(row.get("doc") or "")
        ]
        correct_in_rerank_top = [
            row for row in reranked[:top_k]
            if "NUMBER:" in target_flags(row.get("doc") or "")
        ]

        print("\n판정:")
        if correct_in_vector and correct_in_rerank_top:
            print("- 정답 숫자 chunk가 vector 후보에 있고 rerank topK에도 들어왔습니다.")
            print("- 이 경우 QA 프롬프트 또는 Agent 숫자 추출 지시를 봐야 합니다.")
        elif correct_in_vector and not correct_in_rerank_top:
            print("- 정답 숫자 chunk가 vector 후보에는 있으나 rerank topK에서 밀렸습니다.")
            print("- 이 경우 app/rag/vectorstore.py의 rerank 가중치 보정이 필요합니다.")
        else:
            print("- 정답 숫자 chunk가 vector 후보 안에 없습니다.")
            print("- 이 경우 hybrid search 또는 app/data/dart.py 표 전처리 개선을 우선 검토해야 합니다.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "analysis_id_or_collection",
        help="verify_business_report.py 출력의 analysis_id 또는 Chroma collection 이름",
    )
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=500)
    args = parser.parse_args()

    settings = get_settings()
    client = chromadb.PersistentClient(
        path=settings.chroma_dir,
        settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
    )

    collection, resolved_name = get_collection(client, args.analysis_id_or_collection)

    print(f"[INFO] chroma_dir={settings.chroma_dir}")
    print(f"[INFO] collection={resolved_name}")
    print(f"[INFO] collection_count={collection.count()}")

    rows = scan_all_documents(collection, batch_size=args.batch_size)

    print_collection_target_scan(rows)
    print_vector_and_rerank(
        collection,
        candidate_k=args.candidate_k,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    main()