import os
import sys

# eval/ 하위에서도 app/ 패키지를 import할 수 있도록 프로젝트 루트를 sys.path에 추가
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from app.rag.vectorstore import get_vector_store


COLLECTIONS = [
    "corpus_eval_400",
    "corpus_eval_800",
    "corpus_eval_1200",
]

TESTS = [
    (
        "삼성전자 2025년 사업보고서 기준 연결대상 종속기업 수는 몇 개인가요?",
        "308",
    ),
    (
        "삼성전자 제57기말 보통주 발행주식총수는 몇 주인가요?",
        "5,919,637,922",
    ),
    (
        "삼성전자 2025년말 보통주 유통주식수는 몇 주인가요?",
        "5,827,808,935",
    ),
]


def preview(text: str, limit: int = 500) -> str:
    return " ".join((text or "").split())[:limit]


def main() -> None:
    store = get_vector_store()

    for coll_name in COLLECTIONS:
        print("\n" + "=" * 100)
        print(f"COLLECTION: {coll_name}")

        try:
            coll = store.client.get_collection(coll_name)
        except Exception as exc:
            print(f"컬렉션 조회 실패: {exc}")
            continue

        try:
            print(f"COUNT: {coll.count()}")
        except Exception as exc:
            print(f"COUNT 조회 실패: {exc}")

        try:
            sample = coll.get(limit=5, include=["documents", "metadatas"])
            docs = sample.get("documents", [])
            print("SAMPLE_DOC_LENGTHS:", [len(d or "") for d in docs])
            if docs:
                print("SAMPLE_TOP_TEXT:", preview(docs[0], 300))
        except Exception as exc:
            print(f"샘플 조회 실패: {exc}")

        for query, expected in TESTS:
            print("\n" + "-" * 100)
            print(f"QUERY: {query}")
            print(f"EXPECTED: {expected}")

            try:
                q_emb = store.embedder.embed_query(query)
                res = coll.query(
                    query_embeddings=[q_emb],
                    n_results=5,
                    include=["documents", "metadatas", "distances"],
                )

                docs = res.get("documents", [[]])[0]
                metas = res.get("metadatas", [[]])[0]
                dists = res.get("distances", [[]])[0]

                hit_positions = [
                    idx + 1
                    for idx, doc in enumerate(docs)
                    if expected in (doc or "")
                ]

                print(f"HIT_POSITIONS: {hit_positions}")
                print(f"TOP1_DISTANCE: {dists[0] if dists else None}")
                print(f"TOP1_LEN: {len(docs[0] or '') if docs else 0}")
                print(f"TOP1_CONTAINS_EXPECTED: {expected in (docs[0] or '') if docs else False}")
                print(f"TOP1_META: {metas[0] if metas else None}")
                print(f"TOP1_TEXT: {preview(docs[0], 700) if docs else ''}")

            except Exception as exc:
                print(f"검색 실패: {exc}")

        print("\n" + "-" * 100)
        print("WHERE_DOCUMENT CONTAINS TEST")

        for expected in ["308", "5,919,637,922", "5,827,808,935"]:
            try:
                found = coll.get(
                    where_document={"$contains": expected},
                    limit=3,
                    include=["documents", "metadatas"],
                )
                ids = found.get("ids", [])
                docs = found.get("documents", [])
                print(f"CONTAINS {expected}: {len(ids)}개")
                if docs:
                    print(f"FIRST_MATCH_TEXT: {preview(docs[0], 300)}")
            except Exception as exc:
                print(f"CONTAINS {expected} 조회 실패: {exc}")


if __name__ == "__main__":
    main()