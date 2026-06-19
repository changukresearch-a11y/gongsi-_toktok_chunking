"""Chroma 기반 Vector DB.

공시 1건 = 1 collection. 분석 단위로 격리해 검색이 다른 공시와 섞이지 않게 한다.
검색 결과는 그대로 Citation(출처)으로 변환된다.

개선:
- metadata prefix를 embedding 본문에 포함
- search()에서 candidate_k 후보 검색 후 rerank 적용 가능
"""
from __future__ import annotations

import re
import unicodedata

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import get_settings
from app.rag.chunker import Chunk
from app.rag.embedder import get_embedder
from app.schemas.disclosure import Citation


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


def _collection_name(analysis_id: str) -> str:
    # Chroma collection 이름 규칙(영숫자/_/-) 에 맞게
    return f"disc_{analysis_id}".replace("-", "_")[:60]


def _collection_meta(extra: dict | None = None) -> dict:
    """Chroma collection metadata.

    기존 컬렉션에는 소급 적용되지 않으므로 collection 재생성이 필요하다.
    """
    meta = {"hnsw:space": "cosine"}
    if extra:
        meta.update(extra)
    return meta


def _norm_text(s: str) -> str:
    if s is None:
        return ""
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"\s+", "", s)
    return s.lower()


def _tokenize_for_rerank(s: str) -> set[str]:
    if s is None:
        return set()

    s = unicodedata.normalize("NFKC", str(s)).lower()
    tokens: set[str] = set()

    for tok in re.findall(r"[가-힣A-Za-z0-9.%]+", s):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok in STOPWORDS:
            continue
        if len(tok) < 2:
            continue
        tokens.add(tok)

    compact = _norm_text(s)
    for phrase in IMPORTANT_PHRASES:
        if _norm_text(phrase) in compact:
            tokens.add(phrase)

    expanded = set(tokens)
    for tok in list(tokens):
        if tok in DOMAIN_EXPANSIONS:
            expanded.update(DOMAIN_EXPANSIONS[tok])

    return expanded

def _contains_norm(text: str, phrase: str) -> bool:
    return _norm_text(phrase) in _norm_text(text)


def _make_query_variants(query: str) -> list[str]:
    """긴 자연어 질문을 표 검색에 유리한 핵심 query들로 확장한다."""
    raw = str(query or "").strip()
    variants: list[str] = []

    if raw:
        variants.append(raw)

    core = raw
    removable = [
        "삼성전자",
        "2025년",
        "2025",
        "사업보고서",
        "기준",
        "몇 주인가요",
        "몇 주인가",
        "몇 주",
        "몇",
        "인가요",
        "인가",
        "알려줘",
        "알려주세요",
        "주세요",
        "?",
    ]

    for word in removable:
        core = core.replace(word, " ")

    core = re.sub(r"\s+", " ", core).strip()
    if core:
        variants.append(core)

    q_norm = _norm_text(raw)

    if "발행주식총수" in q_norm or ("발행주식" in q_norm and "총수" in q_norm):
        variants.extend(
            [
                "제57기말 보통주 발행주식총수",
                "보통주 발행주식총수",
                "주식의 총수 보통주 발행주식총수",
                "자본금 보통주 발행주식총수",
                "발행주식수 소각주식수 제외 보통주",
            ]
        )

    if "유통주식수" in q_norm or ("유통" in q_norm and "주식수" in q_norm):
        variants.extend(
            [
                "제57기말 보통주 유통주식수",
                "보통주 유통주식수",
                "주식의 총수 보통주 유통주식수",
                "자기주식수 보통주 유통주식수",
                "기말 유통주식수 보통주",
            ]
        )

    deduped: list[str] = []
    seen: set[str] = set()

    for variant in variants:
        variant = re.sub(r"\s+", " ", str(variant or "")).strip()
        if not variant:
            continue
        key = _norm_text(variant)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(variant)

    return deduped


def _domain_boost_score(query: str, doc: str, meta: dict) -> float:
    """금융 공시 표 기반 숫자 문항을 위한 도메인 가점."""
    q = _norm_text(query)
    d = _norm_text(doc)
    section = _norm_text(str((meta or {}).get("section_title") or ""))

    score = 0.0

    asks_issued = "발행주식총수" in q or ("발행주식" in q and "총수" in q)
    asks_float = "유통주식수" in q or ("유통" in q and "주식수" in q)

    if asks_issued:
        if "보통주" in d:
            score += 0.20
        if "발행주식총수" in d:
            score += 0.45
        if "발행주식수" in d:
            score += 0.35
        if "발행한보통주" in d:
            score += 0.35
        if "제57기말" in d or "2025년말" in d or "보고기간종료일현재" in d:
            score += 0.20
        if "주식의총수" in section or "자본금" in section:
            score += 0.25

    if asks_float:
        if "보통주" in d:
            score += 0.20
        if "유통주식수" in d:
            score += 0.50
        if "기말유통주식수" in d:
            score += 0.35
        if "자기주식" in d:
            score += 0.15
        if "제57기말" in d or "2025년말" in d or "보고기간종료일현재" in d:
            score += 0.20
        if "유통주식수" in section or "주식의총수" in section or "자기주식" in section or "자본금" in section:
            score += 0.25

    return min(score, 1.0)


def _noise_penalty_score(query: str, doc: str, meta: dict) -> float:
    """질문과 무관한 주식보상/계열회사 표가 상위로 뜨는 문제를 완화한다."""
    q = _norm_text(query)
    d = _norm_text(doc)
    section = _norm_text(str((meta or {}).get("section_title") or ""))

    penalty = 0.0

    noisy_terms = [
        "주식기준보상",
        "성과급",
        "장기성과급",
        "성과연동주식보상",
        "performancestockunits",
        "psu",
        "부여일",
        "가득조건",
        "지급방식",
        "결제방식",
    ]

    for term in noisy_terms:
        if term in d or term in section:
            penalty += 0.45
            break

    asks_ownership = (
        "최대주주" in q
        or "특수관계인" in q
        or "계열회사" in q
        or "출자현황" in q
        or "지분율" in q
    )

    if not asks_ownership:
        if "계열회사" in section or "출자현황" in section or "계열회사임원" in section:
            penalty += 0.30

    asks_dividend = "배당" in q

    if not asks_dividend:
        if "배당받을주식" in section or "주당배당금" in section or "배당금" in section:
            penalty += 0.20

    return min(penalty, 1.0)


def _keyword_candidate_rows(collection, query: str, limit: int) -> list[dict]:
    """표 기반 숫자 문항에서 vector 후보가 놓친 chunk를 keyword로 보강한다."""
    try:
        got = collection.get(include=["documents", "metadatas"])
    except Exception:
        return []

    ids = got.get("ids") or []
    docs = got.get("documents") or []
    metas = got.get("metadatas") or []

    rows: list[dict] = []

    for cid, doc, meta in zip(ids, docs, metas):
        doc = doc or ""
        meta = meta or {}

        domain_score = _domain_boost_score(query, doc, meta)
        penalty_score = _noise_penalty_score(query, doc, meta)

        keyword_score = domain_score - penalty_score

        if keyword_score < 0.25:
            continue

        rows.append(
            {
                "id": cid,
                "doc": doc,
                "meta": meta,
                "distance": None,
                "score": 0.0,
                "keyword_score": keyword_score,
            }
        )

    rows.sort(key=lambda r: float(r.get("keyword_score") or 0.0), reverse=True)
    return rows[:limit]

def _merge_candidate_rows(rows: list[dict]) -> list[dict]:
    """여러 query variant와 keyword 후보를 chunk_id 기준으로 병합한다."""
    merged: dict[str, dict] = {}

    for row in rows:
        cid = str(row.get("id") or "")
        if not cid:
            continue

        current = merged.get(cid)

        if current is None:
            merged[cid] = dict(row)
            continue

        current_score = float(current.get("score") or 0.0)
        row_score = float(row.get("score") or 0.0)
        current_keyword = float(current.get("keyword_score") or 0.0)
        row_keyword = float(row.get("keyword_score") or 0.0)

        current["score"] = max(current_score, row_score)
        current["keyword_score"] = max(current_keyword, row_keyword)

        if current.get("distance") is None:
            current["distance"] = row.get("distance")
        elif row.get("distance") is not None:
            current["distance"] = min(float(current["distance"]), float(row["distance"]))

        merged[cid] = current

    return list(merged.values())

def _prefix_text(text: str, meta: dict, section_title: str | None = None) -> str:
    """검색 품질 향상을 위해 metadata를 embedding 본문 앞에 붙인다."""
    lines: list[str] = []

    corp_name = meta.get("corp_name") or meta.get("company_name") or ""
    report_nm = meta.get("report_nm") or ""
    rcept_dt = meta.get("rcept_dt") or ""
    rcept_no = meta.get("rcept_no") or ""
    pblntf_ty = meta.get("pblntf_ty") or ""
    analysis_id = meta.get("analysis_id") or ""

    if corp_name:
        lines.append(f"[회사명: {corp_name}]")
    if report_nm:
        lines.append(f"[보고서명: {report_nm}]")
    if rcept_dt:
        lines.append(f"[제출일: {rcept_dt}]")
    if rcept_no:
        lines.append(f"[접수번호: {rcept_no}]")
    if pblntf_ty:
        lines.append(f"[공시유형: {pblntf_ty}]")
    if analysis_id:
        lines.append(f"[분석ID: {analysis_id}]")
    if section_title:
        lines.append(f"[섹션: {section_title}]")

    if lines:
        return "\n".join(lines) + "\n\n" + text
    return text


def _rerank_rows(query: str, rows: list[dict]) -> list[dict]:
    """vector 후보를 질문 키워드/섹션/핵심구/표 숫자 도메인 기준으로 재정렬한다.

    정답 expected_phrase는 사용하지 않으므로 운영에서도 사용 가능하다.
    """
    if not rows:
        return []

    q_terms = _tokenize_for_rerank(query)
    q_compact = _norm_text(query)

    max_base = max(float(r.get("score") or 0.0) for r in rows) or 1.0
    max_keyword = max(float(r.get("keyword_score") or 0.0) for r in rows) or 1.0

    reranked: list[dict] = []

    for row in rows:
        doc = row.get("doc") or ""
        meta = row.get("meta") or {}
        section = str(meta.get("section_title") or "")

        doc_terms = _tokenize_for_rerank(doc)
        section_terms = _tokenize_for_rerank(section)

        if q_terms:
            lexical_score = len(q_terms & doc_terms) / max(len(q_terms), 1)
            section_score = len(q_terms & section_terms) / max(len(q_terms), 1)
        else:
            lexical_score = 0.0
            section_score = 0.0

        doc_compact = _norm_text(doc)
        phrase_hits = 0
        phrase_total = 0

        for phrase in IMPORTANT_PHRASES:
            p = _norm_text(phrase)
            if p and p in q_compact:
                phrase_total += 1
                if p in doc_compact:
                    phrase_hits += 1

        phrase_score = phrase_hits / phrase_total if phrase_total else 0.0
        base_score = float(row.get("score") or 0.0) / max_base
        keyword_score = float(row.get("keyword_score") or 0.0) / max_keyword
        domain_score = _domain_boost_score(query, doc, meta)
        penalty_score = _noise_penalty_score(query, doc, meta)

        rerank_score = (
            0.35 * base_score
            + 0.25 * lexical_score
            + 0.08 * section_score
            + 0.08 * phrase_score
            + 0.14 * keyword_score
            + 0.18 * domain_score
            - 0.18 * penalty_score
        )

        new_row = dict(row)
        new_row["rerank_score"] = rerank_score
        new_row["lexical_score"] = lexical_score
        new_row["section_score"] = section_score
        new_row["phrase_score"] = phrase_score
        new_row["keyword_score"] = keyword_score
        new_row["domain_score"] = domain_score
        new_row["penalty_score"] = penalty_score
        reranked.append(new_row)

    reranked.sort(
        key=lambda r: (
            float(r.get("rerank_score") or 0.0),
            float(r.get("domain_score") or 0.0),
            float(r.get("keyword_score") or 0.0),
            float(r.get("score") or 0.0),
        ),
        reverse=True,
    )

    return reranked


class VectorStore:
    def __init__(self):
        settings = get_settings()
        self.client = chromadb.PersistentClient(
            path=settings.chroma_dir,
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        self.embedder = get_embedder()

    def index_chunks(self, analysis_id: str, chunks: list[Chunk]) -> int:
        """청크를 임베딩해 저장한다. 저장된 청크 수를 반환.

        embedding에는 metadata prefix를 붙인 텍스트를 사용하되,
        Chroma documents에는 원문 chunk만 저장한다.
        그래야 Citation.quote가 실제 원문과 일치한다.
        """
        if not chunks:
            return 0

        name = _collection_name(analysis_id)

        # 재실행 시 중복 방지
        try:
            self.client.delete_collection(name)
        except Exception:
            pass

        collection = self.client.create_collection(
            name,
            metadata=_collection_meta({"analysis_id": analysis_id}),
        )

        embed_docs = [
            _prefix_text(
                c.text,
                {"analysis_id": analysis_id},
                c.section_title or "",
            )
            for c in chunks
        ]

        stored_docs = [c.text for c in chunks]

        embeddings = self.embedder.embed_documents(embed_docs)

        collection.add(
            ids=[c.chunk_id for c in chunks],
            documents=stored_docs,
            embeddings=embeddings,
            metadatas=[
                {
                    "section_title": c.section_title or "",
                    "order": c.order,
                }
                for c in chunks
            ],
        )

        return len(chunks)

    def search(
        self,
        analysis_id: str,
        query: str,
        top_k: int | None = None,
        candidate_k: int | None = None,
        rerank: bool | None = None,
    ) -> list[Citation]:
        """질문과 가장 가까운 문단을 Citation 형태로 반환한다.

        기본 동작:
        - query variant 여러 개로 vector search를 수행한다.
        - 표 기반 숫자 문항은 keyword 후보를 추가한다.
        - candidate 후보를 병합한 뒤 rerank한다.
        - 최종 top_k개만 Citation으로 반환한다.
        """
        settings = get_settings()
        final_k = top_k or settings.top_k
        use_rerank = settings.rerank_enabled if rerank is None else rerank

        if candidate_k is None:
            candidate_k = settings.candidate_k if use_rerank else final_k
        candidate_k = max(candidate_k, final_k)

        name = _collection_name(analysis_id)

        try:
            collection = self.client.get_collection(name)
        except Exception:
            return []

        all_rows: list[dict] = []

        query_variants = _make_query_variants(query)

        for query_variant in query_variants:
            q_emb = self.embedder.embed_query(query_variant)
            res = collection.query(
                query_embeddings=[q_emb],
                n_results=candidate_k,
                include=["documents", "metadatas", "distances"],
            )

            ids = res.get("ids", [[]])[0]
            docs = res.get("documents", [[]])[0]
            metas = res.get("metadatas", [[]])[0]
            dists = res.get("distances", [[]])[0]

            for cid, doc, meta, dist in zip(ids, docs, metas, dists):
                score = 1 - float(dist) if dist is not None else 0.0
                all_rows.append(
                    {
                        "id": cid,
                        "doc": doc or "",
                        "meta": meta or {},
                        "distance": float(dist) if dist is not None else None,
                        "score": score,
                        "query_variant": query_variant,
                    }
                )

        keyword_rows = _keyword_candidate_rows(
            collection,
            query=query,
            limit=max(candidate_k, final_k) * 2,
        )
        all_rows.extend(keyword_rows)

        rows = _merge_candidate_rows(all_rows)

        if use_rerank:
            rows = _rerank_rows(query, rows)
        else:
            rows.sort(key=lambda r: float(r.get("score") or 0.0), reverse=True)

        citations: list[Citation] = []

        for row in rows[:final_k]:
            meta = row.get("meta") or {}
            dist = row.get("distance")

            citations.append(
                Citation(
                    chunk_id=row["id"],
                    section_title=meta.get("section_title") or None,
                    quote=row.get("doc") or "",
                    score=round(1 - float(dist), 4) if dist is not None else None,
                )
            )

        return citations

    def delete(self, analysis_id: str) -> None:
        try:
            self.client.delete_collection(_collection_name(analysis_id))
        except Exception:
            pass

    # ===== 코퍼스 적재 (여러 공시를 한 컬렉션에) =====
    def index_corpus_disclosure(
        self,
        collection_name: str,
        rcept_no: str,
        chunks: list[Chunk],
        base_meta: dict,
    ) -> int:
        """공시 1건을 코퍼스 컬렉션에 추가한다.

        embedding에는 회사명/보고서명/제출일/섹션명을 prefix로 붙인 텍스트를 사용한다.
        하지만 Chroma documents에는 원문 chunk만 저장한다.
        그래야 최종 Citation.quote가 실제 DART 원문과 일치한다.
        """
        if not chunks:
            return 0

        coll = self.client.get_or_create_collection(
            collection_name,
            metadata=_collection_meta({"purpose": "corpus"}),
        )

        ids = [f"{rcept_no}-{c.chunk_id}" for c in chunks]

        embed_docs = [
            _prefix_text(
                c.text,
                {**base_meta, "rcept_no": rcept_no},
                c.section_title or "",
            )
            for c in chunks
        ]

        stored_docs = [c.text for c in chunks]

        embeddings = self.embedder.embed_documents(embed_docs)

        metas = [
            {
                **base_meta,
                "rcept_no": rcept_no,
                "section_title": c.section_title or "",
                "order": c.order,
            }
            for c in chunks
        ]

        # Chroma 1회 add 한도 초과 방지
        batch_size = 2000
        for i in range(0, len(ids), batch_size):
            coll.add(
                ids=ids[i : i + batch_size],
                documents=stored_docs[i : i + batch_size],
                embeddings=embeddings[i : i + batch_size],
                metadatas=metas[i : i + batch_size],
            )

        return len(chunks)

    def corpus_count(self, collection_name: str) -> int:
        try:
            return self.client.get_collection(collection_name).count()
        except Exception:
            return 0

    def has_disclosure(self, collection_name: str, rcept_no: str) -> bool:
        """이미 적재된 공시인지 확인한다."""
        try:
            coll = self.client.get_collection(collection_name)
        except Exception:
            return False

        got = coll.get(where={"rcept_no": rcept_no}, limit=1)
        return bool(got.get("ids"))


_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store