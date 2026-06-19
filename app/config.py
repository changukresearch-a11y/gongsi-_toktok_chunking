"""애플리케이션 설정. .env 에서 로드한다."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM (OpenAI) ---
    openai_api_key: str = ""
    summary_model: str = "gpt-5.1"
    qa_model: str = "gpt-5.1"
    macro_model: str = "gpt-5.1"          # ECOS 거시 결합 에이전트
    verification_model: str = "o4-mini"  # 추론 특화 → 검증

    # --- 데이터 소스 ---
    dart_api_key: str = ""
    ecos_api_key: str = "sample"

    # --- 임베딩 ---
    # provider: "local"(BGE-m3) 또는 "openai"(text-embedding-3-small)
    embedding_provider: str = "local"
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"

    # --- 저장 ---
    chroma_dir: str = "./data/chroma"
    sqlite_path: str = "./data/app.db"

    # --- RAG 파라미터 ---
    # rerank 실험 결과 기준 임시 추천값:
    # chunk_size=800, overlap=120, vector candidate_k=20, final top_k=5
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 5
    candidate_k: int = 20
    rerank_enabled: bool = True

    # OpenAI 모델은 litellm 이 모델명만으로 라우팅한다 (prefix 불필요).
    @property
    def litellm_summary_model(self) -> str:
        return self.summary_model

    @property
    def litellm_qa_model(self) -> str:
        return self.qa_model

    @property
    def litellm_macro_model(self) -> str:
        return self.macro_model

    @property
    def litellm_verification_model(self) -> str:
        return self.verification_model


@lru_cache
def get_settings() -> Settings:
    return Settings()