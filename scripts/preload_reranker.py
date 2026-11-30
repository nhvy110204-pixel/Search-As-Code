from app.services.rag.reranker import warmup_reranker


if __name__ == "__main__":
    raise SystemExit(0 if warmup_reranker() else 1)
