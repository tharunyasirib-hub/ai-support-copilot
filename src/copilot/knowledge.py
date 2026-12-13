"""Bridge: the multi-modal RAG pipeline serves as the agent's knowledge base.

The agent's retrieval step gets hybrid FAISS + BM25 results over PDFs, tables and image
captions, each tagged with its source so drafts can cite it.
"""

from mmrag import RAGPipeline
from support_agent.state import KBDoc

# A hit that only the dense index found (no keyword overlap at all) is weaker evidence; it is
# down-weighted so the drafter reports low confidence and the supervisor escalates.
DENSE_ONLY_PENALTY = 0.4


class RAGKnowledgeBase:
    def __init__(self, pipeline: RAGPipeline, min_score: float = 0.0):
        self.pipeline = pipeline
        self.min_score = min_score

    def search(self, query: str, k: int = 3) -> list[KBDoc]:
        hits = self.pipeline.retrieve(query, top_k=k)
        if not hits:
            return []
        top = max(h.score for h in hits) or 1.0
        docs = []
        for h in hits:
            # RRF scores are tiny; rescale to 0..1 relative to the best hit.
            score = h.score / top
            if h.sparse_rank is None:
                score *= DENSE_ONLY_PENALTY
            if score >= self.min_score:
                docs.append(
                    KBDoc(
                        id=h.chunk.id,
                        title=h.chunk.citation,
                        text=h.chunk.text,
                        score=round(score, 4),
                    )
                )
        return sorted(docs, key=lambda d: d["score"], reverse=True)
