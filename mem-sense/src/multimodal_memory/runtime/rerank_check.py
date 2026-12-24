"""Small live access check using generated public text and image fixtures."""

from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from pydantic import BaseModel, ConfigDict

from multimodal_memory.adapters.media import media_ref
from multimodal_memory.adapters.rerank import DashScopeReranker
from multimodal_memory.models import MemoryQuery, MemoryScope, MemoryUnit, Observation, SearchHit
from multimodal_memory.runtime.config import Settings


class RerankCheckCase(BaseModel):
    """Successful validated ranking without fixture bytes or credentials."""

    model_config = ConfigDict(frozen=True)
    name: str
    unit_ids: tuple[str, ...]
    scores: tuple[float, ...]


class RerankCheckReport(BaseModel):
    """Provider access evidence for each exercised modality."""

    model_config = ConfigDict(frozen=True)
    model: str
    cases: tuple[RerankCheckCase, ...]


def check_reranker(settings: Settings) -> RerankCheckReport:
    """Call the configured live model with text, images, and mixed inputs."""
    reranker = DashScopeReranker(settings)
    scope = MemoryScope(corpus_id="reranker-check", sample_id="synthetic")
    cases: list[RerankCheckCase] = []
    with TemporaryDirectory(prefix="multimodal-rerank-") as temporary:
        refs = []
        for color in ("red", "blue"):
            path = Path(temporary) / f"{color}.png"
            Image.new("RGB", (64, 64), color).save(path)
            refs.append(media_ref(path, color))
        red, blue = refs
        for name, query, documents in (
            ("text", MemoryQuery(text="法国的首都是哪里？", scope=scope),
             (("巴黎是法国的首都。", None), ("香蕉是一种水果。", None))),
            ("image_documents", MemoryQuery(text="红色方块", scope=scope),
             (("", red), ("", blue))),
            ("mixed", MemoryQuery(text="找出同颜色方块", images=(red,), scope=scope),
             (("红色方块", red), ("蓝色方块", blue))),
            ("multiple_query_images", MemoryQuery(text="找出同颜色方块", images=(red, blue), scope=scope),
             (("红色方块", red), ("蓝色方块", blue))),
        ):
            hits = [
                SearchHit(unit=MemoryUnit(
                    id=str(i), text=text, image=image,
                    observation=Observation(
                        corpus_id=scope.corpus_id, sample_id=scope.sample_id,
                        id=str(i), session_id="check", sequence=i, text=text,
                        media=(image,) if image is not None else (),
                    ),
                ), score=0)
                for i, (text, image) in enumerate(documents)
            ]
            ranked = reranker.rerank(query, hits)
            cases.append(RerankCheckCase(
                name=name, unit_ids=tuple(hit.unit.id for hit in ranked),
                scores=tuple(hit.score for hit in ranked),
            ))
    return RerankCheckReport(model=settings.rerank_model, cases=tuple(cases))
