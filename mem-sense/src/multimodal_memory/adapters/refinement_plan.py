"""Use only original visual top-eight documents within the fixed extra pixel bound."""
from collections.abc import Sequence
from pydantic import BaseModel, ConfigDict, NonNegativeInt, model_validator
from .visual_geometry import Resolution


class RefinementPlan(BaseModel):
    """Exact original prefix and whole selected document area, including query pixels."""
    model_config = ConfigDict(frozen=True, extra='forbid')
    prefix_ordinals: tuple[NonNegativeInt, ...]
    upgraded_ordinals: tuple[NonNegativeInt, ...]
    coarse_pixels: NonNegativeInt
    fine_pixels: NonNegativeInt
    maximum_fine_pixels: NonNegativeInt
    triggered: bool

    @model_validator(mode='after')
    def verify(self) -> 'RefinementPlan':
        """Reject forged prefix and pixel limits before any native refinement request."""
        if len(self.prefix_ordinals) > 8 or len(set(self.prefix_ordinals)) != len(self.prefix_ordinals):
            raise ValueError('Fine stage must use a unique original top-eight prefix')
        if len(set(self.upgraded_ordinals)) != len(self.upgraded_ordinals) or not set(self.upgraded_ordinals) <= set(self.prefix_ordinals):
            raise ValueError('Upgraded document outside original refinement prefix')
        if self.maximum_fine_pixels != self.coarse_pixels // 2:
            raise ValueError('Fine pixel bound must be the original request area half')
        expected = len(self.prefix_ordinals) >= 2 and bool(self.upgraded_ordinals) and self.fine_pixels <= self.maximum_fine_pixels
        if self.triggered != expected:
            raise ValueError('Invalid coarse-to-fine workload qualification')
        return self


def plan_refinement(original_areas: Sequence[int], coarse_order: Sequence[int],
                    prefix_metrics: Sequence[Resolution], query_pixels: int, batch_size: int,
                    query_count: int = 1) -> RefinementPlan:
    """Keep whole original relevant prefix or skip the entire added stage if over budget."""
    if batch_size <= 0 or query_count <= 0 or query_pixels < 0 or any(a <= 0 for a in original_areas):
        raise ValueError('Invalid original visual or query pixel area')
    if sorted(coarse_order) != list(range(len(original_areas))):
        raise ValueError('Coarse ranking must preserve all original visual documents')
    prefix = tuple(coarse_order[:8])
    if len(prefix_metrics) != len(prefix):
        raise ValueError('Missing original prefix resolution metadata')
    batches = (len(original_areas) + batch_size - 1) // batch_size
    coarse = sum(original_areas) * query_count + query_pixels * batches
    fine_documents = 0
    upgrades = []
    for ordinal, metric in zip(prefix, prefix_metrics, strict=True):
        if metric.baseline_size[0] * metric.baseline_size[1] != original_areas[ordinal]:
            raise ValueError("Original encoded geometry changed")
        if metric.resolution_increased:
            upgrades.append(ordinal)
            fine_documents += metric.candidate_size[0] * metric.candidate_size[1]
        else:
            fine_documents += original_areas[ordinal]
    fine = fine_documents * query_count + query_pixels
    triggered = len(prefix) >= 2 and bool(upgrades) and fine <= coarse // 2
    return RefinementPlan(prefix_ordinals=prefix, upgraded_ordinals=tuple(upgrades),
                          coarse_pixels=coarse, fine_pixels=fine, maximum_fine_pixels=coarse // 2,
                          triggered=triggered)
