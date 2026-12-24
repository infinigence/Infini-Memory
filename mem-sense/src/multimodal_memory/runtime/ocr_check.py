"""Live OCR access and recognition check using a generated public fixture."""

from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict

from multimodal_memory.adapters.media import media_ref
from multimodal_memory.adapters.ocr import DeepSeekOCR, OCRResult
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError


class OCRCheckReport(BaseModel):
    """Only public fixture output and provider usage, never credentials."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    model: str
    expected_text: str
    result: OCRResult


def check_ocr(settings: Settings) -> OCRCheckReport:
    """Require successful complete OCR and correct recognition of known text."""
    expected = "OCR CHECK\nTotal: 42.00 CNY"
    with TemporaryDirectory(prefix="multimodal-ocr-") as temporary:
        path = Path(temporary) / "invoice.png"
        image = Image.new("RGB", (480, 160), "white")
        ImageDraw.Draw(image).multiline_text(
            (25, 25), expected, font=ImageFont.load_default(size=30), fill="black", spacing=15,
        )
        image.save(path)
        result = DeepSeekOCR(settings).recognize(media_ref(path, "ocr-check"))
    if "".join(expected.split()) not in "".join(result.text.split()):
        raise ServiceError("OCR access check returned incorrect fixture text")
    return OCRCheckReport(model=settings.ocr_model, expected_text=expected, result=result)
