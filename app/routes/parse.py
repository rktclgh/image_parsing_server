from fastapi import APIRouter, Depends, File, Request, UploadFile

from app.core.config import Settings, get_settings
from app.model.gemma4_provider import Gemma4CompactProvider
from app.schemas.compact import CompactParseResponse
from app.services.compact_parse import CompactParseService, VLMCompactProvider

router = APIRouter()


def get_vlm_provider(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> VLMCompactProvider | None:
    runtime = getattr(request.app.state, "vlm_runtime", None)
    loader = getattr(request.app.state, "model_loader", None)
    generation_lock = getattr(request.app.state, "generation_lock", None)
    if runtime is None or loader is None:
        return None
    return Gemma4CompactProvider(
        runtime=runtime,
        loader=loader,
        generation_lock=generation_lock,
        generate_kwargs={
            "max_new_tokens": settings.generation_max_new_tokens,
            "do_sample": settings.generation_do_sample,
        },
    )


def get_compact_parse_service(
    request: Request,
    settings: Settings = Depends(get_settings),
    vlm_provider: VLMCompactProvider | None = Depends(get_vlm_provider),
) -> CompactParseService:
    request_id = request.headers.get("x-request-id")
    request_id_factory = (lambda: request_id) if request_id else None
    return CompactParseService(
        settings=settings,
        request_id_factory=request_id_factory,
        vlm_provider=vlm_provider,
    )


@router.post("/v1/parse/compact", response_model=CompactParseResponse)
async def parse_compact(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    service: CompactParseService = Depends(get_compact_parse_service),
) -> CompactParseResponse:
    # One byte past the limit is enough for validation to reject an oversized upload.
    data = await file.read(settings.max_upload_bytes + 1)
    return await service.parse_image(data)
