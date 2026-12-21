import asyncio
import json
import logging
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from python_multipart.exceptions import MultipartParseError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect

from .inference import ImageTooLarge, InvalidImage, PillDetector, make_result

PREFIX = "/codeit-ai-engineer/projects/ai16-pill-detection/pillbox4-demo"
STATIC = Path(__file__).parent / "static"
MAX_BYTES = 15 * 1024 * 1024
MAX_REQUEST = MAX_BYTES + 16 * 1024
NO_STORE = {"Cache-Control": "no-store"}
logger = logging.getLogger(__name__)


class UploadTooLarge(MultiPartException):
    pass


class UploadTimeout(MultiPartException):
    pass


class ImageMultipartParser(MultiPartParser):
    spool_max_size = MAX_REQUEST


async def bounded_body(request: Request):
    received = 0
    try:
        async with asyncio.timeout(20):
            async for chunk in request.stream():
                received += len(chunk)
                if received > MAX_REQUEST:
                    raise UploadTooLarge("request size limit")
                yield chunk
    except ClientDisconnect as error:
        raise MultiPartException("client disconnected") from error
    except TimeoutError as error:
        raise UploadTimeout("upload timeout") from error


def load_detector() -> PillDetector:
    detector = PillDetector(
        Path(os.environ.get("PILLBOX4_WEIGHTS", "/models/best.pt")),
        Path(os.environ.get("PILLBOX4_CLASS_MAP", "/models/class_map.json")),
        float(os.environ.get("PILLBOX4_DISPLAY_SCORE", "0.20")),
        float(os.environ.get("PILLBOX4_LABEL_SCORE", "0.65")),
    )
    detector.warm_up()
    return detector


def load_references(directory: Path) -> dict[int, Path]:
    manifest = directory / "manifest.json"
    if not directory.exists():
        return {}
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    references = {}
    for key, entry in entries.items():
        category = int(key)
        path = directory / f"{category}.webp"
        if category <= 0 or str(category) != key or not path.is_file() or not entry.get("image_id"):
            raise ValueError("Invalid reference manifest")
        references[category] = path
    return references


def create_app(
    detector_factory: Callable[[], PillDetector] = load_detector, reference_dir: Path | None = None,
) -> FastAPI:
    reference_dir = reference_dir or Path(os.environ.get("PILLBOX4_REFERENCE_DIR", "/references"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.busy = asyncio.Lock()
        app.state.references = load_references(reference_dir)
        try:
            app.state.detector = await run_in_threadpool(detector_factory)
        except Exception:
            logger.exception("PillBox4 model did not start")
            app.state.detector = None
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    page = (STATIC / "index.html").read_text(encoding="utf-8").replace("__DEMO_PREFIX__", PREFIX)

    @app.get(PREFIX, response_class=HTMLResponse)
    async def home():
        return HTMLResponse(page, headers={
            **NO_STORE,
            "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
            "Referrer-Policy": "no-referrer",
            "X-Robots-Tag": "noindex, nofollow",
        })

    @app.get(PREFIX + "/")
    async def alternate_home():
        return RedirectResponse(PREFIX, status_code=308)

    @app.get("/healthz")
    async def health():
        ready = app.state.detector is not None
        return JSONResponse({"ready": ready}, status_code=200 if ready else 503, headers=NO_STORE)

    @app.get(PREFIX + "/references/{category_id}")
    async def reference_image(category_id: int):
        path = app.state.references.get(category_id)
        if path is None:
            raise HTTPException(404, "기준 사진이 없습니다.")
        return FileResponse(path, media_type="image/webp", headers=NO_STORE)

    @app.post(PREFIX + "/api/predict")
    async def predict(request: Request):
        if request.headers.get("sec-fetch-site") == "cross-site":
            raise HTTPException(403, "데모 페이지에서 사진을 전송해 주세요.")
        if request.headers.get("content-type", "").split(";", 1)[0].lower() != "multipart/form-data":
            raise HTTPException(415, "사진 한 장을 업로드해 주세요.")
        if app.state.detector is None:
            raise HTTPException(503, "분석 모델을 준비 중입니다.")
        if app.state.busy.locked():
            raise HTTPException(503, "다른 사진을 분석 중입니다. 잠시 뒤 다시 시도해 주세요.", headers={"Retry-After": "2"})

        async with app.state.busy:
            parser = ImageMultipartParser(request.headers, bounded_body(request), max_files=1, max_fields=0)
            try:
                form = await parser.parse()
            except UploadTooLarge as error:
                raise HTTPException(413, "사진 용량이 너무 큽니다. 최대 15 MiB까지 올릴 수 있습니다.") from error
            except UploadTimeout as error:
                raise HTTPException(408, "사진 업로드 시간이 초과되었습니다.") from error
            except (MultiPartException, MultipartParseError) as error:
                raise HTTPException(400, "사진 한 장을 선택해 주세요.") from error
            try:
                photo = form.get("photo")
                if not isinstance(photo, UploadFile):
                    raise HTTPException(400, "사진 한 장을 선택해 주세요.")
                if photo.size and photo.size > MAX_BYTES:
                    raise HTTPException(413, "사진 용량이 너무 큽니다. 최대 15 MiB까지 올릴 수 있습니다.")
                content = await photo.read(MAX_BYTES + 1)
            finally:
                await form.close()
            if len(content) > MAX_BYTES:
                raise HTTPException(413, "사진 용량이 너무 큽니다. 최대 15 MiB까지 올릴 수 있습니다.")
            try:
                result = await run_in_threadpool(make_result, app.state.detector, content)
            except ImageTooLarge as error:
                raise HTTPException(413, str(error)) from error
            except InvalidImage as error:
                raise HTTPException(415, str(error)) from error
            for detection in result["detections"]:
                candidate = detection["candidate_category_id"]
                detection["reference_available"] = candidate in app.state.references
            return JSONResponse(result, headers=NO_STORE)

    app.mount(PREFIX + "/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
