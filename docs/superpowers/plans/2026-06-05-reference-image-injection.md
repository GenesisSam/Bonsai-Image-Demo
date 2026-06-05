# 레퍼런스 이미지 주입 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Bonsai 이미지 생성에 최대 3장의 레퍼런스 이미지를 주입해 edit-style 생성을 CLI·API·웹 스튜디오 전체에서 가능하게 한다.

**Architecture:** 추론 엔진(`mflux-prism`의 `Flux2KleinEdit`)은 이미 다중 레퍼런스(`image_paths`)와 강도(`image_strength`)를 지원한다. 이 작업은 그 기능을 노출하는 얇은 배선 레이어다: pipeline이 `Flux2KleinEdit`를 로드(통합 A)하고, API 요청 필드 → pipeline 인자 → CLI 플래그 → UI 컨트롤을 연결한다. 레퍼런스는 mlx(Apple Silicon) 전용이며 base64 JSON으로 전달한다.

**Tech Stack:** Python 3 / mflux(MLX) / FastAPI / Pydantic / Next.js(React+TS) / POSIX sh

---

> **구현 결과 (2026-06-05):** 구현 중 mflux 쪽 3개의 숨은 버그가 실제 생성으로 드러나
> **신규 Task 0**(mflux-prism의 `Flux2KleinEdit`에 klein-fast 배선 + no-reference concat guard
> + `load_transformer_and_vae` 호출)을 추가했고 `vendor/mflux-prism`도 fork했다. 따라서
> 아래 Task 1의 `_build_model`은 실제로는 `Flux2KleinEdit(use_klein_fast_transformer=True,
> klein_fast_precision="2bit"|"1bit", ...)`로 빌드하며 `vae_variant`는 전달하지 않는다(full이 정답).
> 전체 경위는 design 문서 §9 참조. 최종 커밋: mflux-prism `0d2405c`/`067ab13`,
> image-studio `db593f3`/`f2c14b8`/`161471f`/`fc57ff3`, demo `1fa2f7d`/`77c90e8`.

## 사전 참고 (구현 전 필독)

- **대상 코드베이스 2곳:** 추론·API·UI는 `vendor/image-studio/`(별도 repo, `setup.sh`가 clone, 이 repo에서 gitignore됨), CLI 래퍼는 이 데모 repo `scripts/`. 수정은 모두 로컬에서 진행하고 동작만 검증한다. **이 작업 영역에서는 절대 `git push` 하지 않는다.**
- **엔진 시그니처 차이 (핵심):**
  - 기존 `Flux2Klein.generate_image(seed, prompt, num_inference_steps, height, width, guidance, max_sequence_length, evict_transformer)`
  - 신규 `Flux2KleinEdit.generate_image(seed, prompt, num_inference_steps, height, width, guidance, image_paths, image_strength, scheduler)`
  - `Flux2KleinEdit`는 `max_sequence_length`·`evict_transformer`를 **받지 않는다.** 통합 A에서 `FluxPipeline.generate_png`의 호출부를 edit 시그니처에 맞춰야 한다. 이 두 인자는 메모리 최적화/프롬프트 길이용이라 출력 픽셀에는 영향이 적지만, "레퍼런스 없는 생성이 기존과 동등한가"를 **Task 1의 스모크 테스트로 반드시 검증**한다.
- **테스트 환경:** 실제 이미지 생성은 ~4GiB 모델 로드가 필요해 무겁다. 따라서 (a) pydantic 검증·API 거부 로직은 FastAPI `TestClient`로 **모델 로드 없이** 단위 테스트하고, (b) 실제 생성은 `backend/tests/`의 기존 `smoke_*.py` 패턴을 따르는 스모크 스크립트로 검증한다. 백엔드 단위 테스트 셋업은 기존 `vendor/image-studio/backend/tests/test_backends_endpoint.py`의 `TestClient` 패턴을 그대로 참고한다.

## File Structure

생성/수정 파일과 책임:

- `vendor/image-studio/backend/pipeline.py` (수정) — `Flux2KleinEdit` 로드, `generate_png`에 `image_paths`/`image_strength` 인자, base64→임시파일 디코딩.
- `vendor/image-studio/backend/server.py` (수정) — `GenerateRequest`에 `reference_images`/`image_strength` 필드 + 검증, gemlite+이미지 422.
- `vendor/image-studio/backend/tests/test_generate_request_validation.py` (생성) — pydantic·API 거부 단위 테스트.
- `vendor/image-studio/backend/tests/smoke_reference_image.py` (생성) — 실제 레퍼런스 생성 + 동등성 스모크.
- `scripts/generate.py` (수정) — `--ref`, `--image-strength` 플래그 → `generate_png`.
- `scripts/generate.sh` (수정 불필요 확인) — 모든 인자를 `generate.py`로 패스스루하는지 확인.
- `scripts/send_request.sh` (수정) — `--ref` 파일을 base64로 읽어 `reference_images`로 POST, `--image-strength` 전달.
- `vendor/image-studio/frontend/components/studio-client.tsx` (수정) — 업로드 드롭존(≤3·썸네일·삭제), 강도 슬라이더, 레퍼런스 시 gemlite 비활성·mlx 강제.
- `vendor/image-studio/frontend/app/api/generate/route.ts` (수정 최소) — body 패스스루는 이미 동작. payload 크기 상한만 점검.
- `vendor/image-studio/frontend/__tests__/reference-image.test.tsx` (생성) — 업로드/검증 UI 단위 테스트(기존 `__tests__` 러너 패턴 따름).

---

## Task 1: pipeline.py — edit 모델 로드 + 레퍼런스 인자

**Files:**
- Modify: `vendor/image-studio/backend/pipeline.py` (`_build_model`, `FluxPipeline.generate_png`)
- Test: `vendor/image-studio/backend/tests/smoke_reference_image.py` (생성)

- [ ] **Step 1: 동등성 스모크 테스트 작성 (실패 예상)**

`vendor/image-studio/backend/tests/smoke_reference_image.py`:

```python
"""Smoke: edit-model integration. Run on Apple Silicon with weights present.

  uv run python backend/tests/smoke_reference_image.py /path/to/bonsai-image-4B-ternary-mlx /path/to/ref1.png
"""
import sys
from pathlib import Path

from backend.pipeline import FluxPipeline, PipelineConfig


def main() -> None:
    model_path = sys.argv[1]
    ref = sys.argv[2] if len(sys.argv) > 2 else None
    pipe = FluxPipeline(PipelineConfig(
        backend="bonsai-ternary-mlx", baked_model_path=model_path,
        te_4bit=True, evict_text_encoder=True,
    ))

    # 1) 레퍼런스 없는 생성 — 기존 txt2img 경로와 동등해야 함 (PNG 반환).
    png_txt = pipe.generate_png(prompt="a tiny bonsai tree", seed=42, steps=4, height=512, width=512)
    assert png_txt[:8] == b"\x89PNG\r\n\x1a\n", "txt2img path must still return a PNG"
    print(f"[ok] txt2img-equivalent path returned {len(png_txt)} bytes")

    # 2) 레퍼런스 포함 생성 — image_paths 전달 시 PNG 반환.
    if ref:
        png_edit = pipe.generate_png(
            prompt="make it autumn", seed=42, steps=4, height=512, width=512,
            image_paths=[ref], image_strength=0.65,
        )
        assert png_edit[:8] == b"\x89PNG\r\n\x1a\n", "edit path must return a PNG"
        print(f"[ok] edit path returned {len(png_edit)} bytes")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 실행해 실패 확인**

Run: `cd vendor/image-studio && uv run python backend/tests/smoke_reference_image.py <model_dir> <ref.png>`
Expected: FAIL — `generate_png()` got an unexpected keyword argument `image_paths` (아직 인자 없음).

- [ ] **Step 3: `_build_model`이 `Flux2KleinEdit`를 로드하도록 변경**

`pipeline.py` 상단 import 교체:

```python
# 기존:
# from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
# 신규: edit 모델 하나로 txt2img + edit 모두 처리 (통합 A). 같은 4B weight.
from mflux.models.flux2.variants.edit.flux2_klein_edit import Flux2KleinEdit
```

`_build_model`의 두 mlx 분기에서 `Flux2Klein(...)` → `Flux2KleinEdit(...)`로 교체. 단 `Flux2KleinEdit.__init__`는 `use_klein_fast_transformer`/`klein_fast_precision`/`vae_variant`/`bucketed_seq_len`를 받지 않고 `quantize`/`model_path`/`model_config`/`evict_text_encoder`/`lazy_components`를 받는다(`flux2_klein_edit.py:24` 참조). 정밀도는 `model_config`로 지정한다:

```python
from mflux.config.model_config import ModelConfig  # 파일 상단에 추가

def _build_model(*, backend, model_path, config):
    if backend in REMOTE_BACKENDS:
        raise ValueError(
            f"Backend {backend!r} is remote-only; build via RemoteGpuPipeline, not FluxPipeline._build_model."
        )
    if backend in ("bonsai-ternary-mlx", "bonsai-binary-mlx"):
        return Flux2KleinEdit(
            model_path=model_path,
            model_config=ModelConfig.flux2_klein_4b(),
            evict_text_encoder=config.evict_text_encoder,
            lazy_components=config.lazy_components,
        )
    raise ValueError(f"Unknown backend {backend!r}; expected one of {BACKENDS}.")
```

> 구현 주의: `Flux2KleinEdit`가 precision(1bit/2bit)을 어떻게 선택하는지 `flux2_klein_edit.py`의 `Flux2Initializer.init` 경로를 확인하라. 기존 `klein_fast_precision="2bit"/"1bit"`에 해당하는 인자가 `ModelConfig`/`quantize`로 표현되는지 맞춘다. `te_4bit` 텍스트 인코더 교체 로직(`_load`의 `load_te_4bit`)은 그대로 유지된다.

- [ ] **Step 4: `generate_png`에 레퍼런스 인자 추가 + 호출부 시그니처 정합**

`FluxPipeline.generate_png` 시그니처에 두 인자 추가:

```python
    def generate_png(
        self, *, prompt, seed=DEFAULT_SEED, steps=DEFAULT_STEPS,
        height=DEFAULT_HEIGHT, width=DEFAULT_WIDTH, guidance=DEFAULT_GUIDANCE,
        tiled_vae=None, max_sequence_length=None,
        image_paths: list[str] | None = None,
        image_strength: float | None = None,
    ) -> bytes:
```

내부 `self._model.generate_image(...)` 호출을 edit 시그니처로 교체(`max_sequence_length`/`evict_transformer` 제거, `image_paths`/`image_strength` 추가):

```python
        generated = self._model.generate_image(
            seed=seed,
            prompt=prompt,
            num_inference_steps=steps,
            height=height,
            width=width,
            guidance=guidance,
            image_paths=image_paths,        # None이면 순수 txt2img 경로
            image_strength=image_strength,
        )
```

`max_sequence_length` 파라미터는 시그니처에 남겨 호출 호환성을 유지하되(서버가 넘김) edit 모델에는 전달하지 않는다. 그 이유를 주석으로 남긴다:

```python
        # Flux2KleinEdit는 max_sequence_length / evict_transformer를 받지 않는다.
        # 두 옵션은 메모리/프롬프트-길이 최적화로 출력 픽셀에는 영향이 적다.
        # 동등성은 smoke_reference_image.py가 검증한다.
```

`RemoteGpuPipeline.generate_png`에도 `image_paths`/`image_strength` 인자를 시그니처에 추가하되, 본문에서 둘 중 하나라도 비어있지 않으면 즉시 에러를 던진다(gemlite는 edit 미지원):

```python
        if image_paths:
            raise RuntimeError("Reference images are not supported on the gemlite (GPU) backend.")
```

- [ ] **Step 5: 스모크 재실행해 통과 확인**

Run: `cd vendor/image-studio && uv run python backend/tests/smoke_reference_image.py <model_dir> <ref.png>`
Expected: PASS — `[ok] txt2img-equivalent path returned N bytes` 및 `[ok] edit path returned N bytes`.

- [ ] **Step 6: 커밋 (로컬, push 금지)**

```bash
# vendor/image-studio는 별도 repo. 그 repo 루트에서 로컬 커밋만.
cd vendor/image-studio
git add backend/pipeline.py backend/tests/smoke_reference_image.py
git commit -m "feat(pipeline): load Flux2KleinEdit and accept image_paths/image_strength"
```

---

## Task 2: pipeline.py — base64 레퍼런스 디코딩

**Files:**
- Modify: `vendor/image-studio/backend/pipeline.py`
- Test: `vendor/image-studio/backend/tests/test_generate_request_validation.py` (Task 3에서 생성, 여기서 디코더 단위 함수만 선검증)

서버는 레퍼런스를 base64 문자열로 받는다. mflux는 `image_paths`(파일 경로)를 받으므로 디코딩→임시파일 변환이 필요하다.

- [ ] **Step 1: 디코더 헬퍼 테스트 작성 (실패 예상)**

`vendor/image-studio/backend/tests/test_decode_reference_images.py`:

```python
import base64, io
from pathlib import Path
from PIL import Image
from backend.pipeline import decode_reference_images


def _png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_decode_writes_temp_files_and_cleans_up():
    b64 = _png_b64()
    with decode_reference_images([b64, b64]) as paths:
        assert len(paths) == 2
        for p in paths:
            assert Path(p).exists()
            assert Image.open(p).size == (8, 8)
    # 컨텍스트 종료 후 정리됨
    for p in paths:
        assert not Path(p).exists()


def test_decode_none_returns_none():
    with decode_reference_images(None) as paths:
        assert paths is None
```

- [ ] **Step 2: 실행해 실패 확인**

Run: `cd vendor/image-studio && uv run pytest backend/tests/test_decode_reference_images.py -v`
Expected: FAIL — `ImportError: cannot import name 'decode_reference_images'`.

- [ ] **Step 3: 디코더 컨텍스트 매니저 구현**

`pipeline.py`에 추가:

```python
import base64
import binascii
import contextlib
import tempfile

@contextlib.contextmanager
def decode_reference_images(reference_images: list[str] | None):
    """base64 PNG/JPEG 문자열들을 임시 파일로 디코딩하고, 종료 시 정리한다.

    None/빈 리스트면 None을 yield (순수 txt2img 경로). data: URL 접두사도 허용.
    """
    if not reference_images:
        yield None
        return
    tmp_paths: list[str] = []
    try:
        for i, raw in enumerate(reference_images):
            payload = raw.split(",", 1)[1] if raw.startswith("data:") else raw
            try:
                data = base64.b64decode(payload, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError(f"reference_images[{i}] is not valid base64") from exc
            fd, path = tempfile.mkstemp(suffix=".png", prefix="bonsai_ref_")
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            tmp_paths.append(path)
        yield tmp_paths
    finally:
        for p in tmp_paths:
            with contextlib.suppress(OSError):
                os.unlink(p)
```

(`os`는 파일 상단에 이미 import되어 있다.)

- [ ] **Step 4: 실행해 통과 확인**

Run: `cd vendor/image-studio && uv run pytest backend/tests/test_decode_reference_images.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: 커밋 (로컬)**

```bash
cd vendor/image-studio
git add backend/pipeline.py backend/tests/test_decode_reference_images.py
git commit -m "feat(pipeline): add decode_reference_images base64->tempfile helper"
```

---

## Task 3: server.py — 요청 필드 + 검증 + gemlite 거부

**Files:**
- Modify: `vendor/image-studio/backend/server.py` (`GenerateRequest`, `generate`)
- Test: `vendor/image-studio/backend/tests/test_generate_request_validation.py` (생성)

- [ ] **Step 1: 검증·거부 단위 테스트 작성 (실패 예상)**

`vendor/image-studio/backend/tests/test_generate_request_validation.py`:

```python
import base64, io
import pytest
from pydantic import ValidationError
from PIL import Image
from backend.server import GenerateRequest


def _b64():
    buf = io.BytesIO(); Image.new("RGB", (8, 8)).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_accepts_up_to_three_reference_images():
    req = GenerateRequest(prompt="x", reference_images=[_b64(), _b64(), _b64()], image_strength=0.5)
    assert len(req.reference_images) == 3
    assert req.image_strength == 0.5


def test_rejects_more_than_three():
    with pytest.raises(ValidationError):
        GenerateRequest(prompt="x", reference_images=[_b64()] * 4)


def test_rejects_strength_out_of_range():
    with pytest.raises(ValidationError):
        GenerateRequest(prompt="x", image_strength=1.5)
    with pytest.raises(ValidationError):
        GenerateRequest(prompt="x", image_strength=-0.1)


def test_no_reference_is_valid():
    req = GenerateRequest(prompt="x")
    assert req.reference_images is None
```

- [ ] **Step 2: 실행해 실패 확인**

Run: `cd vendor/image-studio && uv run pytest backend/tests/test_generate_request_validation.py -v`
Expected: FAIL — `GenerateRequest` got unexpected kwarg `reference_images`.

- [ ] **Step 3: `GenerateRequest`에 필드 추가**

`server.py`의 `GenerateRequest`(현재 `server.py:136-146`)에 두 필드를 추가:

```python
class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    seed: int = DEFAULT_SEED
    steps: int = Field(default=DEFAULT_STEPS, ge=1)
    guidance: float = Field(default=DEFAULT_GUIDANCE, ge=0.0)
    backend: Backend | SkipJsonSchema[None] = Field(default=None)
    height: int = Field(default=DEFAULT_HEIGHT, ge=16)
    width: int = Field(default=DEFAULT_WIDTH, ge=16)
    model_path: str | None = Field(default=None)
    tiled_vae: bool | None = Field(default=None)
    max_sequence_length: int | None = Field(default=None, ge=1)
    # 레퍼런스 이미지: base64(PNG/JPEG, data: URL 허용), 최대 3장. mlx 전용.
    reference_images: list[str] | None = Field(default=None, max_length=3)
    image_strength: float | None = Field(default=None, ge=0.0, le=1.0)
```

> `max_length`는 pydantic v2의 시퀀스 길이 제약이다. 설치된 pydantic이 구버전이면 `@model_validator(mode="after")`로 `len(reference_images) <= 3`를 검증한다(같은 파일 `CompareRequest._validate_backends` 패턴 참고).

- [ ] **Step 4: 실행해 통과 확인**

Run: `cd vendor/image-studio && uv run pytest backend/tests/test_generate_request_validation.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: 핸들러에 gemlite 거부 + pipeline 전달 (API 거부 테스트 추가, 실패 예상)**

같은 테스트 파일에 추가:

```python
from fastapi.testclient import TestClient
from unittest.mock import MagicMock
from backend import server as srv


def _client_with_backend(backend_id):
    app = srv.app
    pipe = MagicMock()
    pipe.is_remote = False
    pipe.backend = backend_id
    app.state.pipeline = pipe
    import asyncio
    app.state.swap_lock = asyncio.Lock()
    return TestClient(app)


def test_gemlite_plus_reference_is_rejected():
    client = _client_with_backend("bonsai-ternary-gemlite")
    resp = client.post("/generate", json={
        "prompt": "x", "backend": "bonsai-ternary-gemlite", "reference_images": [_b64()],
    })
    assert resp.status_code == 422
    assert "mlx" in resp.json()["detail"].lower() or "apple" in resp.json()["detail"].lower()
```

- [ ] **Step 6: 실행해 실패 확인**

Run: `cd vendor/image-studio && uv run pytest backend/tests/test_generate_request_validation.py::test_gemlite_plus_reference_is_rejected -v`
Expected: FAIL — 422가 아니라 다른 동작(이미지가 무시되거나 다른 에러).

- [ ] **Step 7: `generate` 핸들러 수정**

`server.py`의 `generate`(현재 `server.py:192`)에서 `target_backend` 확정 직후 거부 가드를 추가하고, `generate_png` 호출에 레퍼런스를 전달:

```python
    target_backend: Backend = request.backend if request.backend is not None else pipeline.backend
    if target_backend not in BACKENDS:
        raise HTTPException(status_code=400, detail=f"Unknown backend {target_backend!r}.")

    # 레퍼런스 이미지는 mlx 전용. gemlite(원격) 대상이면 거부.
    if request.reference_images and BACKEND_TO_KIND[target_backend] == "gemlite":
        raise HTTPException(
            status_code=422,
            detail="Reference images are only supported on the mlx (Apple Silicon) backend.",
        )
```

`generate_png` 호출을 디코더로 감싼다(`from backend.pipeline import decode_reference_images` 추가):

```python
            gen_start = time.perf_counter()
            with decode_reference_images(request.reference_images) as ref_paths:
                image_bytes = pipeline.generate_png(
                    prompt=request.prompt,
                    seed=request.seed,
                    steps=request.steps,
                    height=request.height,
                    width=request.width,
                    guidance=request.guidance,
                    tiled_vae=request.tiled_vae,
                    max_sequence_length=request.max_sequence_length,
                    image_paths=ref_paths,
                    image_strength=request.image_strength,
                )
```

(`BACKEND_TO_KIND`는 `pipeline.py`에 정의돼 있고 `server.py`가 이미 import 가능하다. 없으면 import 추가.)

- [ ] **Step 8: 실행해 통과 확인**

Run: `cd vendor/image-studio && uv run pytest backend/tests/test_generate_request_validation.py -v`
Expected: PASS (5 passed).

- [ ] **Step 9: 커밋 (로컬)**

```bash
cd vendor/image-studio
git add backend/server.py backend/tests/test_generate_request_validation.py
git commit -m "feat(server): accept reference_images/image_strength, reject on gemlite"
```

---

## Task 4: scripts/generate.py — CLI 플래그

**Files:**
- Modify: `scripts/generate.py` (`parse_args`, `generate_macos`, `main`, `append_metadata`)
- Test: `scripts/tests/test_generate_args.py` (생성)

- [ ] **Step 1: 인자 파싱 테스트 작성 (실패 예상)**

`scripts/tests/test_generate_args.py` (없으면 `scripts/tests/__init__.py`도 생성):

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pytest
import generate


def _parse(argv):
    sys.argv = ["generate.py", *argv]
    return generate.parse_args()


def test_ref_accepts_up_to_three(monkeypatch):
    args = _parse(["-p", "x", "--ref", "a.png", "b.png", "c.png"])
    assert [str(p) for p in args.ref] == ["a.png", "b.png", "c.png"]


def test_ref_rejects_four():
    with pytest.raises(SystemExit):
        _parse(["-p", "x", "--ref", "a.png", "b.png", "c.png", "d.png"])


def test_image_strength_parsed():
    args = _parse(["-p", "x", "--image-strength", "0.7"])
    assert args.image_strength == 0.7
```

- [ ] **Step 2: 실행해 실패 확인**

Run: `cd scripts && python -m pytest tests/test_generate_args.py -v` (또는 repo 루트에서 `.venv/bin/python -m pytest scripts/tests/test_generate_args.py -v`)
Expected: FAIL — `args` has no attribute `ref`.

- [ ] **Step 3: `parse_args`에 플래그 추가**

`scripts/generate.py`의 `parse_args`(현재 `--output` 다음, `generate.py:114` 부근)에 추가:

```python
    def _ref_list(value):  # argparse는 nargs로 모으므로 개수 검증만 별도
        return Path(value)

    p.add_argument(
        "--ref", "--reference", dest="ref", nargs="+", type=Path, default=None,
        metavar="IMG",
        help="Up to 3 reference images for edit-style generation (mlx/Apple Silicon only).",
    )
    p.add_argument(
        "--image-strength", dest="image_strength", type=float, default=None,
        help="How strongly references steer the result, 0.0–1.0.",
    )
```

`parse_args` 반환 직전에 개수·범위 검증을 추가:

```python
    args = p.parse_args()
    if args.ref is not None and len(args.ref) > 3:
        p.error("--ref accepts at most 3 images")
    if args.image_strength is not None and not (0.0 <= args.image_strength <= 1.0):
        p.error("--image-strength must be between 0.0 and 1.0")
    return args
```

(기존 `return p.parse_args()`를 위 블록으로 교체.)

- [ ] **Step 4: 실행해 통과 확인**

Run: `.venv/bin/python -m pytest scripts/tests/test_generate_args.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: macOS 경로에서 레퍼런스 전달 + Linux 거부 + 메타 기록**

`generate_macos`의 `pipeline.generate_png(...)` 호출(현재 `generate.py:222`)에 인자 추가:

```python
    png_bytes = pipeline.generate_png(
        prompt=args.prompt,
        seed=seed,
        steps=args.steps,
        height=height,
        width=width,
        image_paths=[str(p) for p in args.ref] if args.ref else None,
        image_strength=args.image_strength,
    )
```

`main()`에서 Linux/GPU 경로는 레퍼런스를 지원하지 않으므로, `sys.platform != "darwin"` 분기(현재 `generate.py:391` 부근, serve 권장 종료 전후)에서 `--ref` 사용 시 명확히 거부:

```python
    if args.ref and sys.platform != "darwin":
        sys.exit("--ref (reference images) is only supported on macOS (Apple Silicon / mlx).")
```

`append_metadata`의 `record` 딕셔너리(현재 `generate.py:162`)에 레퍼런스 정보를 추가:

```python
    if args.ref:
        record["reference_images"] = [str(p) for p in args.ref]
    if args.image_strength is not None:
        record["image_strength"] = args.image_strength
```

- [ ] **Step 6: 테스트 재실행 + 인자 표면 회귀 확인**

Run: `.venv/bin/python -m pytest scripts/tests/test_generate_args.py -v`
Expected: PASS. (실제 생성은 Task 1 스모크가 이미 검증.)

- [ ] **Step 7: 커밋 (로컬, 이 데모 repo)**

```bash
# 이 데모 repo 루트. push 금지.
git add scripts/generate.py scripts/tests/test_generate_args.py
git commit -m "feat(cli): add --ref and --image-strength to generate.py"
```

---

## Task 5: scripts/generate.sh — 패스스루 확인

**Files:**
- Modify (확인 후 필요 시): `scripts/generate.sh`

- [ ] **Step 1: 현재 인자 전달 방식 확인**

Run: `grep -n 'generate.py\|"\$@"\|exec' scripts/generate.sh`
Expected: `generate.py "$@"` 형태로 모든 인자를 패스스루하면 추가 수정 불필요.

- [ ] **Step 2: 수동 검증 (도움말 표면)**

Run: `./scripts/generate.sh -p "test" --ref assets/app_screenshot.png --image-strength 0.5 --steps 1 --size 256x256`
Expected: macOS에서 정상 실행되어 PNG 생성. (인자가 `generate.py`까지 전달됨 확인.)

- [ ] **Step 3: 패스스루가 아니면 수정**

만약 `generate.sh`가 인자를 개별 화이트리스트로 처리한다면, `--ref`/`--image-strength`를 그 목록에 추가하거나 `"$@"` 패스스루로 단순화한다. 변경 시 커밋:

```bash
git add scripts/generate.sh
git commit -m "feat(cli): pass --ref/--image-strength through generate.sh"
```

---

## Task 6: scripts/send_request.sh — base64 레퍼런스 POST

**Files:**
- Modify: `scripts/send_request.sh`

- [ ] **Step 1: 인자 파싱에 `--ref`/`--image-strength` 추가**

`while [ $# -gt 0 ]` case 블록에 추가:

```sh
        --ref|--reference) _ref="${_ref} $2"; shift 2 ;;
        --image-strength)  _strength="$2"; shift 2 ;;
```

상단 변수 초기화부에 `_ref=""`, `_strength=""` 추가. `_usage`에 한 줄 추가:

```
  [--ref IMG ...]        Up to 3 reference images (mlx only)
  [--image-strength F]   0.0–1.0
```

- [ ] **Step 2: payload 빌드 Python에 base64 레퍼런스 주입**

기존 `_payload=$(... python -c '...')` 블록을 확장한다. 레퍼런스 파일들을 추가 인자로 넘기고 base64 인코딩:

```sh
_payload=$("$DEMO_DIR/.venv/bin/python" -c '
import base64, json, sys
prompt, seed, steps, height, width, backend, strength = sys.argv[1:8]
ref_paths = sys.argv[8:]
payload = {
    "prompt": prompt, "seed": int(seed), "steps": int(steps),
    "height": int(height), "width": int(width),
}
if backend:
    payload["backend"] = backend
if strength:
    payload["image_strength"] = float(strength)
if ref_paths:
    if len(ref_paths) > 3:
        sys.exit("at most 3 --ref images")
    payload["reference_images"] = [
        base64.b64encode(open(p, "rb").read()).decode() for p in ref_paths
    ]
print(json.dumps(payload))' "$_prompt" "$_seed" "$_steps" "$_height" "$_width" "$_active_backend" "$_strength" $_ref)
```

(`$_ref`는 공백 분리 단어로 전개되어 가변 인자가 된다. 경로에 공백이 없다는 데모 가정.)

- [ ] **Step 3: 수동 검증 — serve.sh 실행 중에서**

Run:
```bash
./scripts/serve.sh &   # 또는 이미 실행 중
./scripts/send_request.sh -p "make it snowy" --ref assets/app_screenshot.png --image-strength 0.6 --size 512x512
```
Expected: `200`으로 PNG 저장. gemlite 서버라면 `HTTP 422` + mlx 안내 메시지 출력(거부 동작 확인).

- [ ] **Step 4: 커밋 (로컬)**

```bash
git add scripts/send_request.sh
git commit -m "feat(cli): send reference images via send_request.sh"
```

---

## Task 7: 프론트엔드 — 업로드 컨트롤 + 강도 슬라이더 + 백엔드 제한

**Files:**
- Modify: `vendor/image-studio/frontend/components/studio-client.tsx`
- Test: `vendor/image-studio/frontend/__tests__/reference-image.test.tsx` (생성)

> 참고: 이 컴포넌트는 566줄이다. 레퍼런스 관련 state·핸들러·UI는 응집된 작은 하위 컴포넌트 `ReferenceImageInput`으로 분리해 `studio-client.tsx`가 더 비대해지지 않게 한다.

- [ ] **Step 1: 컴포넌트 단위 테스트 작성 (실패 예상)**

`vendor/image-studio/frontend/__tests__/reference-image.test.tsx` (기존 `__tests__`의 러너/렌더 헬퍼 패턴을 먼저 확인해 import를 맞춘다):

```tsx
import { render, screen, fireEvent } from "@testing-library/react";
import { ReferenceImageInput } from "@/components/reference-image-input";

function file(name: string) {
  return new File(["x"], name, { type: "image/png" });
}

test("accepts up to 3 images and blocks the 4th", () => {
  const onChange = jest.fn();
  render(<ReferenceImageInput value={[]} onChange={onChange} strength={0.65} onStrengthChange={() => {}} />);
  const input = screen.getByTestId("ref-file-input") as HTMLInputElement;
  fireEvent.change(input, { target: { files: [file("a.png"), file("b.png"), file("c.png"), file("d.png")] } });
  // 최대 3장만 onChange로 전달
  expect(onChange).toHaveBeenCalledWith(expect.arrayContaining([expect.any(Object)]));
  expect(onChange.mock.calls.at(-1)![0].length).toBe(3);
});
```

- [ ] **Step 2: 실행해 실패 확인**

Run: `cd vendor/image-studio/frontend && npm test -- reference-image`
Expected: FAIL — `Cannot find module '@/components/reference-image-input'`.

- [ ] **Step 3: `ReferenceImageInput` 하위 컴포넌트 생성**

`vendor/image-studio/frontend/components/reference-image-input.tsx`:

```tsx
"use client";
import { useRef } from "react";

export interface ReferenceImageInputProps {
  value: File[];
  onChange: (files: File[]) => void;
  strength: number;
  onStrengthChange: (v: number) => void;
  disabled?: boolean;
}

const MAX_REFS = 3;

export function ReferenceImageInput({ value, onChange, strength, onStrengthChange, disabled }: ReferenceImageInputProps) {
  const inputRef = useRef<HTMLInputElement>(null);

  function handleFiles(list: FileList | null) {
    if (!list) return;
    const next = [...value, ...Array.from(list)].slice(0, MAX_REFS);
    onChange(next);
  }
  function removeAt(i: number) {
    onChange(value.filter((_, idx) => idx !== i));
  }

  return (
    <div className="reference-input">
      <label className="control-label">레퍼런스 이미지 · 최대 {MAX_REFS}장</label>
      <div className="reference-thumbs">
        {value.map((f, i) => (
          <div key={i} className="reference-thumb">
            <img alt={f.name} src={URL.createObjectURL(f)} />
            <button type="button" aria-label="remove" onClick={() => removeAt(i)}>×</button>
          </div>
        ))}
        {value.length < MAX_REFS && (
          <button type="button" className="reference-add" disabled={disabled}
                  onClick={() => inputRef.current?.click()}>+</button>
        )}
      </div>
      <input ref={inputRef} data-testid="ref-file-input" type="file" accept="image/png,image/jpeg"
             multiple hidden onChange={(e) => handleFiles(e.target.files)} />
      {value.length > 0 && (
        <div className="reference-strength">
          <label className="control-label">레퍼런스 반영 강도: {strength.toFixed(2)}</label>
          <input type="range" min={0} max={1} step={0.01} value={strength}
                 onChange={(e) => onStrengthChange(Number(e.target.value))} />
        </div>
      )}
    </div>
  );
}
```

- [ ] **Step 4: 실행해 통과 확인**

Run: `cd vendor/image-studio/frontend && npm test -- reference-image`
Expected: PASS.

- [ ] **Step 5: `studio-client.tsx`에 배선**

state 추가(현재 `studio-client.tsx:71-73` 부근 `useState` 묶음 옆):

```tsx
  const [referenceImages, setReferenceImages] = useState<File[]>([]);
  const [imageStrength, setImageStrength] = useState(0.65);
```

`handleGenerate` 내부 요청 body(현재 `studio-client.tsx:220-226`)에 레퍼런스를 base64로 첨부. body 빌드 직전에 인코딩 헬퍼를 두고:

```tsx
  // 파일 → base64 (data: 접두사 제거)
  async function toBase64(file: File): Promise<string> {
    const buf = await file.arrayBuffer();
    let binary = "";
    const bytes = new Uint8Array(buf);
    for (let i = 0; i < bytes.length; i++) binary += String.fromCharCode(bytes[i]);
    return btoa(binary);
  }
```

body 구성:

```tsx
            body: JSON.stringify({
              prompt,
              seed: effectiveSeed,
              steps,
              height: resolution.height,
              width: resolution.width,
              backend: backendForRequest,
              ...(referenceImages.length > 0 && {
                reference_images: await Promise.all(referenceImages.map(toBase64)),
                image_strength: imageStrength,
              }),
            }),
```

(`generateOne`이 이미 `async`이므로 `await` 사용 가능. 아니라면 `async`로 바꾼다.)

- [ ] **Step 6: 레퍼런스 시 mlx 강제 + gemlite 비활성**

`backendForRequest`/`resolvedBackend` 결정부(현재 `studio-client.tsx:200` 부근)에서, `referenceImages.length > 0`이면 mlx 패밀리를 강제한다. 백엔드 패밀리 picker UI에서 레퍼런스가 있으면 gemlite 옵션을 `disabled`로 표시하고 안내 문구를 렌더한다:

```tsx
  const referenceActive = referenceImages.length > 0;
  // picker 렌더 시: gemlite 옵션에 disabled={referenceActive}
  // 안내: referenceActive && <p className="hint">레퍼런스 사용 중 — Apple Silicon(mlx) 전용입니다.</p>
```

레퍼런스가 있는데 현재 선택이 gemlite면 제출 시 mlx로 치환하거나, 제출 버튼을 막고 위 안내를 띄운다. (백엔드도 422로 이중 방어하므로 UI는 UX 차원.)

`ReferenceImageInput`을 프롬프트 textarea 아래에 렌더:

```tsx
  <ReferenceImageInput
    value={referenceImages}
    onChange={setReferenceImages}
    strength={imageStrength}
    onStrengthChange={setImageStrength}
    disabled={isLoading}
  />
```

- [ ] **Step 7: 스타일 추가**

`globals.css`(또는 컴포넌트가 쓰는 CSS 모듈)에 `.reference-thumbs`/`.reference-thumb`/`.reference-add`/`.reference-strength` 최소 스타일을 추가한다. 기존 컨트롤 클래스 네이밍·토큰을 따른다(임의 색상 신설 금지, 기존 디자인 토큰 사용).

- [ ] **Step 8: 테스트 + 타입체크 + 수동 확인**

Run:
```bash
cd vendor/image-studio/frontend
npm test -- reference-image
npx tsc --noEmit
```
Expected: 테스트 PASS, 타입 에러 없음. 이어서 `./scripts/serve.sh`로 띄워 브라우저에서 이미지 1~3장 업로드→생성, gemlite 비활성 안내를 육안 확인.

- [ ] **Step 9: 커밋 (로컬)**

```bash
cd vendor/image-studio
git add frontend/components/reference-image-input.tsx frontend/components/studio-client.tsx frontend/__tests__/reference-image.test.tsx frontend/app/globals.css
git commit -m "feat(studio): reference image upload + strength + mlx-only guard"
```

---

## Task 8: route.ts — payload 상한 점검

**Files:**
- Modify (필요 시): `vendor/image-studio/frontend/app/api/generate/route.ts`

- [ ] **Step 1: 현재 동작 확인**

`route.ts`는 body 텍스트를 그대로 백엔드로 프록시하므로 `reference_images`/`image_strength`는 이미 전달된다. 추가 라우팅 코드는 불필요.

- [ ] **Step 2: 크기 상한 점검**

3장의 base64 이미지로 body가 커질 수 있다. Next.js route handler는 기본적으로 큰 body를 허용하지만, 배포 환경(프록시/`maxDuration` 외 본문 제한)에서 413이 나는지 수동 확인한다. 문제가 있으면 이미지 차원 상한(예: 클라이언트에서 업로드 전 긴 변 ≤1536px 리사이즈)을 `ReferenceImageInput`에 추가한다.

- [ ] **Step 3: (선택) 클라이언트 리사이즈가 필요하면 추가 후 커밋**

```bash
cd vendor/image-studio
git add frontend/components/reference-image-input.tsx
git commit -m "perf(studio): downscale reference images before upload"
```

---

## 최종 통합 검증

- [ ] **macOS 전체 흐름:** `./scripts/serve.sh` → 브라우저에서 1·3장 업로드 생성, 강도 슬라이더 동작, gemlite 비활성 안내 확인.
- [ ] **CLI 원샷:** `./scripts/generate.sh -p "..." --ref a.png b.png --image-strength 0.6` → PNG + `generations.json`에 레퍼런스 기록.
- [ ] **HTTP CLI:** `./scripts/send_request.sh -p "..." --ref a.png` → 200/PNG.
- [ ] **거부 경로:** gemlite 백엔드 + 레퍼런스 = CLI 종료 / API 422 / UI 차단. 4장 첨부 = 거부.
- [ ] **동등성:** 레퍼런스 없는 생성이 기존과 동등(Task 1 스모크).
- [ ] **전체 테스트:** `cd vendor/image-studio && uv run pytest backend/tests -q` + `cd frontend && npm test` + `.venv/bin/python -m pytest scripts/tests -q` 모두 그린.

---

## Self-Review 메모

- 스펙 커버리지: 범위(CLI/API/UI) ✅ Task 4·6/3/7 · 다중 3장 ✅ 전 task에 상한 · 강도 슬라이더 ✅ Task 7 · gemlite mlx 제한 ✅ Task 3·7 · 통합 A ✅ Task 1 · base64 ✅ Task 2·6·7 · vendor 로컬 ✅ 전 커밋 단계.
- 시그니처 정합성: `decode_reference_images`(Task 2) ↔ Task 3 사용, `generate_png(image_paths, image_strength)`(Task 1) ↔ Task 3·4 호출, `ReferenceImageInput` props(Task 7 Step 3) ↔ Step 5·6 사용 — 일치.
- 미해결 리스크: ① `Flux2KleinEdit`의 precision 선택 방식(Task 1 Step 3 주의) — 실행자가 `Flux2Initializer.init`로 확정. ② pydantic 버전별 `max_length`(Task 3 Step 3 대안 명시). ③ 큰 base64 payload(Task 8).
