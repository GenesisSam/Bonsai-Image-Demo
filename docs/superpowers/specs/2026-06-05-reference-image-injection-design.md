# 레퍼런스 이미지 주입 — 설계 문서

- 날짜: 2026-06-05
- 상태: 승인 대기 → 구현 계획(writing-plans)으로 전환 예정
- 범위: CLI + 백엔드 API + 웹 스튜디오 전체

## 1. 목적

Bonsai 이미지 생성에 **레퍼런스 이미지**를 입력으로 주입한다. 사용자는
텍스트 프롬프트와 함께 최대 3장의 레퍼런스 이미지를 첨부하고, 반영 강도를
조절해 edit-style 생성을 한다.

## 2. 배경 — 현재 구조

이 데모 repo는 오케스트레이션 레이어이고, 실제 추론은
`vendor/image-studio`(별도 git repo, `setup.sh`가 clone)의 파이프라인과
`vendor/mflux-prism`(editable install된 mflux 포크)가 담당한다.

진입점 3개:

1. CLI 원샷 — `scripts/generate.sh` → `scripts/generate.py` →
   `FluxPipeline.generate_png()` (in-process, macOS/mlx)
2. HTTP CLI — `scripts/send_request.sh` → Studio `POST /generate`
3. 웹 — `frontend/components/studio-client.tsx` →
   `frontend/app/api/generate/route.ts` → Studio `POST /generate`

Studio `POST /generate`(`backend/server.py`)는 `FluxPipeline`(mlx, 로컬) 또는
`RemoteGpuPipeline`(gemlite, HTTP 프록시)로 라우팅한다.

### 엔진은 이미 레퍼런스 이미지를 지원한다

`vendor/mflux-prism`에 `Flux2KleinEdit` variant가 구현되어 있다:

```
Flux2KleinEdit.generate_image(
    seed, prompt, num_inference_steps, height, width, guidance,
    image_paths: list[Path|str] | None = None,   # 다중 레퍼런스
    image_strength: float | None = None,         # 반영 강도
    scheduler="flow_match_euler_discrete",
)
```

- `image_paths`가 비면 `prepare_reference_image_conditioning`이 `(None, None)`을
  반환 → 순수 txt2img와 동등한 경로로 동작.
- txt2img(`Flux2Klein`)와 **동일한 4B transformer/weight**를 사용 → 별도 edit
  체크포인트 다운로드 불필요.

### 핵심 제약 — GPU(gemlite) 백엔드는 edit 미지원

`backend_gpu/pipeline_gpu.py`의 `GpuPipeline.generate_png()`는 프롬프트만
받는다. 레퍼런스 토큰 concat 경로가 없다. 따라서 레퍼런스 이미지 기능은
**mlx(Apple Silicon) 백엔드 전용**이다.

## 3. 확정된 결정

| 항목 | 결정 |
|---|---|
| 적용 범위 | CLI + 백엔드 API + 웹 UI 전체 |
| 레퍼런스 장수 | 다중, 최대 3장 |
| 강도(`image_strength`) | UI 슬라이더로 노출, 합리적 기본값 |
| GPU(gemlite) 처리 | mlx로 자동 제한 + 안내 (UI), API 422 / CLI 에러 |
| pipeline 통합 | A — `Flux2KleinEdit` 단일화, `image_paths` 유무로 분기 |
| 데이터 전송 | base64 JSON (멀티파트 미도입) |
| vendor 수정 관리 | 이 데모 repo의 `vendor/` 안에서 로컬 진행, 동작 검증 |

## 4. 변경 지점

### 4.1 `vendor/image-studio/backend/pipeline.py`
- `FluxPipeline._build_model`이 mlx 백엔드에 대해 `Flux2KleinEdit`를 로드하도록
  변경(같은 weight·precision 인자 유지).
- `FluxPipeline.generate_png(...)`에 `image_paths: list[str] | None = None`,
  `image_strength: float | None = None` 인자 추가 → 내부에서
  `self._model.generate_image(..., image_paths=…, image_strength=…)` 호출.
- `image_paths`가 None/빈 리스트면 기존과 동일한 호출 형태 유지(동등성 보장 대상).
- base64 입력을 디코딩해 임시 파일 경로 리스트로 변환하는 헬퍼(또는 mflux가
  허용하면 바이트/PIL 직접 전달). 임시 파일은 생성 후 정리.

### 4.2 `vendor/image-studio/backend/server.py`
- `GenerateRequest`에 필드 추가:
  - `reference_images: list[str] | None`(base64, 최대 3장 — `model_validator`로
    길이 검증)
  - `image_strength: float | None`(0.0–1.0 범위 검증)
- `generate` 핸들러: `reference_images`가 있고 대상 backend가 gemlite면
  `HTTPException(422, "레퍼런스 이미지는 mlx(Apple Silicon) 백엔드에서만
  지원됩니다")`. 정상 시 pipeline에 전달.

### 4.3 `vendor/image-studio/frontend`
- `components/studio-client.tsx`: 프롬프트 입력 아래에
  - 레퍼런스 드롭존(파일 선택/드래그, 최대 3장, 썸네일 + 개별 삭제)
  - 레퍼런스 반영 강도 슬라이더
  - 레퍼런스가 1장 이상이면 gemlite 백엔드 옵션 비활성 + 안내 문구, 자동으로
    mlx 백엔드 선택
- 업로드 파일을 base64로 인코딩해 생성 요청 body에 포함.
- `app/api/generate/route.ts`: 새 필드(`reference_images`, `image_strength`)를
  백엔드로 그대로 프록시.

### 4.4 이 데모 repo `scripts/`
- `scripts/generate.py`:
  - `--ref PATH [PATH ...]`(최대 3장 검증), `--image-strength FLOAT` 플래그 추가.
  - `generate_macos`에서 `generate_png(image_paths=…, image_strength=…)` 전달.
  - gemlite/Linux 경로에서 `--ref` 사용 시 명확한 에러로 종료.
  - `append_metadata` 레코드에 레퍼런스 경로·강도 기록.
- `scripts/generate.sh`: 새 플래그를 `generate.py`로 패스스루.
- `scripts/send_request.sh`: `--ref` 파일을 base64로 읽어 `/generate` JSON body에
  `reference_images`로 포함, `--image-strength` 전달.

## 5. 데이터 흐름 (레퍼런스 포함 생성)

```
[UI 드롭존 / --ref 파일]
   → base64 인코딩
   → POST /generate { prompt, reference_images[], image_strength, backend, ... }
   → server.py: backend==gemlite && images ? 422 : 통과
   → FluxPipeline.generate_png(image_paths=<decoded tmp paths>, image_strength=…)
   → Flux2KleinEdit.generate_image(image_paths=…, image_strength=…)
   → PNG bytes 반환
```

레퍼런스 없는 생성은 `image_paths=None`으로 기존 경로와 동일.

## 6. 테스트 전략

1. **동등성(통합 A의 핵심)**: 동일 prompt/seed/size로 레퍼런스 없이 생성한
   결과가 기존 txt2img 경로와 동등함을 스모크로 확인.
2. **edit 스모크**: 레퍼런스 1장·3장으로 정상 생성(PNG 반환, 크기 일치).
3. **백엔드 거부**: gemlite + 레퍼런스 = API 422 / CLI 에러.
4. **입력 검증**: 레퍼런스 4장 첨부 거부, `image_strength` 범위 밖 거부.

## 7. 범위 제외 (YAGNI)

- gemlite(GPU) edit 지원 — 별도 커널 작업, 이번 범위 밖.
- 레퍼런스 종횡비 자동 추론(현재는 사용자가 크기 지정).
- 마스크/인페인팅, 영역 지정 편집.
- `/generate/compare` 엔드포인트의 레퍼런스 확장.

## 8. 운영 메모

- `vendor/`는 이 repo에서 gitignore되며 `setup.sh`가 clone한다. 수정은 `vendor/`
  안에서 로컬로 진행하고 동작만 검증한다. upstream 반영(커밋/PR)은 후속 작업.
- 임시로 디코딩한 레퍼런스 파일은 생성 후 정리해 누수를 막는다.

## 9. 구현 노트 (2026-06-05, 실제 구현 결과)

설계의 핵심 가정("같은 4B weight라 edit 모델 단일화는 얇은 배선")은 **부분적으로 틀렸다.**
실제 생성을 돌려 보니 mflux 쪽에 3개의 숨은 버그/공백이 있었고, 이를 잡기 위해
**`vendor/mflux-prism`도 fork해 수정(신규 Task 0)**해야 했다.

1. **packed-weight 미지원**: Bonsai 모델은 transformer를 `transformer-packed-mflux/`
   (megakernel-packed)로만 제공하고 표준 `transformer/`가 없다. `Flux2Klein`(txt2img)은
   `use_klein_fast_transformer`+`klein_fast_precision`로 이를 읽지만, `Flux2KleinEdit`에는
   그 배선이 없어 `FileNotFoundError`. → **Task 0**: `Flux2KleinEdit.__init__`에 두 파라미터를
   추가해 `Flux2Initializer.init`에 전달(megakernel forward는 표준과 시그니처 동일, 수정 불필요).
2. **no-reference concat crash**: `_predict`가 `image_latents=None`(레퍼런스 없음)일 때도
   무조건 `mx.concatenate([latents, image_latents])`를 호출 → `TypeError`. "레퍼런스 없으면
   순수 txt2img"라는 통합 A의 전제가 코드 레벨에서 거짓이었다. → guard 3줄 추가.
3. **transformer 미로드**: `Flux2KleinEdit.generate_image`가 `Flux2Klein`과 달리
   transformer/VAE를 로드하지 않음. → `Flux2Initializer.load_transformer_and_vae(self)` 한 줄 추가.

또한 `vae_variant="small"` 제거는 오히려 **더 정확**했다(baked 모델은 full decoder,
eviction 패치가 on-disk `vae/`를 로드). 양쪽 경로 실제 생성 스모크 통과:
레퍼런스 없음 361KB PNG, 레퍼런스 있음 455KB PNG.

**repo 구성**: 3개 모두 `GenesisSam`으로 fork, 브랜치 `feat/reference-image-injection`,
origin=fork(push 허용)·upstream=PrismML(push 금지).

**Task 8 후속 메모**: 3장의 base64 레퍼런스로 요청 body가 ~4–5MB가 될 수 있어 Next.js route
핸들러의 기본 본문 한도(4MB)에 걸릴 수 있다. 필요 시 업로드 전 클라이언트 리사이즈 또는
한도 상향. 현재는 미적용(follow-up).
