# pp-gpu

GPU model servers (STT, TTS, embedding) for PP.

`pp-worker`가 부르는 모델 서버 모음이다. 엔진(Whisper, Qwen3-TTS, bge-m3 등)은 포크하지 않고 라이브러리로 설치하며, 이 레포에는 엔진을 감싸는 서버 코드·설정·계약 검사만 둔다. sLLM(vLLM)은 이 레포가 아니라 `pp-llm`에서 다룬다.

## 구성

| 경로 | 내용 |
|---|---|
| `contracts/openapi.yaml` | 백엔드(`pp-worker`) ↔ 모델 서버 계약의 **원본**. L6 STT, L7 TTS, L9 임베딩, 공통 규칙 |
| `src/pp_gpu/common/` | 모든 서버가 같이 쓰는 코드: Bearer 인증(관리 키 분리), `X-Request-Id`·`X-Priority`·`X-Deadline-Ms`, 우선순위 대기열(한 번에 추론 1건), 오류 형식, `/healthz`·`/readyz`·`/v1/info` |
| `src/pp_gpu/stt/`, `tts/`, `embedding/` | API 층과 엔진 인터페이스. 실제 엔진 어댑터는 이슈 #2(STT)·#3(임베딩)·#4(TTS)에서 추가 |
| `src/pp_gpu/mock/` | 같은 계약을 지키는 목업 서버. 모델·GPU 없이 STT·TTS·임베딩을 한 포트에서 흉내 낸다 |
| `tests/unit/` | 대기열(우선순위·마감·상한·스트림), WAV·머리글 처리 |
| `tests/contract/` | 계약 검사. 기본은 목업 대상, 환경 변수로 실제 서버 대상 |

### 공통 규칙 (요약)

- 인증: `Authorization: Bearer <PP_GPU_MODEL_API_KEY>`. 목소리 관리(`/v1/voices`)는 `PP_GPU_ADMIN_API_KEY`.
- 우선순위: `X-Priority: qa | live | batch`(없으면 `batch`). `qa`가 항상 먼저. `batch`는 대기열 상한을 넘으면 429 + `Retry-After`, `qa`·`live`는 거절하지 않는다.
- 마감: `X-Deadline-Ms`(남은 밀리초). 그 안에 결과가 안 나오면 504, 대기열에 남은 요청은 버린다.
- 오류: `{"error": {"code", "message", "retryable"}}`. 400·401·404·413·422·429·503·504.
- 준비: `/readyz`는 모델 적재와 예열 추론이 끝나야 200. 그 전에는 추론 API가 503 + `Retry-After`.
- 디코딩 설정은 요청이 아니라 서버 설정에 고정하고 응답의 `config_id`로 알린다.
- 서버는 음성·텍스트를 로그에 남기지 않는다(요청 ID·경로·상태·시간만).

## 실행

필요한 것: Python 3.11, [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env    # 키 값을 바꾼다
uv run pp-gpu-mock      # 목업 서버, 기본 http://localhost:8000
```

```bash
curl -s localhost:8000/readyz
curl -s -H "Authorization: Bearer change-me-model-key" localhost:8000/v1/info
curl -s -H "Authorization: Bearer change-me-model-key" -H "Content-Type: application/json" \
  -d '{"input": ["제안서 조각"]}' localhost:8000/v1/embeddings
```

API 문서는 서버를 띄운 뒤 `http://localhost:8000/docs`에서 볼 수 있다. 계약의 기준은 `contracts/openapi.yaml`이다.

### 목업 서버가 돌려주는 것

| API | 목업 동작 |
|---|---|
| STT | 에너지로 말소리 구간을 찾고, 그 구간에 고정 한국어 어절(필러 포함)을 고르게 배치. 무음이면 빈 결과. 작업 API는 URL을 내려받지 않고 30초 합성 음성을 전사 |
| TTS | 글자 수에 비례하는 길이의 신호음(24kHz). 같은 입력이면 같은 길이. 목소리 `mock_voice_1~3`(말투 `neutral`·`cold`·`warm`) |
| 임베딩 | 문장 해시로 만든 1,024차원 정규화 벡터. 같은 문장이면 같은 벡터 |

## 검사

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest
```

실제 엔진 서버를 대상으로 계약 검사를 돌릴 때:

```bash
PP_GPU_BASE_URL=http://<gpu-host>:<port> PP_GPU_TEST_MODEL_KEY=... PP_GPU_TEST_ADMIN_KEY=... uv run pytest tests/contract
```

서버가 `/v1/info`의 `features`에 없는 기능(예: STT 서버의 `tts`) 검사는 건너뛴다. CI(GitHub Actions)에는 GPU가 없어서 린트·단위 테스트·목업 계약 검사만 돌린다.

## 새 엔진 붙이기

1. `SttEngine`·`TtsEngine`·`EmbeddingEngine` 중 하나를 상속해 `load()`, `warmup()`, 추론 함수(`transcribe`·`synthesize`·`embed`)를 구현한다. 추론 함수는 블로킹이어도 된다(대기열이 작업 스레드에서 한 번에 하나씩 실행).
2. 엔진 이름·모델·리비전·`config_id`를 클래스 속성(또는 설정 파일)으로 채운다.
3. `create_app(engines=[...], routers=[...])`로 서버를 만들고, 계약 검사를 실제 서버 대상으로 통과시킨다.

## 작업 방식

큰 단위는 issue를 먼저 만들고 `feat/<이슈번호>-<설명>` 브랜치에서 개발한 뒤 PR(`Closes #N`)로 합친다. `main`에 직접 커밋하지 않는다.
