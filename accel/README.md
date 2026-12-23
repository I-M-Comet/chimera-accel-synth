# accel: 무음발화(SSI) 가속도계 신호 합성

CHIMERA(원래 `chimera-vocal-synth`)에 이 프로젝트가 더한 것은 모두 이 폴더에 있습니다.
`accel/` 밖의 원래 코드는 고치지 않고 가져다 쓰기만 하므로, 원래 저장소를 업데이트해도 이 폴더와 겹치지 않습니다.

자세한 설명은 [docs/accel.md](docs/accel.md)에 있습니다.

## 작업 규칙

이 프로젝트의 수정과 추가는 웬만하면 `accel/` 안에서 합니다.

- `accel/` 밖의 원래 CHIMERA 코드는 import해서 쓰기만 하고 고치지 않습니다.
  여기에는 `src/`, `crates/`, `tests/`, `tools/`, `docs/`, `package.json`, `tsconfig.json`, `vite.config.ts`가 들어갑니다.
- 새 파일은 종류에 맞는 하위 폴더에 둡니다.

  | 종류 | 위치 |
  |---|---|
  | 페이지 코드 | `accel/src/` |
  | 테스트 (`*.test.ts`) | `accel/tests/` |
  | 일괄 처리·분석 스크립트 | `accel/tools/` |
  | 인식 모델 학습 비교 (합성 신호의 효과) | `accel/decoder/` |
  | 문서 | `accel/docs/` |

- 원래 코드와 다르게 동작해야 하면 원래 파일을 고치지 말고 `accel/src/`에서 감싸거나 필요한 부분을 가져와 바꿉니다.
  예를 들어 원래 엔진은 조음 값을 약 60 Hz로만 내보내서 두 번 미분하기에는 너무 거칠었습니다.
  그래서 `synth.ts`는 엔진을 고치지 않고, 엔진 인스턴스를 따로 띄워 제어 스텝(750 Hz)마다 값을 저장합니다.
- 밖을 고칠 수밖에 없을 때만 예외로 합니다. 엔진 버그, wasm 인터페이스 변경, 새 패키지 추가가 그런 경우입니다.
  - 예외는 따로 커밋합니다.
  - 아래 표에 파일과 이유를 적습니다.
- 확인 방법: 아래 명령의 출력이 비어 있으면 `accel/` 밖은 원래 그대로입니다.
  `30f0e93`은 마지막으로 합친 원래 CHIMERA 커밋이며, 원래 저장소를 다시 합치면 그 커밋으로 바꿉니다.

  ```powershell
  git diff 30f0e93 --stat -- . ':!accel'
  ```

### `accel/` 밖을 고친 내역

| 날짜 | 파일 | 이유 |
|---|---|---|
| (없음) | | |

## 구성

```
accel/
├── index.html          페이지 (http://127.0.0.1:5317/accel/)
├── src/
│   ├── synth.ts        텍스트 → 음소 → 엔진 오프라인 렌더 → 조음 궤적
│   ├── sensors.ts      센서 위치·축, 조음 → 센서 운동 → 가속도, 가속도계 모델
│   ├── plot.ts         센서별 X/Y/Z 그래프
│   ├── main.ts         페이지 제어(3D 머리, 재생, 설정)
│   └── export.ts       CSV와 메타데이터 JSON
├── tests/accel.test.ts 자동 테스트
├── tools/
│   ├── synth-batch.ts  단어·문장 목록 → 항목별 합성 가속도
│   ├── compare.py      실측 IMU와 합성 신호 비교 (여러 말 속도 중 고르기 포함)
│   ├── axis_check.py   보드 Y축 방향 검증
│   ├── rate_sweep.py   엔진 말 속도별 비교 결과 모으기
│   └── word_viewer.py  단어 시행별 합성과 5명 실측을 나란히 보는 창 (평활 값, 기울기 보정 공용/사람별, 병진 보정, 표시 필터 지정)
├── docs/
│   ├── accel.md        구현 설명과 실측 비교 결과
│   └── accel_explainer.pptx  처음 보는 사람용 설명 슬라이드 (가속도 계산 단계별 예)
└── tsconfig.json       accel/ 타입 검사 설정
```

## 가져다 쓰는 원래 코드 (읽기만 함)

- `src/wasm/`: 엔진 파사드, 플래너, wasm
- `src/ui/analysis.ts`, `src/ui/render/anatomy3d.ts`, `src/ui/render/profile.ts`, `src/ui/render/geom.ts`
- `tests/harness.ts`: 테스트에서 엔진 불러오기
- `public/data/cmudict.txt.gz`: `synth-batch.ts`의 영어 발음 사전

## 실행

저장소 루트(`chimera-accel-synth/`)에서 실행합니다.

```powershell
bun run dev
```

브라우저에서 http://127.0.0.1:5317/accel/ 을 엽니다.

```powershell
bun test ./accel
```

```powershell
bun x tsc -p accel --noEmit
```

```powershell
bun accel/tools/synth-batch.ts --list <data>/word/Word_List_session_1.csv --out <results>/synth/male
```

```powershell
python accel/tools/compare.py --data <data> --synth <results>/synth/male --out <results>/compare
```

```powershell
python accel/tools/axis_check.py --data <data> --synth <results>/synth/male --out <results>/compare/axis_check.png
```

```powershell
python accel/tools/word_viewer.py --smooth 0 --session 1 --trial 1
```

`bun test ./accel`와 `synth-batch.ts`는 wasm 빌드(`src/wasm/chimera.wasm`)가 있어야 합니다. 없으면 `bun run wasm`을 먼저 실행합니다.
