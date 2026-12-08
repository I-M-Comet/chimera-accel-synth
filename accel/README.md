# accel: 무음발화(SSI) 가속도계 신호 합성

CHIMERA(원래 `chimera-vocal-synth`)에 이 프로젝트가 더한 것은 모두 이 폴더에 있습니다.
`accel/` 밖의 원래 코드는 고치지 않고 가져다 쓰기만 하므로, 원래 저장소를 업데이트해도 이 폴더와 겹치지 않습니다.

자세한 설명은 [docs/accel.md](docs/accel.md)에 있습니다.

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
│   ├── compare.py      실측 IMU와 합성 신호 비교
│   └── axis_check.py   보드 Y축 방향 검증
├── docs/accel.md       구현 설명과 실측 비교 결과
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

`bun test ./accel`와 `synth-batch.ts`는 wasm 빌드(`src/wasm/chimera.wasm`)가 있어야 합니다. 없으면 `bun run wasm`을 먼저 실행합니다.
