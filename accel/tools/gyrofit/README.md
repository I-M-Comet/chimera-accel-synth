# gyrofit: 실측 자이로·가속도로 센서 모델 맞추기

녹음의 자이로(채널 4, 5: X, Y; Z는 저장 안 됨)와 가속도계로 `src/sensors.ts`의 값을 맞추는 스크립트들입니다.
`LIP_TILT`(입술에 따른 회전·비틀림, `docs/accel.md` 13장)와, 사람 × 센서별 보드 방향·입술 계수(14장)가 여기서
나왔습니다.

**2026-12-11부터 가속도만 씁니다**(`docs/accel.md` 14.6). 자이로 Z가 저장되지 않았기 때문입니다. 자이로로 맞추거나
평가하는 스크립트(`fit_*.py`, `gyro_axes.py`, `orient_joint.py`, `gains.py`)는 13–14장의 기록을 재현하는 용도로만
남깁니다. α는 `orient.py`(가속도만)의 값을 씁니다.

경로는 `paths.py` 한 곳에서 정합니다. 기본값은 저장소 옆의 `../data/hybrid_accel_5ch_emg_6ch`와 `../results`이고,
환경 변수 `ACCEL_DATA`, `ACCEL_RESULTS`로 바꿀 수 있습니다. 캐시와 출력은 모두 `<results>/gyrofit/`에 씁니다.
발화 구간 임계값 `FRAC`(기본 0.2, 2026-12-22부터)도 여기서 정합니다. 실측 시간 맞춤은 `compare_lip_f0.2`
(`compare.py --frac 0.2 --kinds word`)에서 읽고, 합성 쪽 구간도 같은 값으로 잡습니다. `FRAC=0.3`이면 이전처럼
`compare_lip`입니다. 0.3으로 맞춘 결과는 `<results>/gyrofit_f0.3/`과 `<results>/synth_f0.3/`에 있습니다(`docs/accel.md` 14.8 끝).

## 순서

앞 단계의 출력을 뒤 단계가 읽습니다. 저장소 루트에서 실행합니다.

**1. 캐시 만들기**

| 스크립트 | 하는 일 | 쓰는 것 |
|---|---|---|
| `meas.py` | 단어 시행마다 가속도·자이로, 말한 구간, 자이로 포화 여부 | `meas.npz` |
| `artic-dump.ts` | 엔진의 17개 조음값을 단어마다 250 Hz로(합성 `.kin.f32`와 같은 시계) | `artic/` |
| `geom.ts` | 조음값에서 입술 윤곽 기하(접선, 현, 입꼬리 변위) | `artic/*.geom.f32` |
| `prep.py` | 실측 자이로 각도와, 실측 시계로 옮긴 회귀변수·투영(`compare/trials.csv`의 시간 맞춤) | `prep.npz` |

```powershell
python accel/tools/gyrofit/meas.py
```

```powershell
bun accel/tools/gyrofit/artic-dump.ts --list ../data/hybrid_accel_5ch_emg_6ch/word/Word_List_session_1.csv --out ../results/gyrofit/artic
```

```powershell
bun accel/tools/gyrofit/geom.ts ../results/gyrofit/artic
```

```powershell
python accel/tools/gyrofit/prep.py
```

**2. `LIP_TILT` 맞추기 (13장)**

`windows.py`가 `prep.npz`를 대역 통과(환경 변수 `LO`, `HI`, Hz)하고 구간 ± 0.4 s로 잘라 둡니다. 아래 스크립트들이
이것을 가져다 씁니다.

| 스크립트 | 하는 일 |
|---|---|
| `fit_candidates.py` | 후보 회귀변수(턱 각도, 윤곽 접선·현, 조음값) 비교, 피험자 하나 빼기(LOSO) R² |
| `fit_axes.py` | 자이로 축마다 조음값 회귀(투영 없이) |
| `fit_terms.py` | 회전(머리 z)과 비틀림(보드 X)을 함께 |
| `fit_lip_tilt.py` | 남긴 항만으로 다시 맞춘 최종 계수 = `LIP_TILT` (`LO=0.3 HI=2`) |

**3. 합성과 비교 (13.5–13.6)**

| 스크립트 | 하는 일 |
|---|---|
| `lip_scale.py M OUT [compare 옵션]` | `lipTilt` = M인 비교(두 합성 결과에서 선형으로 만듦) |
| `lip_before_after.py TRIALS.csv [BASE.csv]` | 기준(`compare/trials.csv` 또는 BASE)과 새 실행의 r, r − null, RMS 비 |
| `lip_scale_table.py` | M = 0–3 표 |
| `lip_figure.py OUT.png SUBJ:SESSION:NUMBER …` | 전후 그림 |
| `s3_twist_off.py none\|s3twist0` | S3 비틀림을 끈 진단 |

**4. 사람 × 센서 (14장)**

| 스크립트 | 하는 일 | 쓰는 것 |
|---|---|---|
| `rest_gravity.py` | 보드마다 정지 중력의 세션 간 변화(머리 자세, 턱 위치, 보드 이동 구분) | `rest_gravity.csv`, `rest_gravity_by_session.png` |
| `gyro_axes.py` | 자이로 채널 4, 5가 가속도계의 어느 축인지(부호 포함) | |
| `channels.py` | 채널 3–5가 각도인지 각속도인지 다른 것인지(가속도와 대조) | `channels.csv` |
| `channels_t.py` | 채널 3을 MPU-9250 온도로(°C), 읽기 오류 표본 | |
| `prep_orient.py` | 현재 모델(`synth/male_lip`, `compare_lip/trials.csv`)의 시행별 합: 어떤 α든 바로 점수 매길 수 있게 | `prep_orient.npz` |
| `orient_core.py` | α 격자, α만큼 돌린 가속도·자이로 r (아래 셋이 가져다 씀) | |
| `orient.py` | 가속도만으로 α(중력 둘레 회전), 세션 1–5로 맞추고 6–7로 평가 | `orient.csv` |
| `orient_joint.py` | 가속도만, 자이로만, 둘 다로 맞춘 α 비교 | `orient_joint.csv` |
| `orient_shared.py` | 센서마다 모두 같은 α 대 사람마다 다른 α | `orient_shared.csv` |
| `gains.py` | 입술 계수: 지금 값, 공용, 사람별, 공용 쪽으로 당긴 사람별(릿지), 자이로 R² (세션 6–7) | `gains.csv`, `gains_r2.csv`, `gains_train.json` |
| `lip_parts.py` | `LIP_TILT` 항마다의 회전·비틀림 몫(엔진 다시 안 돌림). 직접 실행하면 엔진의 `male_lip − male`과 대조 | |
| `prep_person.py` | `prep_orient.py`의 가속도 합을 사람별·공용 입술 계수로 다시 | `prep_person.npz` |
| `score_person.py` | 세션 6–7 가속도: 지금, +α, +α·공용, +α·사람별, 사람별 | `score_person.csv` |

```powershell
python accel/tools/gyrofit/prep_orient.py
```

```powershell
python accel/tools/gyrofit/orient_joint.py
```

```powershell
python accel/tools/gyrofit/gains.py
```

**5. 센서마다 보이는 조음값 (14.7, 가속도만)**

| 스크립트 | 하는 일 | 쓰는 것 |
|---|---|---|
| `prep_artic.py` | 단어 시행마다 가속도(한 표본짜리 튐 제거)와 엔진의 17개 조음값을 실측 시계로. `RATES=0.8,…`면 단어마다 고른 느린 속도의 조음값으로(`paths.py`, accel.md 14.8) | `prep_artic.npz` (`RATES`: `prep_artic_rates.npz`) |
| `artic_accel.py` | 센서마다 세 축의 기울기 대역(`LO`, `HI`, 기본 0.3–2 Hz)을 조음값으로 회귀: 제안, 지금 모델, 고른 입력, 12개 모두, 모두 같은 계수, 하나씩 더하고 빼기. 세션 1–5로 맞추고 6–7로 평가(`TEST=6`: 새 단어만, `TEST=7`: 본 단어만) | `artic_accel_<대역>.csv`, `artic_accel_terms_<대역>.csv` |

```powershell
python accel/tools/gyrofit/prep_artic.py
```

```powershell
python accel/tools/gyrofit/artic_accel.py
```

**6. 12개 조음값 기울기를 모델에 (14.8, 가속도만)**

| 스크립트 | 하는 일 | 쓰는 것 |
|---|---|---|
| `fit_tilt12.py` | 지금 모델(`synth/male_lip`) 위에 더하는 보드 기울기(머리 앞뒤축 x, 좌우축 z 둘레)를 12개 조음값으로, 다섯 명 공용으로 맞춤(0.3–2 Hz, 세션 1–5). 세션 6(새 단어), 7(본 단어)에서 지금 모델, 공용, 새 사람, 사람별, null, α 넣은 것과 비교. 사람별 계수(그 사람의 세션 1–5만)도 같은 형식으로 저장하고, 웹 화면용으로 다섯 명을 한 파일에도 씀. `SYNTH=male_tilt`면 그 합성을 검사만 함. `RATES=0.8,…`면 느린 속도 합성(`synth/male_lip_rate<r>`, `compare_lip_rates`)으로 맞춰 비교만 함 | `src/articTilt.generated.json`, `src/articTiltPeople.generated.json`, `fit_tilt12.csv`, `articTilt_<사람>.json` (`RATES`: `fit_tilt12_rates.csv`만) |
| `tilt_person.py` | 단어 시행마다 이전 모델(`male_lip`), 공용 보정(`male_tilt`), 본인 보정(`male_tilt_<사람>`, `synth-batch.ts --tilt-table`)을 실측 기울기 대역과 비교(센서마다 R²). 사람마다 R² 그림, 계수 그림, 예시 시행 그림. `--view`: 한 사람의 시행을 센서 5 × 축 3으로 넘겨 보는 창(`--save`면 PNG) | `tilt_person.csv`, `tilt_person_summary.csv`, `figs_person/*.png` |
| `tilt_example.py [--sensor S1] [--session 6] [--subject LTG --number 1]` | 한 센서·세션의 시행마다 실측 기울기 대역의 R²: 보정 전(`male_lip`), 맞춤이 예측한 것, 보정 후(`male_tilt`). `--subject`, `--number`를 주면 그 시행의 곡선(실측, 남은 몫, 예측, 각도, 조음값, 1°당 축 변화)을 JSON으로 | `tilt_example_<센서>_s<세션>.csv`, `tilt_example_<사람>_s<세션>_<번호>_<센서>.json` |
| `fit_shift12.py` | 기울기 표(공용, 사람별) 위에 더하는 센서 위치 이동(병진)을 12개 조음값으로(머리 x, y, z; 센서당 12 × 3), 공용·새 사람·본인으로 맞춤. 0.3–2 Hz와 0.3–20 Hz 두 대역에서 맞추고, 세 대역(0.3–2, 2–20, 0.3–20 Hz)의 세션 6, 7 R²로 비교. 더 단순한 비교로 엔진의 위치 이동을 머리 축마다 배율로 줄이거나 늘린 것, 아예 뺀 것. 0.3–20 Hz 맞춤에서 공용 배율과 사람별 병진 계수(본인 기울기 위) 표를 씀 | `src/shiftScale.generated.json`, `src/articShiftPeople.generated.json`, `articShift_<사람>.json`, `fit_shift12.csv`, `fit_shift12_info.csv`(릿지, 이동 크기, 배율) |
| `score_shift.py` | 그 표로 다시 합성한 것(`synth/male_tilt_scale`, `synth/male_tilt_<사람>_shift`, 곡선 기울기 `synth/male_curve_<사람>`, 필터 기울기 `synth/male_filter_<사람>`)을 세션 6, 7 단어 시행에서 `male_lip`, `male_tilt`, `male_tilt_<사람>`과 함께 세 대역 R²로 채점하고, `fit_shift12.py`(곡선: `fit_shift_spline.py`, 필터: `fit_filter.py`)의 선형 예측과 나란히 보임 | `score_shift.csv` |
| `score_frac.py` | 임계값 0.3(`compare_lip`, `synth_f0.3/`)과 0.2(`compare_lip_f0.2`, `synth/`)의 맞춤을 같은 창(두 발화 구간을 합친 것 ± 0.4 s)에서 세 대역 R²로 채점 | `score_frac.csv` |
| `fit_tilt_spline.py` | 1층 KAN 시험: `fit_tilt12.py`의 기울기를 조음값마다의 곡선(자연 3차 스플라인, `spline_basis.py`)으로 바꿔 같은 잔차·릿지·채점으로 비교(직선, 매듭 5개, 7개, 발화 구간 열 env를 더한 것; 공용·본인·null). 처음 실행에 잔차를 저장 | `fit_tilt_spline.csv`, `fit_tilt_spline_phi.npz`, `tilt_resid.npz` |
| `fit_shift_spline.py` | 1층 KAN 시험: 본인 기울기(0.3–2 Hz)와 본인 병진(0.3–20 Hz, 기울기 고정)을 각각 직선 또는 곡선으로, 네 조합과 null을 세 대역 R²로 비교. 같은 네 조합을 0.3–20 Hz에서 함께 맞춘 것(`joint`)도. 곡선은 원래 조음값에 씌운 뒤 합성처럼 평활. 처음 실행에 합성 신호를 저장. 함께 맞춘 곡선 기울기 + 직선 병진에서 합성용 표를 씀 | `fit_shift_spline.csv`, `fit_shift_spline_coef.npz`, `model_readings.npz`, `articCurve_<사람>.json`, `src/articCurvePeople.generated.json` |
| `spline_basis.py` | 세 시험이 쓰는 조음값별 곡선 특징(매듭, 크기 맞춤, 곡선 값) | - |
| `fit_context.py` | 층을 쌓기 전 두 시험: `fit_shift_spline.py`의 함께 맞춘 곡선 기울기 + 직선 병진에 조음값 쌍의 곱(기울기, 66개: 2층 KAN이 만들 수 있는 상호작용의 2차 근사)이나 조음값의 앞뒤 60, 150 ms 값(시간 문맥, 기울기·병진·둘 다)을 더해 같은 방식으로 비교. `fit_shift_spline.py`의 합성 신호 저장본을 읽음 | `fit_context.csv` |
| `fit_temporal.py` | 기울기를 조음값 시퀀스에 건 시간 축 필터로: 곡선 기울기 + 조음값마다의 직선 필터(±60, ±150 ms, 또는 ±400 ms까지), 곡선에 건 필터(시간 축 KAN), 쌍의 곱과 함께 것을 같은 방식으로 비교. 곡선 기울기 전체를 −300 … +300 ms 옮겨 보는 방향 시험과 지연마다의 몫도. 병진은 직선. `fit_shift_spline.py`의 합성 신호 저장본을 읽음 | `fit_temporal.csv`, `fit_temporal_tau.csv`, `fit_temporal_lag.csv` |
| `fit_kernel.py` | 기울기 필터의 길이 비교: 곡선 기울기 + 직선 필터의 가장 긴 지연을 0–400 ms(실측 시간)와 0–160 ms(합성 시간, 늘임 배율로 늘임)로 바꿔 가며, 발화 구간 열(env)을 더한 것과 함께 같은 방식으로 비교. 칸마다 교차검증이 고르는 길이와, 필터의 짝수(앞뒤 같은 계수)·홀수(반대 계수) 몫도. `fit_shift_spline.py`의 합성 신호 저장본을 읽음 | `fit_kernel.csv`, `fit_kernel_parity.csv` |
| `fit_highpass.py` | 기울기 필터를 두 숫자로 줄이는 시험: φ(a) − α · LP_σ(φ(a)), LP는 합성 시간의 가우시안(대칭) 또는 지수 평활(과거만), α와 σ를 칸마다 또는 모두에게 하나로 골라 같은 방식으로 비교. φ와 LP(φ)에 계수를 따로 준 것(상한)도. `fit_shift_spline.py`의 합성 신호 저장본을 읽음 | `fit_highpass.csv` |
| `fit_filter.py` | 합성기에 넣을 기울기 필터: 곡선 기울기 + 합성 시간 직선 필터(없음, ±80, ±160 ms) + 직선 병진을 0.3–20 Hz에서 함께 맞추고, 조음값 12개와 13개(엔진의 17개에서 velum, epilarynx, ventricular를 뺀 것; dorsum은 늘 0이라 빠짐, 곧 12개 + lateral)로 같은 방식으로 비교. `WRITE`(기본 `13 synth80`)의 표를 씀. `fit_shift_spline.py`의 합성 신호 저장본을 읽음 | `fit_filter.csv`, `articFilter_<사람>.json`, `src/articFilterPeople.generated.json` |
| `fit_kan2.py` | 2층 KAN 시험: 필터 기울기 모델의 곡선 부분 [13 → 2]를 2층 [13 → H → 2](H = 4, 8; 바깥 함수는 직선 + 가우시안 8개)로 바꾸고, 시행마다의 평활·대역통과를 고정 행렬로 넣어 Adam으로 학습. 1층 해에서 시작해 세션 5로 멈출 스텝을 고르고, 같은 학습의 1층(대조)과 닫힌 해 1층과 세 대역 R²로 비교. `PEOPLE=<사람>`(사람마다 `_<사람>` 파일), `MERGE=1`(합침), `STEPS`, `THREADS` | `fit_kan2.csv`, `fit_kan2_steps.csv`, `fit_kan2.log` |
| `shift_vs_engine.py` | 사람별 병진 계수가 엔진의 움직임을 얼마나 되돌리는지: 사람 × 센서 × 머리 축마다 엔진의 움직임과 추가 이동의 기울기·상관, 남는 움직임의 비 (단어 600개의 합성 경로) | `shift_vs_engine.csv` |
| `shift_figures.py [--person SMC] [--sensor S4] [--word W]` | 설명 자료(`docs/accel_explainer.pptx` 6부)의 그림 두 장: 한 단어에서 센서 자리의 이동(엔진, + 개인 병진, 추가 이동만)과 세 축 0.3–20 Hz 신호(실측, 본인 기울기, + 개인 병진) | `figs_shift/paths.png`, `example.png`, `example.json` |
| `tilt_figures.py [JSON]` | 그 JSON으로 설명 자료(`docs/accel_explainer.pptx` 5부)의 그림 다섯 장 | `figs_tilt/*.png` |

```powershell
python accel/tools/gyrofit/fit_tilt12.py
```

```powershell
python accel/tools/gyrofit/fit_shift12.py
```

병진 보정으로 합성하고 채점하기 (공용 배율 한 번, 사람마다 본인 기울기 + 본인 병진, 단어 목록 1–7):

```powershell
bun accel/tools/synth-batch.ts --list <data>/word/Word_List_session_1.csv … --list <data>/word/Word_List_session_7.csv --shift-scale 1 --out <results>/synth/male_tilt_scale
```

```powershell
foreach ($p in "HHJ","JJH","LJSA","LTG","SMC") { bun accel/tools/synth-batch.ts --list <data>/word/Word_List_session_1.csv … --list <data>/word/Word_List_session_7.csv --tilt-table <results>/gyrofit/articTilt_$p.json --shift-table <results>/gyrofit/articShift_$p.json --out <results>/synth/male_tilt_${p}_shift }
```

곡선 기울기(1층 KAN, 함께 맞춘 병진)로 합성하기 (사람마다, `fit_shift_spline.py`를 먼저; 필터 기울기는
`fit_filter.py`, `articFilter_$p.json`, `male_filter_$p`로 같은 순서):

```powershell
python accel/tools/gyrofit/fit_shift_spline.py
```

```powershell
foreach ($p in "HHJ","JJH","LJSA","LTG","SMC") { bun accel/tools/synth-batch.ts --list <data>/word/Word_List_session_1.csv … --list <data>/word/Word_List_session_7.csv --curve-table <results>/gyrofit/articCurve_$p.json --out <results>/synth/male_curve_$p }
```

```powershell
python accel/tools/gyrofit/score_shift.py
```

사람별 보정을 합성하고 비교하기 (사람마다 한 번, 단어 목록 1–7):

```powershell
foreach ($p in "HHJ","JJH","LJSA","LTG","SMC") { bun accel/tools/synth-batch.ts --list <data>/word/Word_List_session_1.csv … --list <data>/word/Word_List_session_7.csv --tilt-table <results>/gyrofit/articTilt_$p.json --out <results>/synth/male_tilt_$p }
```

```powershell
python accel/tools/gyrofit/tilt_person.py
```

```powershell
python accel/tools/gyrofit/tilt_person.py --view --subject LTG --session 6 --number 1
```

```powershell
python accel/tools/gyrofit/tilt_example.py --sensor S1 --session 6 --subject LTG --number 1
```

```powershell
python accel/tools/gyrofit/tilt_figures.py
```
