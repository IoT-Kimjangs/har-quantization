# 선택적 양자화로 원인 확인 (Mac·Windows · WISDM·PAMAP2)

[원인 분석](cause-analysis-macos.md)에서 INT8 모델은 LayerNormalization의 `SQUARED_DIFFERENCE`와 어텐션의 `BATCH_MATMUL`·`SOFTMAX`가 CPU 가속(XNNPACK) 밖에서 느리게 실행되는 것이 관찰됐습니다. 이번에는 **그 연산만 양자화하지 않고 float32로 남긴 INT8 모델**을 만들어, 정말 그 연산 때문에 느려졌는지 직접 확인했습니다.

## 방법

- 변환: 기존 INT8 실수 입출력 모델(`int8_float_io`)과 같은 설정·같은 보정 구간 300개. TensorFlow의 `QuantizationDebugger` 제외 연산 기능으로 지정 연산만 float32로 남겼습니다. ([변환 스크립트](../scripts/selective_quantize.py))
- 측정: [원인 분석 측정 스크립트](../scripts/benchmark_cause.py)에 추가 모델 옵션(`--extra-result`)을 더해 기존 모델과 함께 측정했습니다. 모델 8개 × 기본 가속 켬/끔 × 스레드 2 × 3회 반복 = 96회, 배치 1·워밍업 50·1,000회 호출. 반복 간 차이는 모든 조건에서 1% 이내였습니다.

| 모델 | float32로 남긴 연산 | 파일 (KiB) | 정확도 | FP32와 같은 답 |
| --- | --- | ---: | ---: | ---: |
| `sel_none` (대조군) | 없음 | 117.1 | 96.715% | 99.68% |
| `sel_sqdiff` | `SQUARED_DIFFERENCE` | 118.0 | 96.734% | 99.70% |
| `sel_outside` | `SQUARED_DIFFERENCE`·`BATCH_MATMUL`·`SOFTMAX` | 119.8 | 96.753% | 99.72% |

대조군은 기존 `int8_float_io`와 평가 5,358개 예측이 100% 같았습니다. 지정한 연산의 출력이 실제로 float32로 남은 것도 확인했습니다.

결과: [변환·평가](../results/2026-12-03-macos-wisdm-selective-quant/summary.json), [측정 요약](../results/2026-12-03-macos-wisdm-selective-cause/summary.csv)

## WISDM 결과 (기본 가속, 기본 스레드, 3회 반복 중앙값)

| 모델 | 중앙 지연시간 (ms) | FP32 대비 | 가속 구간 수 |
| --- | ---: | ---: | ---: |
| TFLite FP32 | 0.0449 | 1.00배 | 1 |
| 동적 INT8 | 0.0307 | 0.68배 | 1 |
| INT8 입출력 (기존) | 0.0693 | 1.54배 | 17 |
| INT8 실수 입출력 (기존) | 0.0615 | 1.37배 | 19 |
| `sel_none` (대조군) | 0.0615 | 1.37배 | 19 |
| **`sel_sqdiff`** | **0.0435** | **0.97배** | 15 |
| **`sel_outside`** | **0.0327** | **0.73배** | 10 |

스레드 1에서도 같은 값이었습니다(차이 1% 이내).

## 해석

- **`SQUARED_DIFFERENCE` 하나만 float32로 남기자 INT8 모델이 FP32보다 느린 현상이 사라졌습니다(1.37배 → 0.97배).** 나머지 계산은 모두 INT8 그대로입니다. Mac에서 INT8 모델이 느렸던 주된 원인이 LayerNormalization의 INT8 `SQUARED_DIFFERENCE`였다는 직접 증거입니다.
- 가속 밖에 있던 세 연산을 모두 float32로 남기면 0.73배로, 동적 INT8(0.68배)에 가까워졌습니다.
- 정확도는 오히려 조금 올랐습니다(정답 5,182 → 5,183·5,184개). 차이가 1~2개라 개선으로 해석하지는 않습니다. 파일 크기는 1~3 KiB만 늘었습니다.
- 기본 가속을 끈 조건에서는 세 모델 모두 FP32보다 1.3배 정도 느렸습니다. 연산을 float32로 남긴 효과는 **CPU 가속과 함께 쓸 때** 크게 나타났습니다. 가속을 끈 조건은 원인 확인용이며 권장 설정이 아닙니다.

## PAMAP2 결과

같은 스크립트(`--dataset pamap2`)로 같은 세 모델을 만들었습니다. PAMAP2는 실수 입출력 비교 모델이 없어서 대조군을 기존 INT8 입출력 모델(`int8_full`)과 비교했습니다. 측정은 모델 7개 × 가속 켬/끔 × 스레드 2 × 3회 = 84회이며, 반복 간 차이는 모든 조건에서 1% 이내였습니다.

| 모델 | 파일 (KiB) | 정확도 | 기존 INT8과 같은 답 |
| --- | ---: | ---: | ---: |
| `sel_none` (대조군) | 325.7 | 97.57% | 100% |
| `sel_sqdiff` | 327.2 | 97.57% | 100% |
| `sel_outside` | 329.9 | 97.57% | 100% |

세 모델 모두 평가 494개 중 482개를 맞혀 기존 INT8 입출력과 같았습니다(FP32는 481개).

| 모델 | 중앙 지연시간 (ms) | FP32 대비 | 가속 구간 수 |
| --- | ---: | ---: | ---: |
| TFLite FP32 | 0.2548 | 1.00배 | 1 |
| 동적 INT8 | 0.1183 | 0.46배 | 1 |
| INT8 입출력 (기존) | 0.2629 | 1.03배 | 23 |
| `sel_none` (대조군) | 0.2490 | 0.98배 | 25 |
| **`sel_sqdiff`** | **0.1674** | **0.66배** | 19 |
| **`sel_outside`** | **0.1183** | **0.46배** | 14 |

결과: [변환·평가](../results/2026-12-03-macos-pamap2-selective-quant/summary.json), [측정 요약](../results/2026-12-03-macos-pamap2-selective-cause/summary.csv)

- PAMAP2에서 INT8 모델은 FP32와 속도가 거의 같았습니다(1.03배). 동적 INT8이 0.46배로 두 배 넘게 빨랐던 것과 비교하면, **INT8로 얻을 수 있던 속도 이득이 사라진 상태**였습니다.
- `SQUARED_DIFFERENCE`만 float32로 남기자 0.66배, 세 연산을 모두 남기자 0.46배로 **동적 INT8과 같은 속도**가 됐습니다. 정확도와 예측은 그대로였습니다.
- 대조군(0.98배)과 기존 INT8 입출력(1.03배)의 차이는 입출력 변환 비용으로, 원인 분석에서 본 PAMAP2 차이의 전부였던 부분과 같습니다.
- WISDM과 같은 방향입니다. 두 데이터셋 모두 가속 밖에서 도는 INT8 연산이 INT8 모델의 속도를 깎고 있었고, 그 연산만 float32로 두면 INT8의 이득이 돌아왔습니다.

## Windows 결과

장은성이 같은 스크립트로 Windows(x86-64, 논리 CPU 8개)에서 측정했습니다(#35, #36). 모델은 11/10 Windows 실행 기록과 12/2 Windows `int8_float_io`를 기준으로 Windows에서 새로 변환했습니다.

| 데이터셋 | 모델 | 파일 (KiB) | 정확도 | 기존 INT8과 같은 답 |
| --- | --- | ---: | ---: | ---: |
| WISDM | `sel_none` / `sel_sqdiff` / `sel_outside` | 117.0 / 118.0 / 119.8 | 96.715 / 96.734 / 96.753% | 100 / 99.98 / 99.85% |
| PAMAP2 | `sel_none` / `sel_sqdiff` / `sel_outside` | 325.7 / 327.1 / 329.8 | 97.571% (셋 모두) | 100% (셋 모두) |

정확도와 파일 크기는 Mac과 같았습니다. WISDM의 비교 기준은 `int8_float_io`, PAMAP2는 `int8_full`입니다.

결과: [WISDM 변환·평가](../results/2026-12-03-windows-wisdm-selective-quant/summary.json), [WISDM 측정](../results/2026-12-03-windows-wisdm-selective-cause/summary.csv), [PAMAP2 변환·평가](../results/2026-12-04-windows-pamap2-selective-quant/summary.json), [PAMAP2 측정](../results/2026-12-04-windows-pamap2-selective-cause/summary.csv)

### 두 환경 비교 (기본 가속, 기본 스레드, 3회 반복 중앙값, 같은 환경 FP32 대비)

| 모델 | WISDM Mac | WISDM Windows | PAMAP2 Mac | PAMAP2 Windows |
| --- | ---: | ---: | ---: | ---: |
| 동적 INT8 | 0.68배 | 0.83배 | 0.46배 | 0.64배 |
| 기존 INT8 (WISDM `int8_float_io`, PAMAP2 `int8_full`) | 1.37배 | 3.01배 | 1.03배 | 3.08배 |
| `sel_none` (대조군) | 1.37배 | 3.57배 | 0.98배 | 2.90배 |
| **`sel_sqdiff`** | **0.97배** | **2.14배** | **0.66배** | **1.90배** |
| **`sel_outside`** | **0.73배** | **1.74배** | **0.46배** | **1.17배** |

Windows 중앙 지연시간(ms): WISDM FP32 0.0392, `int8_float_io` 0.1180, `sel_sqdiff` 0.0838, `sel_outside` 0.0681 / PAMAP2 FP32 0.5899, `int8_full` 1.8175, `sel_sqdiff` 1.1195, `sel_outside` 0.6874.

- **Windows에서도 같은 방향입니다.** `SQUARED_DIFFERENCE` 하나만 float32로 남겨도 FP32 대비 배율이 약 3배에서 2배 안팎으로, 세 연산을 모두 남기면 1.2~1.7배로 줄었습니다. 가속 밖 INT8 연산이 느려짐의 주된 원인이라는 결론이 두 환경에서 같습니다.
- **다만 Windows에서는 세 연산을 남겨도 FP32보다 느립니다.** Mac은 `sel_outside`가 FP32보다 빨라졌지만 Windows는 1.17~1.74배로 남았습니다. Windows에서는 이 세 연산 외의 INT8 연산이나 INT8↔float 변환도 시간을 더 쓰는 것으로 보입니다. 어떤 연산인지는 WSL2 연산별 측정(PR #32)과 함께 확인할 부분입니다.
- WISDM 대조군(3.57배)과 `int8_float_io`(3.01배)의 차이는 아래 반복 간 편차 범위 안이라 다른 모델로 보지 않습니다. 두 모델은 예측이 100% 같습니다.

### Windows 반복 간 편차

Mac은 반복 간 차이가 모든 조건에서 1% 이내였지만, Windows는 조건에 따라 최대 70% 났습니다. 실행 순서(`environment.json`의 `plan`)와 맞춰 보면 원인이 다릅니다.

- **PAMAP2:** 실행 순서상 처음 7회 중 5회만 나머지보다 약 3배 빨랐고, 이후 77회는 같은 조건끼리 거의 일정했습니다. 빨랐던 초반 값(FP32 약 0.155 ms)은 12/2 Windows 원인 분석의 FP32(0.159 ms)와 비슷하므로, **이번 PAMAP2 측정은 대부분 CPU가 평소보다 느린 상태(절전·발열 등)에서 진행된 것**으로 보입니다. 그래서 PAMAP2 Windows의 절대 지연시간은 12/2 결과와 비교하지 않습니다. 같은 상태에서 잰 모델 간 배율은 12/2와도 비슷했습니다(`int8_full` 12/2 2.98배, 이번 3.08배).
- **WISDM:** 한 번 호출이 0.04~0.17 ms로 짧아 ±30% 안팎의 무작위 편차가 있었습니다.
- 튄 값은 조건마다 3회 중 최대 1회라 중앙값으로 보고했습니다. Windows 수치는 경향 비교용으로 쓰고, 소수점 단위 차이는 해석하지 않습니다.

## 한계와 다음 단계

- 노트북 CPU 두 대(Mac Apple M1 Pro, Windows x86-64)의 결과입니다. Windows 측정은 CPU 상태를 통제하지 못해 반복 간 편차가 컸습니다.
- Windows에서 세 연산을 남긴 뒤에도 남는 느려짐의 원인은 확인하지 않았습니다.
- 출력은 float32 입출력 모델 기준입니다. INT8 입출력(정수 입력) 형태로 같은 실험을 하지 않았습니다.
- WISDM 결과 폴더의 `metrics.json`은 스크립트를 두 데이터셋 공용으로 바꾸기 전에 만들어, 비교 기준 키 이름이 `agreement_with_int8_float_io_percent`입니다. PAMAP2 결과는 `agreement_with_reference_int8_percent`와 `reference_int8_model`을 씁니다.

### 재현 명령

```bash
.venv/bin/python scripts/selective_quantize.py --dataset wisdm --output results/<날짜>-macos-wisdm-selective-quant
S=results/<날짜>-macos-wisdm-selective-quant
.venv/bin/python scripts/benchmark_cause.py --dataset wisdm --output results/<날짜>-macos-wisdm-selective-cause \
  --float-io-result results/2026-11-28-macos-wisdm-int8-float-io \
  --extra-result $S/sel_none --extra-result $S/sel_sqdiff --extra-result $S/sel_outside

.venv/bin/python scripts/selective_quantize.py --dataset pamap2 --output results/<날짜>-macos-pamap2-selective-quant
P=results/<날짜>-macos-pamap2-selective-quant
.venv/bin/python scripts/benchmark_cause.py --dataset pamap2 --output results/<날짜>-macos-pamap2-selective-cause \
  --extra-result $P/sel_none --extra-result $P/sel_sqdiff --extra-result $P/sel_outside
```

Windows는 `--quant-result`에 `results/2026-11-10-windows-*-quantization`, WISDM `--float-io-result`에 `results/2026-12-02-windows-wisdm-int8-float-io`를 넣습니다.
