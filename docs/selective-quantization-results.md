# 선택적 양자화로 원인 확인 (WISDM · Mac)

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

## 결과 (기본 가속, 기본 스레드, 3회 반복 중앙값)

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

## 한계와 다음 단계

- Mac(Apple M1 Pro) 한 환경, WISDM 한 데이터셋 결과입니다. Windows와 PAMAP2에서 같은 효과가 나는지는 확인하지 않았습니다.
- 출력은 float32 입출력 모델 기준입니다. INT8 입출력(정수 입력) 형태로 같은 실험을 하지 않았습니다.
- 다음 단계: 같은 스크립트로 Windows에서 측정(가장 큰 차이 3.9배가 난 환경)하고, PAMAP2용으로 확장합니다.

### 재현 명령

```bash
.venv/bin/python scripts/selective_quantize.py --dataset wisdm --output results/<날짜>-macos-wisdm-selective-quant
S=results/<날짜>-macos-wisdm-selective-quant
.venv/bin/python scripts/benchmark_cause.py --dataset wisdm --output results/<날짜>-macos-wisdm-selective-cause \
  --float-io-result results/2026-11-28-macos-wisdm-int8-float-io \
  --extra-result $S/sel_none --extra-result $S/sel_sqdiff --extra-result $S/sel_outside
```
