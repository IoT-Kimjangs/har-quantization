# Windows 원인 분석 결과

PR [#28](https://github.com/IoT-Kimjangs/har-quantization/pull/28)의 Windows 실행 요청에 따라 WISDM과 PAMAP2를 같은 측정 스크립트로 실행했습니다. 측정은 이 PC의 Windows 환경에서 2026-12-02에 수행했습니다. 배경 앱과 CPU 주파수는 통제하지 않았으므로 절대 시간은 이 실행 환경의 관측값으로 해석합니다.

## 실행 조건

| 항목 | 값 |
| --- | --- |
| OS / 아키텍처 | Windows 11, AMD64 |
| Python | 3.12.10 |
| LiteRT | `ai-edge-litert` 2.3.0 |
| TensorFlow (모델 변환) | 2.21.0 |
| NumPy | 2.5.4 |
| 논리 CPU | 8 |
| 측정 | 배치 1, 워밍업 50회, 측정 1,000회, 독립 프로세스 3회 반복 |

WISDM은 5개 모델 × 기본 delegate 켬/끔 × 스레드 1개/기본 설정 × 3회로 60개 조건을 실행했습니다. PAMAP2는 4개 모델로 같은 조건의 48개 조합을 실행했습니다. PAMAP2는 기존 Mac 원인 분석과 같은 평가 구간 494개를 순환해 사용하므로, 복원추출로 실행한 기존 Windows 벤치마크와 직접 섞어 비교하지 않습니다.

WISDM의 float32 입출력 INT8 모델은 기존 Windows INT8 전체 정수 모델과 같은 설정·보정용 학습 구간 300개로 변환했습니다. 다시 변환한 전체 정수 모델의 SHA-256이 기존 파일과 일치했고, 새 모델은 평가 5,358개에서 전체 정수 모델과 예측이 100% 일치했습니다. 모델은 117.95 KiB입니다.

## 기본 delegate, 스레드 1개

각 값은 세 반복의 중앙값이며, 시간은 ms입니다.

| 데이터셋 | 모델 | 입력 변환 | `set_tensor` + `invoke` | 출력 복원 | 전체 | delegate 구간 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| WISDM | FP32 | 0.0001 | 0.0350 | 0.0010 | 0.0364 | 1 |
| WISDM | FP16 | 0.0001 | 0.0337 | 0.0010 | 0.0348 | 2 |
| WISDM | 동적 INT8 | 0.0001 | 0.0309 | 0.0012 | 0.0321 | 1 |
| WISDM | INT8 입출력 | 0.0081 | 0.1133 | 0.0048 | 0.1263 | 17 |
| WISDM | INT8 내부 연산, float32 입출력 | 0.0001 | 0.1032 | 0.0011 | 0.1045 | 19 |
| PAMAP2 | FP32 | 0.0001 | 0.1398 | 0.0014 | 0.1412 | 1 |
| PAMAP2 | FP16 | 0.0001 | 0.1477 | 0.0014 | 0.1492 | 2 |
| PAMAP2 | 동적 INT8 | 0.0001 | 0.0976 | 0.0011 | 0.0987 | 1 |
| PAMAP2 | INT8 입출력 | 0.0137 | 0.4611 | 0.0053 | 0.4808 | 23 |

이 PC에서 INT8 입출력 전체 시간은 FP32보다 WISDM 약 3.47배, PAMAP2 약 3.41배 길었습니다. WISDM에서 입력·출력 변환을 제외한 새 모델도 FP32보다 약 2.87배 느렸고, PAMAP2에서도 모델 실행 구간이 FP32보다 약 3.30배 길었습니다. 따라서 이 측정에서는 Python 입출력 변환만으로 느린 현상을 설명할 수 없고, INT8 모델 내부 실행의 차이가 더 큰 부분을 차지합니다. 두 데이터셋에서 INT8 모델의 delegate 구간 수가 FP32보다 많았다는 점도 함께 관측됐습니다. 이 수치만으로 특정 연산 하나가 Windows 지연의 원인이라고 단정하지는 않습니다.

## 기본 delegate 비활성 진단

기본 delegate를 끈 스레드 1개 조건에서 WISDM FP32 전체 중앙값은 0.1414 ms, INT8 입출력은 4.6722 ms였습니다. PAMAP2는 각각 0.7916 ms와 35.6567 ms였습니다. 이 조건은 원인 확인용이며 권장 실행 설정이 아닙니다. 기본 delegate를 사용한 모든 조건에서는 원시 평가 예측과 1,000회 측정 예측이 일치했습니다. delegate 비활성 WISDM INT8 두 변형에서는 각 조건에서 측정 표본 중 9개 예측이 기존 평가 예측과 달랐습니다. PAMAP2는 모든 조건에서 차이가 없었습니다.

## 원시 기록과 재현

- [WISDM 요약](../results/2026-12-02-windows-wisdm-cause/summary.csv), [반복별 결과](../results/2026-12-02-windows-wisdm-cause/runs.csv), [환경·실행 계획](../results/2026-12-02-windows-wisdm-cause/environment.json)
- [PAMAP2 요약](../results/2026-12-02-windows-pamap2-cause/summary.csv), [반복별 결과](../results/2026-12-02-windows-pamap2-cause/runs.csv), [환경·실행 계획](../results/2026-12-02-windows-pamap2-cause/environment.json)
- 원시 반복 CSV와 실행별 JSON은 각 결과 폴더에 포함했습니다. 실행 로그(`.log`)는 저장소의 무시 규칙에 따라 로컬에만 보관했습니다. WISDM 변환 결과와 평가 기록은 [모델 정보](../results/2026-12-02-windows-wisdm-int8-float-io/metrics.json)와 [예측](../results/2026-12-02-windows-wisdm-int8-float-io/predictions.csv)에 있습니다.

PR #28의 측정 코드로 다시 실행할 때는 저장소 루트에서 다음 명령을 사용합니다.

```powershell
.venv\Scripts\python.exe scripts/quantize_wisdm_int8_float_io.py --output results/2026-12-02-windows-wisdm-int8-float-io --quant-result results/2026-11-10-windows-wisdm-quantization
.venv\Scripts\python.exe scripts/benchmark_cause.py --dataset wisdm --output results/2026-12-02-windows-wisdm-cause --quant-result results/2026-11-10-windows-wisdm-quantization --float-io-result results/2026-12-02-windows-wisdm-int8-float-io
.venv\Scripts\python.exe scripts/benchmark_cause.py --dataset pamap2 --output results/2026-12-02-windows-pamap2-cause --quant-result results/2026-11-10-windows-pamap2-quantization
```
