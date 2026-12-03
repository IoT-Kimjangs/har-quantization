
# 패치 기반 Transformer HAR 모델의 양자화 재현 및 플랫폼 확장 실험 분석

> 사물인터넷 Project 2 · 분석 초안  
> 분석 대상: WISDM, PAMAP2 / macOS ARM64, Windows x86-64  
> 원논문: Khanday et al., *Edge efficient human activity recognition using a quantized patch based transformer*, *Scientific Reports* (2026). https://doi.org/10.1038/s41598-026-62744-4

## 1. 분석 목적과 비교 기준

본 실험의 목적은 패치 기반 Transformer를 사용한 인간 행동 인식(HAR) 모델의 양자화가 **정확도, 저장 크기, 추론 지연시간, 실행 메모리**에 미치는 영향을 검증하는 것이다. 원논문에서 보고한 TFLite 변환·양자화 결과를 확인하고, macOS(ARM64)와 Windows(x86-64)의 CPU 환경에서 같은 모델 계열을 측정하여 결과의 재현성과 플랫폼에 따른 경향을 비교하였다.

해석 과정에서는 (1) Keras 호출 방식의 차이, (2) Keras에서 TFLite FP32로 실행 경로가 달라지는 효과, (3) **같은 TFLite 런타임의 FP32를 기준으로 양자화한 효과**를 분리한다. 따라서 Keras 원본 대비 TFLite INT8의 전체 속도 차이를 양자화 자체의 효과로 간주하지 않는다.

## 2. 재현 실험 구성과 검증 범위

| 구분 | 확인된 조건 |
|---|---|
| 데이터셋 | WISDM(평가 윈도우 5,358개), PAMAP2(494개) |
| 실행 경로 | Keras direct, Keras predict, TFLite FP32·FP16·INT8 Dynamic·INT8 I/O + FP32 |
| 실행 환경 | macOS 26.6.2 / ARM64, Windows 11 / AMD64(x86-64) |
| 스레드 설정 | `default`, 명시적 `1` |
| 반복 측정 | 조합별 1,000회; 전체 2 데이터셋 × 2 환경 × 6 실행 경로 × 2 설정 = **48개 조합** |
| 주요 패키지 | TensorFlow 2.21.0, Keras 3.13.2, ai-edge-litert 2.3.0, NumPy 2.5.4 |
| 추론시간 지표 | `median_ms`(중앙값), `p95_ms`, `mean_ms` |

4개 벤치마크 `summary.csv`에서 계획한 48개 조합이 모두 기록되어 있고, `prediction_disagreements_with_prior_full_evaluation`은 모두 0으로 확인되었다. 다만 이 값은 이전 평가와 **예측이 일치했다는 뜻이지, 정답과 모두 일치한다는 뜻은 아니다.** 정확도는 별도 `metrics.json`을 기준으로 해석한다.

WISDM의 Mac·Windows 환경 기록은 동일한 테스트 입력 SHA-256을 가진다. 그러나 CPU 종류와 아키텍처가 다르므로 절대 지연시간의 차이를 운영체제만의 영향으로 해석하지 않는다.

**PAMAP2 추론시간 측정 입력은 두 플랫폼에서 다르게 선정되었다.** Mac은 평가 윈도우 494개의 고정 순열을 순환하며 1,000회 호출하여 고유 입력 494개를 사용했다. Windows는 동일한 494개 평가 윈도우에서 `seed=42`로 복원추출해 1,000회 호출하여 고유 입력 420개를 사용했다. 따라서 **입력 빈도와 순서가 달라 동일 입력 일정으로 통제한 플랫폼 비교가 아니다.** 이와 별개로 **분류 정확도는 두 환경 모두 494개 평가 윈도우 전체**를 기준으로 산출하였다. 근거는 Mac `summary.json`의 `unique_test_windows=494` 및 `accuracy_scope`, `scripts/benchmark_pamap2_macos.py`, `docs/pamap2-macos-results.md`, Windows 평가 스크립트·환경 명세·예측 기록이다. Windows 제출 산출물은 독립 재계산과 Mac 예측 대조를 통해 정합성을 검토했으나, 그 검토만으로 Windows 실행 과정을 직접 관찰했다고 주장하지 않는다.

## 3. 원논문 대비 분류 정확도

**표 1. 원논문과 공개 저장 모델 팀 평가의 정확도 비교(%)**

| 데이터셋 | TFLite 형태 | 원논문 | 팀 평가 | 차이(팀 − 원논문, %p) |
|---|---|---:|---:|---:|
| WISDM | FP32 | 96.771 | 96.771 | +0.000 |
| WISDM | FP16 | 96.752 | 96.753 | +0.001 |
| WISDM | INT8 Dynamic | 96.789 | 96.790 | +0.001 |
| WISDM | INT8 I/O + FP32 | 96.771 | 96.715 | −0.056 |
| PAMAP2 | FP32 | 98.480 | 97.368 | −1.112 |
| PAMAP2 | FP16 | 98.480 | 97.368 | −1.112 |
| PAMAP2 | INT8 Dynamic | 98.379 | 97.368 | −1.011 |
| PAMAP2 | INT8 I/O + FP32 | 97.974 | 97.571 | −0.403 |

원논문 수치는 논문 표 5·6을 기준으로 하고, 팀 평가는 공유된 양자화 `metrics.json`을 기준으로 소수 셋째 자리까지 표기하였다. **팀의 `INT8 I/O + FP32`는 입력·출력이 INT8이지만 일부 FP32 연산이 남아 있는 모델**을 뜻하며, 원논문의 형식명 `INT8 Full` 및 팀 파일 식별자 `int8_full`과 대응한다. 이는 완전 정수 연산 달성을 의미하지 않는다.

WISDM의 Mac·Windows 정확도 및 예측 결과 해시는 일치한다. PAMAP2의 Mac·Windows 결과에 기록된 정확도는 일치한다. Windows 제출 평가 스크립트·환경 명세·예측 CSV의 정합성은 재계산 및 Mac 예측과의 대조로 검토되었다. 다만 제출 기록 검토는 Windows 담당자의 실제 실행 과정을 직접 관찰한 것과는 구분한다.

WISDM은 원논문과 대체로 유사한 정확도를 보였다. 동일한 팀 FP32를 기준으로 하면 FP16 **−0.0187%p**, INT8 Dynamic **+0.0187%p**, INT8 I/O + FP32 **−0.0560%p**로, 모두 변화가 작다. PAMAP2에서는 FP16과 INT8 Dynamic의 정확도가 FP32와 동일한 97.3684%였으며, INT8 I/O + FP32 모델은 97.5709%로 **+0.2024%p**였다. 다만 평가 윈도우 494개에서 정답 1개에 해당하는 차이이므로, 양자화로 일반적 정확도가 개선됐다고 단정하기 어렵다.

PAMAP2 FP32의 원논문 대비 **−1.112%p** 차이는 추가 검토 대상이다. 전처리·데이터 분할·평가에 사용된 저장 모델과 논문 학습 설정이 일치하는지 확인하기 전에는 특정 원인을 확정할 수 없다. 이번 분석에 사용한 모델은 **원논문 저자가 공개한 저장 모델**이다. 양자화 평가 로그의 `training_executed: false`는 **해당 양자화·평가 단계에서 재학습하지 않았음**을 뜻하며 팀 전체의 모든 작업에 대한 진술은 아니다. 저자가 저장 모델을 학습할 때 사용한 정확한 scaler와 분할 인덱스는 확인되지 않아, 공개 코드의 전처리 과정을 재현했다는 사실과 저자의 원 학습 산출물이 완전히 동일하다는 주장은 구분한다.

![WISDM 정확도 변화](../results/figures/wisdm_accuracy_change.png)
![PAMAP2 정확도 변화](../results/figures/pamap2_accuracy_change.png)

## 4. 모델 저장 크기와 압축 효과

**표 2. 팀에서 확보한 TFLite 모델 파일 크기**

| 데이터셋 | 형태 | 파일 크기(bytes) | FP32 대비 감소율 |
|---|---|---:|---:|
| WISDM | FP32 | 303,276 | 기준 |
| WISDM | FP16 | 169,752 | 44.03% |
| WISDM | INT8 Dynamic | 113,880 | 62.45% |
| WISDM | INT8 I/O + FP32 | 120,520 | 60.26% |
| PAMAP2 | FP32 | 1,020,888 | 기준 |
| PAMAP2 | FP16 | 536,032 | 47.49% |
| PAMAP2 | INT8 Dynamic | 323,456 | 68.32% |
| PAMAP2 | INT8 I/O + FP32 | 334,520 | 67.23% |

파일 크기 감소율은 `(TFLite FP32 크기 − 양자화 모델 크기) / TFLite FP32 크기 × 100`으로 계산하였다. 두 데이터셋 모두 INT8 Dynamic이 가장 작은 저장 파일을 생성하였다. 이는 초소형 장치에서 모델을 저장하는 데 필요한 공간을 줄이는 데 유리할 가능성을 보여 준다. 다만 **모델 저장 크기와 실행 중 점유 메모리는 별개의 지표**이다.

원논문에 제시된 큰 압축 배율은 원본 Keras 파일과 TFLite 모델을 비교한 결과이며, 여기서 제시한 감소율은 동일한 TFLite 형식의 FP32를 기준으로 한 결과이다. 논문의 KB 표기와 본 실험의 원시 bytes 간 단위·직렬화 차이도 고려해야 한다.

**그림 1. WISDM 원논문 모델 파일 크기 재시각화(원논문 Table 7)** — 원논문 Table 7의 보고값(KB 표기). 위의 표 2에 제시한 **팀 실측 파일 크기(bytes)**와는 자료 출처 및 표시 단위가 다르다.

![WISDM 원논문 Table 7 파일 크기 재시각화](../results/figures/wisdm_model_size.png)

**그림 2. PAMAP2 원논문 모델 파일 크기 재시각화(원논문 Table 8)** — 원논문 Table 8의 보고값(KB 표기). 위의 표 2에 제시한 **팀 실측 파일 크기(bytes)**와 구별해 해석한다.

![PAMAP2 원논문 Table 8 파일 크기 재시각화](../results/figures/pamap2_model_size.png)

## 5. 추론 지연시간과 플랫폼별 경향

**표 3. 원논문 보고 지연시간과 팀 중앙 지연시간 비교(ms)**

| 데이터셋 | 형태 | 원논문 | Mac | Windows |
|---|---|---:|---:|---:|
| WISDM | FP32 | 0.22 | 0.04475 | 0.04880 |
| WISDM | FP16 | 0.21 | 0.04513 | 0.03990 |
| WISDM | INT8 Dynamic | 0.86 | 0.03088 | 0.03330 |
| WISDM | INT8 I/O + FP32 | 9.73 | 0.06929 | 0.19210 |
| PAMAP2 | FP32 | 0.33 | 0.25563 | 0.57945 |
| PAMAP2 | FP16 | 0.36 | 0.25604 | 0.15660 |
| PAMAP2 | INT8 Dynamic | 0.26 | 0.11929 | 0.11320 |
| PAMAP2 | INT8 I/O + FP32 | 2.40 | 0.26292 | 1.88920 |

팀 실험값은 `thread_mode=default`, `iterations=1000` 행의 **`median_ms`(중앙값)**이다. 반면 원논문 Table 7/8은 `Latency (ms)`로 보고하며, 해당 값이 중앙값이라는 명시적 근거는 확인되지 않았다. 따라서 두 열을 모두 중앙값으로 표현하지 않는다. 원논문과 팀 실험은 CPU·운영체제·측정 구현이 다르므로 **절대값을 직접 비교해 재현 성공 여부나 기기 우열을 판정하지 않는다.** 대신 동일 환경에서 FP32 대비 변화를 비교한다.

**표 4. INT8 Dynamic 적용 시 동일 설정의 TFLite FP32 대비 중앙 지연시간 감소율**

| 데이터셋 | Mac 기본 스레드 | Mac 1스레드 | Windows 기본 스레드 | Windows 1스레드 |
|---|---:|---:|---:|---:|
| WISDM | 31.0% | 31.4% | 31.8% | 19.1% |
| PAMAP2 | 53.3% | 53.6% | 80.5% | 24.5% |

표 4의 감소율은 **기본 스레드 설정에서 약 31.0~80.5%**, 연산 스레드 1개 설정까지 포함하면 **약 19.1~80.5%**로 나타났다. 두 설정을 포함한 8개 데이터셋·플랫폼·스레드 조합 모두에서 INT8 Dynamic은 같은 조건의 TFLite FP32보다 빠르게 측정되었다. 반면 INT8 I/O + FP32는 WISDM Mac에서 약 1.55배, Windows에서 약 3.94배, PAMAP2 Mac에서 약 1.03배, Windows에서 약 3.26배 느렸다. 특히 원논문 WISDM에서는 INT8 Dynamic이 FP32보다 느렸지만 팀 실험에서는 더 빨랐다. 이러한 순위 차이는 양자화의 속도 효과가 **실행 경로와 하드웨어 환경에 종속될 수 있음**을 보여 준다. 다만 특정 연산자나 CPU 기능이 차이의 직접 원인인지까지 입증한 것은 아니다.

또한 `keras_direct`와 `keras_predict`는 동일한 모델이라도 서로 다른 호출 오버헤드를 포함한다. Keras와 TFLite 간 큰 지연시간 차이를 모두 양자화 효과로 설명해서는 안 된다. **스레드 설정에 따른 효과 역전**도 관측되었다. Windows WISDM의 FP16은 기본 설정에서 FP32 대비 중앙 지연시간이 약 **18.2% 단축**되었지만, 연산 스레드 1개 설정에서는 약 **206.2% 증가**했다. 이 결과는 스레드 설정의 중요성을 보여 주며, 특정 CPU 기능이 직접 원인이라고 확정하지 않는다. 다만 이러한 FP16 스레드 역전 현상은 2026년 12월 2일 Windows 재측정에서는 재현되지 않았다. 재측정에서는 기본 스레드와 1스레드 설정 모두 FP16이 FP32보다 빠르게 측정되었다. 따라서 최초 측정에서 나타난 역전 현상을 일반적인 성능 특성으로 단정하기 어렵다. 자세한 결과는 docs/windows-cause-analysis-results.md를 참고한다.

**그림 3·4. 팀 플랫폼별 지연시간 비교** — 각 플랫폼의 벤치마크 기록을 기반으로 한 팀 측정값이며, 비교 시 스레드 설정을 확인해야 한다.

![WISDM 팀 Mac·Windows 지연시간 비교](../results/figures/wisdm_mac_vs_windows.png)
![PAMAP2 팀 Mac·Windows 지연시간 비교](../results/figures/pamap2_mac_vs_windows.png)

**그림 5·6. 원논문 보고 지연시간과 팀 측정값 비교** — 논문 부분은 Table 7/8의 `Latency (ms)`이고, 팀 부분은 기본 스레드 설정의 중앙값이다. 원논문의 통계량을 중앙값으로 단정하지 않는다.

![WISDM Paper vs Mac vs Windows 지연시간](../results/figures/wisdm_paper_vs_platforms.png)
![PAMAP2 Paper vs Mac vs Windows 지연시간](../results/figures/pamap2_paper_vs_platforms.png)

## 6. 실행 메모리와 측정상의 한계

**표 5. TFLite FP32 대비 프로세스 피크 메모리 변화(MiB)**

| 데이터셋·환경 | FP16 | INT8 Dynamic | INT8 I/O + FP32 |
|---|---:|---:|---:|
| WISDM · Mac | +0.250 | +0.031 | +0.016 |
| WISDM · Windows | +0.125 | −0.363 | −0.191 |
| PAMAP2 · Mac | −0.484 | −1.344 | −0.438 |
| PAMAP2 · Windows | −0.121 | −0.734 | −0.949 |

Mac은 `native_peak_rss_bytes`, Windows는 `peak_working_set_bytes`를 사용하였다. 두 지표의 정의가 완전히 같지 않으므로 서로 다른 OS의 절대 메모리 값을 동등한 기준으로 취급하지 않는다. 또한 변동 폭이 대체로 1MiB 안팎으로 작아 실행 상태·할당 방식·측정 변동성의 영향을 무시할 수 없다. 본 표는 각 플랫폼 **내부에서** FP32와 양자화 형태를 비교하기 위한 참고 결과다.

![WISDM 메모리 변화](../results/figures/wisdm_memory_change.png)
![PAMAP2 메모리 변화](../results/figures/pamap2_memory_change.png)

## 7. 해석상의 제약 및 추가 확인 사항

1. **완전 정수 연산 미달성.** WISDM과 PAMAP2의 INT8 I/O + FP32 모델은 입력·출력 dtype이 INT8이지만 `integer_only_achieved: false`로 기록되었고, `DEQUANTIZE → NEG → QUANTIZE` 구간 등 부동소수점 연산이 남아 있다. 이 사실만으로 지연시간 증가의 원인을 단정해서는 안 되며, 연산별 프로파일링이 필요하다.

2. **저장 모델 및 원 학습 산출물의 확인 범위.** 본 분석에는 저자가 공개한 학습 완료 Keras 저장 모델을 사용했고, 양자화·평가 단계에서 새로 학습하지 않았다. 공개 코드에 따른 전처리·분할·표준화 절차는 재계산했으나, **저자가 원 학습에서 사용한 scaler 및 정확한 분할 인덱스는 확보하지 못해** 원 저장 모델을 학습한 조건과 팀 재현 분할의 동일성은 확정할 수 없다.

3. **PAMAP2 측정 샘플의 확인된 차이.** Mac은 평가 윈도우 494개의 고정 순열을 순환해 1,000회(고유 494개), Windows는 `seed=42` 복원추출로 1,000회(고유 420개)를 측정했다. 타이밍 입력의 빈도·순서가 달라 동일 입력 일정의 플랫폼 통제 비교가 아니다. 두 환경의 전체 정확도 평가는 평가 윈도우 494개 전체를 사용했다. Windows의 제출된 평가 스크립트·환경 명세·예측 기록은 재계산 및 Mac 추론과의 대조로 정합성을 검토했으나, 그 자체가 실행 과정의 직접 관찰은 아니다.

4. **시스템 상태 통제 제한.** 백그라운드 프로세스, CPU 주파수, 발열 상태를 통제하지 않았고 Mac CPU 모델명은 환경 파일에 기록되지 않았다. 따라서 플랫폼 격차를 OS 하나의 영향으로 해석할 수 없다.

5. **TinyML 실기기 검증 부재.** 결과는 일반 CPU에서 얻은 값이다. MCU·스마트워치에서의 실제 RAM 제약, 배터리 소모, 전력 효율, 지속 추론 성능은 검증되지 않았다.

6. **팀 재현 분할의 중첩과 일반화 한계.** 팀의 공개 코드 재현 분할에서 WISDM은 학습·평가에 걸친 인접 중첩 구간 쌍이 **8,563개**이고, **36명 모두** 학습·평가 양쪽에 등장한다. PAMAP2는 파일을 연결해 윈도우를 생성하는 과정에서 **파일 경계를 가로지르는 구간 26개**가 있으며, 중첩 윈도우를 생성한 뒤 구간 단위로 무작위 분할해 피험자 독립 평가가 아니다. 따라서 본 정확도를 새로운 사용자에 대한 일반화 정확도로 해석해서는 안 된다. **다만 원논문 공개 저장 모델의 실제 학습 분할 인덱스는 확인되지 않았으므로**, 저자의 원 학습 데이터와 팀 재현 분할 사이에 어느 정도 중첩이 있었는지 또는 정확도가 얼마나 과대 추정됐는지는 확정할 수 없다.

## 8. 종합 결론

48개 조합의 벤치마크 기록을 분석한 결과, **INT8 Dynamic은 두 데이터셋에서 TFLite FP32 대비 파일 크기를 약 62~68% 축소하고, 기본 스레드 설정에서 중앙 추론시간을 약 31~81% 단축**하면서 평가 정확도를 거의 유지하였다. **두 스레드 설정을 모두 포함하면 감소율 범위는 약 19~81%**이다. 반면 **INT8 I/O + FP32** 모델은 비슷한 수준으로 파일을 축소했으나 기본 스레드 설정의 두 데이터셋·두 플랫폼 모두에서 추론시간이 증가했고, 일부 FP32 연산이 남아 완전한 정수 연산 모델은 아니었다. 따라서 양자화 효율은 정밀도 비트 수만으로 판단할 수 없으며, 정확도와 저장 크기뿐 아니라 실제 런타임, 하드웨어, 연산 지원, 메모리 사용을 함께 평가해야 한다.

본 실험은 원논문의 양자화 결과를 플랫폼별로 확장하여 **Keras 호출 경로와 TFLite 기준선의 차이**, **같은 TFLite 런타임 내부의 양자화 효과**, **플랫폼·스레드별 성능 경향**을 분리해 검토한 데 의의가 있다. **PAMAP2 타이밍 입력 샘플링 규칙의 플랫폼 차이와 팀 재현 분할의 시점·피험자 공유는 확인된 한계**다. 반면 PAMAP2의 원논문 대비 정확도 차이의 원인과 저자가 저장 모델을 학습할 때 사용한 scaler·정확한 분할 인덱스는 여전히 미확인이다. 실제 초소형 IoT 장치의 메모리·전력·지속 추론 성능은 별도 실기기 평가가 필요하다.

## 9. 근거 자료 및 확인 항목

- 원논문: https://doi.org/10.1038/s41598-026-62744-4 (주요 표 4~8)
- 프로젝트 연구 정리: `docs/papers/quantized-patch-transformer.md`
- 모델별 정확도: `results/2026-11-10-macos-wisdm-quantization/metrics.json`, `results/2026-11-10-macos-pamap2-models/metrics.json` 및 Windows 대응 파일
- 실행시간·메모리: `results/2026-11-10-*-benchmark*/summary.csv`
- 실행환경: `results/2026-11-10-*-benchmark*/environment.json`
- 시각화 생성 코드: `analysis/plot_paper_results.py`, `analysis/compare_platforms.py`, `analysis/plot_accuracy.py`

**확인된 샘플링·분할 근거:** Mac PAMAP2 `results/2026-11-10-macos-pamap2-benchmark/summary.json` 및 `scripts/benchmark_pamap2_macos.py`, `docs/pamap2-macos-results.md`; WISDM `docs/wisdm-preprocessing.md`, `results/data/wisdm-preprocessing-macos-arm64.json`; PAMAP2 `results/pamap2-preparation/summary.json`; 실행 조건별 `results/platform-integration-draft/effects.csv`와 각 벤치마크 `summary.csv`.

**추가 확인할 사항:** (a) 원 저자의 공개 저장 모델 원 학습 scaler 및 정확한 분할 인덱스, (b) PAMAP2 논문 정확도 차이의 원인, (c) 원논문 `Latency (ms)` 통계량의 정의, (d) 제출된 Windows 실행 기록의 실제 실행 과정에 대한 담당자 확인(필요 시).
