# FGSM 후속 적대적 공격 기법 사례 분석

**[보고서 (PDF)](docs/보고서.pdf) · [발표자료 (PPTX)](docs/발표자료.pptx) · [FGSM 구현](experiment.py#L122-L123) · [BIM 구현](experiment.py#L126-L132)**

FGSM(Fast Gradient Sign Method)은 모델이 정답을 예측하기 어렵게 만드는 방향을 원본 사진에서 한 번 계산한다. BIM(Basic Iterative Method)은 사진을 조금씩 바꾸면서 그 방향을 매번 다시 계산한다. 본 연구에서는 두 기법을 직접 구현하고, 픽셀값의 변화 한도를 같게 했을 때 반복 계산이 오분류의 빈도와 피해 등급의 하락 폭에 미치는 영향 및 계산 비용을 비교하였다.

## 실험 대상

CrisisMMD는 자연재해 당시 소셜 미디어에 게시된 글과 사진을 수집한 데이터셋이다. 이 중 기반시설 피해가 ‘피해 거의 없음’, ‘경미’, ‘심각’으로 분류된 사진을 사용하였다. 같은 게시물이나 중복 사진이 서로 다른 분할에 들어가지 않도록 자료를 구성한 뒤, 학습 2,261장과 검증 508장으로 ResNet-18 분류기를 학습·선정하였다. 시험 사진 529장 중 실제 등급이 ‘심각’인 사진은 332장이었다. 두 기법의 영향을 비교할 때는 이 가운데 모델이 원본에서도 ‘심각’으로 맞힌 259장을 사용하였다. [데이터 출처](https://huggingface.co/datasets/QCRI/CrisisMMD) · [분할 검증 기록](results/audit.json)

## FGSM과 BIM의 비교 결과

각 RGB 채널값을 0~1로 환산한 뒤 변화 한도를 4/255로 고정하였다. 한 단계 하락은 ‘심각 → 경미’, 두 단계 하락은 ‘심각 → 피해 거의 없음’을 뜻한다. 무작위 노이즈는 모델의 예측을 이용하지 않고 같은 한도에서 사진을 바꾼 대조 조건이다.

| 입력 조건 | 한 단계 하락 | 두 단계 하락 | 전체 하락 / 259장 | 장당 처리 시간 |
|---|---:|---:|---:|---:|
| 무작위 노이즈 | 3장 | 2장 | 5장 (1.9%) | 0.117 ms |
| FGSM | 134장 | 101장 | 235장 (90.7%) | 0.389 ms |
| BIM (5회 반복) | 153장 | 106장 | 259장 (100.0%) | 1.403 ms |

FGSM에서 등급이 하락한 235장은 BIM에서도 모두 하락하였다. BIM에서만 추가로 하락한 사진은 24장이었고, 두 단계 하락한 사진 수의 차이는 5장이었다. 장당 처리 시간은 시험 사진 529장 전체를 같은 GPU(RTX 5070 Ti)에서 세 차례 재측정한 중앙값으로, BIM이 FGSM의 약 3.6배였다. 이 결과는 CrisisMMD와 해당 ResNet-18 모델에서 측정한 값이다. [사진별 예측](results/predictions.csv) · [등급별 집계](results/conditions.csv) · [처리 시간 측정값](comparison/timing_comparison.csv)

## 추가 분석

- **반복 횟수와 실행 환경.** 같은 모델 가중치로 반복 횟수를 바꾸거나 실행 장치를 바꾸었을 때 등급과 처리 시간이 어떻게 달라지는지 확인하였다. CPU에서는 판정 결과만 비교하였다. [BIM 검증 원본 ZIP](BIM_verification.zip) · [검증 노트북](BIM_verification/bim_settings_colab.ipynb) · [T4 측정값](BIM_verification/results_bim_settings_t4/conditions.csv) · [CPU 측정값](BIM_verification/results_bim_settings_cpu/conditions.csv)
- **개별 사진의 판정.** 허리케인 하비 당시의 박물관 침수 사진은 FGSM에서 ‘심각’을 유지하고 BIM에서 ‘경미’로 바뀐 사례다. 보고서 6~7절에서는 이 사진의 판정과 픽셀값 변화를 함께 살펴보았다. [판정 비교 그림](figures/02_실제사진_변경전후.png) · [픽셀 변화 비교 그림](figures/05_박물관_노이즈만_비교.png)
- **방어 학습.** FGSM 적대적 학습이 두 기법에 대한 모델의 반응을 어떻게 바꾸는지 평가하였다. 원본 시험 사진에서는 일반 학습보다 실제 심각 사진을 69장 더 찾아냈지만, 경미하거나 피해가 거의 없는 사진을 ‘심각’으로 판정한 오경보도 111장 늘었다. [모델별 평가 지표](comparison/metrics.csv) · [오경보 집계](comparison/clean_alerts.csv)

## 실험 재현

저장된 예측을 다시 집계하는 절차와 모델을 실행하는 절차는 [실험 실행 안내](실행안내.md)에 정리하였다. [통합 실험 ZIP](https://github.com/rhcp030418/CrisisMMD_FGSM_BIM/releases/download/v1.1.2/CrisisMMD-experiment.zip)에는 모델 가중치 3개, 코드, 사진별 예측, 보고서와 발표자료가 들어 있다. Colab 노트북에서는 저장된 등급 하락 건수를 다시 집계하고, 원본 시험 사진에 대한 세 모델의 예측을 다시 계산할 수 있다. [Colab에서 열기](https://colab.research.google.com/github/rhcp030418/CrisisMMD_FGSM_BIM/blob/main/notebooks/colab-validation.ipynb) · [노트북 파일](notebooks/colab-validation.ipynb) · [방어 학습 실행 안내](방어학습_실행안내.md)

## 참고문헌

- Goodfellow 외, *Explaining and Harnessing Adversarial Examples*. [FGSM 원 논문](https://arxiv.org/abs/1412.6572)
- Kurakin 외, *Adversarial Examples in the Physical World*. [BIM 원 논문](https://arxiv.org/abs/1607.02533)
- Alam 외, *CrisisMMD: Multimodal Twitter Datasets from Natural Disasters*. [CrisisMMD 원 논문](https://arxiv.org/abs/1805.00713) · [데이터 이용 조건](CrisisMMD_LICENSE.txt)
