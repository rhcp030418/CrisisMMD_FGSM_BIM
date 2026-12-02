BIM 검증
구현 및 검증: 강연경

test_bim.py             BIM 단위 테스트. 저장소 루트에서 python BIM_verification/test_bim.py . 로 실행한다.
bim_settings.py         반복 횟수와 1회 변화량에 따른 결과를 비교한 코드. experiment.py와 같은 경로에 두고 사용한다.
bim_settings_colab.ipynb  같은 비교를 수행한 Google Colab 노트북.
bim_steps_rate_time.png   Colab T4에서 측정한 반복 횟수별 등급 하락률과 장당 처리 시간.

results_bim_settings_t4/    Colab T4에서 측정한 12개 조건의 판정과 처리 시간.
results_bim_settings_cpu/   Linux CPU에서 확인한 같은 12개 조건의 판정. CPU 처리 시간은 측정하지 않았다.
results_t4_rerun/          동일한 모델 가중치로 Colab T4에서 다시 평가한 FGSM·BIM 결과.

하락률은 원본에서 ‘심각’을 맞힌 259장, 장당 처리 시간은 시험 사진 529장 기준이다. 처리 시간은 같은 장비에서 측정한 조건끼리 비교한다.
