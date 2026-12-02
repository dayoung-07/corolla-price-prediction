# 도요타 코롤라 중고차 가격 예측

2004년 네덜란드에서 판매 중이던 중고 코롤라의 유로화 표시 가격을 예측하는 과제의 모델 학습 단계입니다.

## VS Code에서 실행

Python 3.11 이상으로 가상 환경을 선택한 뒤, 이 폴더를 열고 VS Code 터미널에서 실행합니다.

```powershell
python -m pip install -r requirements.txt
python train.py
```

기본 실행은 아래 공개 CSV를 내려받아 사용합니다. 이미 받은 파일을 쓰려면 `python train.py --data ToyotaCorolla.csv.gz`처럼 실행합니다. 콘솔에 모델별 점수가 출력되고, 전처리와 선택된 모델이 `model.joblib`에 함께 저장됩니다.

## 실험 설계

- 입력은 관측 당시 차량 연식(개월), 주행거리(km), 마력, 자동변속기 여부, 연료 유형입니다.
- 목표 변수는 판매 제시가 `Price`이며 단위는 유로입니다.
- 사용 열 기준으로 결측 행과 중복 행을 처리한 뒤 80:20으로 학습·테스트 데이터를 나눕니다.
- 네 모델을 학습 데이터의 동일한 5겹 교차검증으로 비교합니다. 그레이디언트 부스팅은 트리 깊이와 트리 개수의 6개 조합을 탐색합니다.
- 학습 데이터의 교차검증 R²로 모델을 선택하고 별도 테스트 데이터에서 R²와 MAE를 계산합니다.

## Copilot으로 검토할 작업

VS Code의 GitHub Education 계정 Copilot에 `train.py`를 열고, “이 코드가 테스트 데이터를 모델 선택에 사용하지 않는지 확인하고, 전처리와 회귀 모델이 joblib에 함께 저장되는 이유를 설명해줘”라고 요청해보세요. 답변을 바탕으로 실제로 수행한 확인과 수정 내용을 기록하면 보고서에 활용할 수 있습니다.

## 데이터 출처

- [교재 데이터 설명](https://gedeck.r-universe.dev/mlba/doc/manual.html)
- [공개 CSV 다운로드](https://gedeck.github.io/DS-6030/datasets/homework/ToyotaCorolla.csv.gz)
