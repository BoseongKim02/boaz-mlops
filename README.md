<div align="center">

<img src="./assets/boaz-mlops-banner.svg" width="100%" alt="boaz-mlops · Fraud detection MLOps pipeline">

<br>

![](https://img.shields.io/badge/Python_3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![](https://img.shields.io/badge/LightGBM-8A2BE2?style=flat-square)
![](https://img.shields.io/badge/MLflow-0194E2?style=flat-square&logo=mlflow&logoColor=white)
![](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)
![](https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)
[![CI](https://github.com/BoseongKim02/boaz-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/BoseongKim02/boaz-mlops/actions/workflows/ci.yml)

</div>

<br>

## 📌 Overview

대출 계좌 개설 신청 중 **사기 신청을 탐지하는 모델**을, 노트북 한 번 돌리고 끝나는 실험이 아니라 **학습 → 등록 → 서빙 → 기록**이 같은 규칙으로 반복되는 파이프라인으로 만든 프로젝트입니다.

- **데이터**: [Bank Account Fraud (BAF) Dataset](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) — NeurIPS 2022, Feedzai · `Base.csv`
- **목표**: 정상 신청을 5%만 잘못 막는 선(FPR 5%)에서 사기를 최대한 많이 잡기
- **맥락**: BOAZ 데이터 엔지니어링 멘토멘티 스터디 (베이스라인은 LightGBM 기본값, `random_state=42`로 스터디 공통 규약 통일)

<br>

## 🏗️ Architecture

```mermaid
flowchart LR
    A[(Base.csv)] --> B[preprocess.py<br/>결측 처리 · 범주형]
    B --> C[(base.parquet)]
    C --> D[train.py<br/>LightGBM]
    D --> E[evaluate.py<br/>TPR@FPR5% · AUPRC]
    D --> F[(MLflow Registry<br/>fraud-detector@champion)]
    E -. threshold .-> F
    F --> G[FastAPI<br/>POST /predict]
    G --> H[(predictions.jsonl)]

    style A fill:#111A2E,stroke:#94A3B8,color:#E6EDF7
    style B fill:#111A2E,stroke:#22D3EE,color:#E6EDF7
    style C fill:#111A2E,stroke:#94A3B8,color:#E6EDF7
    style D fill:#111A2E,stroke:#A78BFA,color:#E6EDF7
    style E fill:#111A2E,stroke:#FACC15,color:#E6EDF7
    style F fill:#111A2E,stroke:#A78BFA,color:#E6EDF7
    style G fill:#111A2E,stroke:#F472B6,color:#E6EDF7
    style H fill:#111A2E,stroke:#4ADE80,color:#E6EDF7
```

<br>

## 💡 Design Decisions

> 무엇을 했는지보다 **왜 그렇게 했는지**를 기록했습니다.

### 1. 랜덤 분할 대신 시간 분할
| 구간 | month | 용도 |
|:--|:--:|:--|
| Train | 0 – 5 | 학습 |
| Valid | 6 | 평가 · 임계값 결정 |
| Test | 7 | **봉인** (최종 확인 전까지 사용 금지) |

사기 수법은 시간에 따라 바뀝니다. 랜덤으로 섞으면 미래 데이터로 과거를 맞히는 셈이 되어 점수가 실제보다 좋게 나옵니다. 운영과 같은 조건, 즉 **과거로 학습하고 미래를 예측**하도록 나눴습니다.

### 2. Accuracy 대신 TPR@FPR 5% · AUPRC
사기 비율이 매우 낮아서, 전부 "정상"이라고 찍어도 Accuracy는 높게 나옵니다. 그래서 **정상 고객 오탐을 5%로 묶었을 때 사기를 몇 % 잡는가(TPR@FPR 5%)** 를 주 지표로, 불균형에 강한 AUPRC를 보조 지표로 썼습니다. 이때 정해진 **임계값도 MLflow metric으로 함께 기록**합니다.

### 3. 임계값과 카테고리를 모델과 한 몸으로
서빙 코드에는 임계값 상수가 없습니다. `champion` 모델을 만든 run에서 **임계값과 범주형 카테고리 순서(`categories.json`)를 같이 꺼내 씁니다.**

- 모델만 바뀌고 임계값은 옛날 것을 쓰는 사고를 막습니다.
- API 입력은 문자열인데 LightGBM은 학습 때의 카테고리 순서로 범주를 해석합니다. 순서를 아티팩트로 박제하고 서빙에서 그대로 복원해 **train-serving skew**를 막았습니다.

### 4. Registry alias로 모델 교체
서빙은 항상 `models:/fraud-detector@champion`을 읽습니다. 새 모델이 나오면 **alias만 옮기면 되고 서빙 코드는 그대로**입니다.

### 5. 모든 판정에 영수증 남기기
`/predict`가 판정할 때마다 `predictions.jsonl`에 한 줄씩 남깁니다 (아래 값은 형식 예시).

```json
{"application_id": "valid-794", "score": 0.031, "decision": "PASS",
 "model_version": "fraud-detector:3", "threshold": 0.047, "scored_at": "2026-...Z"}
```

어떤 모델 버전과 어떤 임계값으로 판단했는지 남아 있어서, 이후 **드리프트 모니터링과 재학습의 근거 데이터**가 됩니다.

### 6. 데이터 없이 도는 통합 테스트
테스트는 실제 데이터 대신 **가짜 모델을 임시 레지스트리에 올리고**, `요청 → 판정 → 로그 1줄`까지 끝까지 흐르는지 확인합니다. 데이터가 없는 GitHub Actions에서도 매 push마다 돌아갑니다.

<br>

## 🧹 Preprocessing

| 처리 | 대상 컬럼 | 이유 |
|:--|:--|:--|
| `-1 → NaN` | `prev_address_months_count`, `bank_months_count`, `current_address_months_count`, `session_length_in_minutes`, `device_distinct_emails_8w` | 데이터셋에서 -1이 결측을 뜻함 |
| `< 0 → NaN` | `intended_balcon_amount` | 음수 전체가 결측 |
| 유지 | `credit_risk_score`, `velocity_6h` | 음수가 정상값 |
| 삭제 | `device_fraud_count` | 값이 전부 0 → 정보 없음 |
| `category` 변환 | `payment_type`, `employment_status`, `housing_status`, `source`, `device_os` | LightGBM 네이티브 범주형 처리 |

<br>

## 🚀 Quick Start

**0. 데이터 준비** — Kaggle에서 받은 `Base.csv`를 `data/raw/Base.csv`에 둡니다.

```bash
pip install -r requirements.txt
```

**1. 전처리 → 학습** (MLflow 기록 + `champion` alias 등록)

```bash
python src/preprocess.py
python src/train.py
```

Docker로 학습을 재현할 수도 있습니다.

```bash
docker build -t boaz-mlops .
docker run --rm -v "$(pwd):/app" boaz-mlops
```

**2. 서빙**

```bash
uvicorn serving.app:app --port 8000
```

```bash
curl localhost:8000/health
# {"status":"ok","model_version":"fraud-detector:1","threshold":...}

python scripts/send_sample.py   # 검증 구간(month 6)에서 3건 전송
```

**3. 실험 확인 · 테스트**

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
pytest tests/ -v
```

<br>

## 🔌 API

`POST /predict`

```json
// request
{ "application_id": "app-001",
  "features": { "income": 0.5, "credit_risk_score": 120, "device_os": "linux", "...": "..." } }

// response
{ "application_id": "app-001", "score": 0.031, "decision": "PASS", "model_version": "fraud-detector:1" }
```

- 학습 때와 같은 컬럼 순서로 재정렬하고, 빠진 컬럼은 결측으로 처리합니다.
- `score ≥ threshold`이면 `ALERT`, 아니면 `PASS`입니다.

<br>

## 📁 Structure

```
boaz-mlops
├── src/
│   ├── preprocess.py       # 결측 처리 · 범주형 변환 · 시간 분할
│   ├── train.py            # LightGBM 학습 · MLflow 기록 · champion 등록
│   └── evaluate.py         # TPR@FPR 5% · AUPRC · 임계값
├── serving/
│   ├── app.py              # FastAPI /health · /predict
│   ├── model_loader.py     # champion → 모델 · 임계값 · 카테고리 로드
│   └── prediction_log.py   # 판정 1건 = jsonl 1줄
├── scripts/send_sample.py  # 검증 구간 샘플 전송
├── tests/                  # 가짜 모델 기반 통합 테스트
├── Dockerfile
└── .github/workflows/ci.yml
```

<br>

## 🗺️ Roadmap

- [x] 전처리 · 학습 · 평가 스크립트 분리, MLflow 기록
- [x] Docker 학습 재현
- [x] Model Registry + FastAPI 서빙 + GitHub Actions CI
- [ ] 예측 로그 기반 드리프트 감지
- [ ] 드리프트 발생 시 재학습 → champion 교체 루프

<br>

<div align="center">
<sub>Made by <a href="https://github.com/BoseongKim02">BoseongKim02</a> · BOAZ Data Engineering</sub>
</div>
