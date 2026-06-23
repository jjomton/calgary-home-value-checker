# Calgary Home Value Checker

Calgary Current Year Property Assessments 데이터를 사용해 주택 감정평가액을 예측하고, 입력 호가가 상대적으로 저렴/적정/비쌈인지 판단하는 수업 과제용 ML 프로젝트입니다.

## 실행 순서

```powershell
.\.venv\Scripts\python.exe src/data/inspect_raw.py
.\.venv\Scripts\python.exe src/data/clean.py
.\.venv\Scripts\python.exe src/data/inspect_clean.py
.\.venv\Scripts\python.exe src/eda/eda.py
.\.venv\Scripts\python.exe src/models/train.py
streamlit run app.py
```

## 주요 산출물

- 제출 노트북: `Calgary_home_value_ml_project.ipynb`
- 정제 데이터: `data/processed/assessments_clean.parquet`
- 최종 모델: `models/final_model.joblib`
- 모델 성능표: `reports/model_performance.csv`
- EDA/평가 이미지: `reports/*.png`
- Streamlit 앱: `app.py`
- 최종 보고서: `reports/머신러닝 산출물_20260622(변영진).hwp`

## Streamlit Cloud 배포 메모

1. GitHub 저장소에 `app.py`, `requirements.txt`, `models/final_model.joblib`, `models/model_summary.joblib`, `data/processed/assessments_clean.parquet`을 포함합니다.
2. Streamlit Cloud에서 main file path를 `app.py`로 지정합니다.
3. 배포 후 URL과 화면 캡처를 최종 보고서에 추가합니다.
