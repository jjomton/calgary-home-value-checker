# Calgary Home Value Checker

Calgary 공공 주택 감정평가 데이터를 활용해 주택의 예상 감정평가액을 예측하고, 입력한 매물 호가가 상대적으로 저렴/적정/비쌈인지 판단하는 머신러닝 수업 과제 프로젝트입니다.

## Project Summary

- 데이터: City of Calgary Current Year Property Assessments
- 예측 대상: `assessed_value`(감정평가액)
- 최종 모델: Tuned Random Forest Regressor
- 주요 기능: 지도에서 위치 선택, 주택 특성/호가 입력, 예상 감정평가액 예측, 호가 적정성 분류
- 주의: 실제 매매가격이나 투자 판단이 아닌 감정평가액 기반 참고 지표입니다.

## Repository Contents

- `app.py`: Streamlit 지도 기반 예측 앱
- `requirements.txt`: 실행 및 배포 의존성
- `Calgary_Home_Value_ML_Project.ipynb`: 제출용 분석 노트북
- `docs/PRD.md`: 프로젝트 요구사항 문서
- `docs/index.html`: GitHub Pages 소개 페이지
- `reports/*.png`, `reports/*.csv`: EDA 및 모델 평가 산출물

대용량 파일은 GitHub에 포함하지 않습니다.

- `models/final_model.joblib`: Google Drive에서 앱 실행 시 다운로드
- `data/`: 로컬 분석용 데이터
- `.venv/`: 로컬 가상환경

## Local Demo

PowerShell에서 다음 명령으로 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

브라우저에서 아래 주소를 엽니다.

```text
http://localhost:8501
```

## App Workflow

1. 캘거리 지도에서 관심 위치를 클릭합니다.
2. 앱이 해당 위치의 위도/경도와 근처 데이터 기반 기본 속성을 설정합니다.
3. 호가, 토지 면적, 건축연도 등을 입력합니다.
4. `Check Listing` 버튼을 눌러 예상 감정평가액을 계산합니다.
5. 예측값과 호가를 비교해 저렴/적정/비쌈으로 분류합니다.

## Model Deployment Note

최종 모델 파일은 약 553MB로 GitHub에 직접 업로드하기 어렵습니다. 따라서 모델 파일은 Google Drive에 저장하고, Streamlit 앱 실행 시 `models/final_model.joblib`이 없으면 자동으로 다운로드하도록 구성했습니다.

## GitHub Pages

정적 프로젝트 소개 페이지는 GitHub Pages로 제공합니다.

```text
https://jjomton.github.io/calgary-home-value-checker/
```
