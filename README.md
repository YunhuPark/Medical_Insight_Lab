# 🏥 의료 유튜브 공포 소구 분석
### Fear Appeal in Korean Medical YouTube: From Naive Correlation to Causal Inference

[![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Dashboard-Live-FF4B4B?logo=streamlit)](https://medicalinsightlab-n598heosmpwubhkfyhjksm.streamlit.app)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Videos](https://img.shields.io/badge/Videos-3%2C713-red)](src/)
[![Comments](https://img.shields.io/badge/Comments-19%2C232-orange)](src/)
[![Analyses](https://img.shields.io/badge/Analyses-12-purple)](src/analysis/)

---

## 🎯 한 줄 요약

> **"공포 키워드가 조회수를 올린다"는 직관은 틀렸다.**
> 단순 비교(0.78배)부터 나이 보정(0.56배), PSM(**약 0.65배**)까지 세 설계가 모두 같은 방향을 가리킨다.

---

## 📌 프로젝트 개요

한국 의료 유튜브에서 **공포·위험 키워드 포함 제목**이 조회수에 미치는 인과적 영향을 분석합니다.

- **데이터**: YouTube Data API로 수집한 3,713개 영상 / 1,220개 채널 / 37개 질환 카테고리
- **핵심 방법**: 단순 비교 → 영상 나이 보정 → PSM → 채널 고정효과 → DiD 자연실험
- **결론**: 공포 키워드는 조회수를 높이지 않으며, 단순 비교부터 PSM까지 일관되게 낮게 나타난다. 채널 내부 비교와 자연실험에서는 불확실.

---

## 🔑 핵심 발견

| 단계 | 분석 방법 | 공포 키워드 효과 | 해석 |
|------|----------|----------------|------|
| 1 | 단순 비교 (Mann-Whitney) | **0.78배** ✅ p=0.033 | 보정 전에도 이미 낮음 |
| 2 | 영상 나이 보정 (VPD) | **0.56배** ✅ p=1.6e-06 | 나이 편향 제거 시 효과가 더 뚜렷 |
| 3 | PSM 성향점수매칭 | **0.65배** ✅ p=0.036 [CI: 0.45–0.90] | 채널 규모 통제 후에도 감소 유지 (유의성은 구현에 민감, 아래 정정 참고) |
| 4 | 채널 고정효과 | +7% ❌ p=0.306 | 채널 내 효과 없음 |
| 5 | DiD (COVID × Fear) | +3.4% ❌ CI [-20.8%, +34.7%] | 팬데믹 조건부 효과도 불확실 |

> **2026-11-02 정정 (PSM).** 3행의 이전 표기(0.63배, p=0.019, CI 0.44–0.85)는 현재 데이터·코드로 재현되지 않았습니다.
> scikit-learn 환경에서 `src/analysis/psm_analysis.py`를 원본 그대로 다시 실행한 값은 **0.65배**(Wilcoxon p=0.036,
> Bootstrap 95% CI 0.45–0.90, 807쌍)이고, 로지스틱 회귀를 순수 numpy로 구현한 재실행에서는 0.71배(p=0.068, CI 0.50–0.93)였습니다.
> 방향(배율<1)은 일관되지만 유의성은 구현에 따라 달라집니다. 공변량 균형(SMD, 매칭 전→후)은 채널 규모 0.104→0.037,
> 영상 나이 0.229→0.013, 제목 길이 0.126→0.035, 제목 내 숫자 포함 0.037→0.106(기준 0.1을 소폭 초과)입니다.

대시보드의 PSM 카드·비교 그래프·요약은 이 정정의 [검증된 전체 데이터 스냅샷](src/analysis/psm_summary.json)을 공통으로 읽습니다. 사이드바 필터별 재분석 결과가 아니며, 새 분석을 출판할 때 이 산출물과 정정 설명을 함께 갱신해야 합니다.

> **2026-09-16 정정.** 위 1·2행은 v1 데이터셋(2,512개 영상) 수치가 v2 문서에 그대로
> 남아 있던 것입니다. `notebooks/generate_notebook.py`가 2.1배를 v1 기준으로 적고 있고,
> `generate_notebook_v2.py`는 이를 재계산 없이 5곳에 복사했습니다. 현재 shipped 데이터
> (`src/4_medical_full_dataset.csv`, 3,713개 영상)에 레포의 공포 키워드 목록과 기준일
> (2026-04-19)을 적용해 다시 계산한 값으로 교체했습니다. 이 방법은 대시보드의
> `공포 키워드 비율 25.6%`를 정확히 재현합니다. 3행 PSM은 `psm_analysis.py`가 현재
> CSV에서 계산하므로 원래부터 정확했습니다. `dashboard.py`(간판 차트),
> `notebooks/generate_notebook_v2.py`(및 그 출력물 `medical_youtube_final.ipynb`)의
> 동일한 v1 잔재도 함께 정리했습니다. `notebooks/generate_notebook.py`는 v1 데이터
> 기준으로는 내적 일관성이 있어 그대로 두었습니다.

**조절 변수 분석:**
- 🔴 **Medical Pro 채널**: 공포 키워드 → 조회수 **감소** (0.83배, p=0.017) — 전문가 채널 시청자는 신뢰성 기대
- ⚪ **General 채널**: 1.14배, p=0.558 — 효과 없음
- 📱 **Shorts 포맷**: 양방향 모두 비유의

> 💡 초기 +42.5% DiD 추정치는 pre-COVID 샘플 부족(73개)의 추정 불안정이었음. 606개 보완 후 +3.4%로 수렴.

---

## 📊 핵심 결과 시각화

### PSM 인과 추정 — 채널 규모 통제 후 역효과 확인
![PSM Analysis](results/v2_04_psm_analysis.png)

### 채널 유형 × 공포 키워드 상호작용
![Type × Fear Interaction](results/v2_11_type_fear_interaction.png)

### COVID-19 DiD 자연실험
![COVID DiD](results/v2_05_covid_experiment.png)

### 영상 나이 보정 (바이럴 속도)
![Velocity Analysis](results/v2_01_velocity_analysis.png)

---

## 📊 방법론 흐름

```
[1단계] 단순 비교  ──→  공포 키워드 0.78배 (유의, p=.033)
            ↓
[2단계] 나이 보정  ──→  VPD 기준 0.56배로 효과 더 뚜렷 (p<.001)
            ↓
[3단계] 인과 추정  ──→  PSM (채널 규모 통제): 약 0.65배 (p=.036)
                       고정효과 (채널 내부): +7% 비유의
            ↓
[4단계] 맥락 검증  ──→  DiD (pre-COVID 보완): +3.4% 비유의
            ↓
[5단계] 조절 변수  ──→  채널 유형이 효과 방향을 결정
            ↓
[결론]            ──→  단순 비교부터 PSM까지 일관된 음의 효과 — 단, 채널 내부·자연실험에서는 불확실
```

---

## 🗂️ 프로젝트 구조

```
Medical_Insight_Lab/
├── dashboard.py                        # 🖥️ Streamlit 인터랙티브 대시보드
├── collect_and_rebuild.py              # 🔄 전체 수집 + 분석 파이프라인
├── requirements.txt                    # 대시보드용 (경량)
├── requirements-full.txt               # 전체 분석 환경
│
├── notebooks/
│   ├── medical_youtube_final.ipynb           # 📓 최종 분석 노트북 (57 cells)
│   ├── medical_youtube_final_executed.ipynb  # 실행 결과 포함 (7.67 MB)
│   └── generate_notebook_v2.py
│
├── src/
│   ├── 4_medical_full_dataset.csv      # 메인 데이터셋 (3,713개 영상)
│   ├── enriched_base.csv               # 피처 엔지니어링 완료 버전
│   ├── comments.csv                    # 댓글 (19,232개 / 840개 영상)
│   ├── channel_stats.csv               # 채널 구독자 수 (1,220개 중 920개 채널)
│   ├── thumbnail_features.csv          # 썸네일 CV 피처
│   │
│   ├── enrichment/                     # YouTube API 수집 스크립트
│   │   ├── collect_all_subscribers.py
│   │   ├── collect_all_comments.py
│   │   └── collect_precovid_videos.py
│   │
│   └── analysis/                       # 12개 분석 스크립트
│       ├── velocity_analysis.py        # 바이럴 속도 (영상 나이 보정)
│       ├── posthoc_tests.py            # Dunn's Post-hoc (다중비교)
│       ├── fixed_effects.py            # 채널 고정효과 회귀
│       ├── psm_analysis.py             # 성향점수매칭 (인과 추정)
│       ├── covid_experiment.py         # COVID-19 DiD 자연실험
│       ├── anomaly_detection.py        # Isolation Forest 이상치
│       ├── subscriber_analysis.py      # 구독자 규모 분석
│       ├── thumbnail_cv.py             # 컴퓨터 비전 (OpenCV)
│       ├── comment_sentiment.py        # 댓글 감성 분석
│       ├── kobert_analysis.py          # KoBERT 임베딩 + 클러스터
│       ├── type_fear_interaction.py    # Type × Fear 상호작용
│       └── shorts_analysis.py          # Shorts vs 일반영상 분리
│
├── results/                            # 분석 결과 이미지 (12개)
└── thumbnails/                         # 썸네일 이미지 (2,372개)
```

---

## 🚀 실행 방법

### 1. 환경 설정

```bash
git clone https://github.com/YunhuPark/Medical_Insight_Lab.git
cd Medical_Insight_Lab

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

pip install -r requirements-full.txt
```

### 2. 대시보드 실행

```bash
pip install -r requirements.txt
streamlit run dashboard.py
# → http://localhost:8501
```

### 3. 분석 노트북

```bash
jupyter lab notebooks/medical_youtube_final.ipynb
```

### 4. 데이터 재수집 (YouTube API 키 필요)

```bash
# .env 파일에 YOUTUBE_API_KEY=your_key 설정
python collect_and_rebuild.py
```

---

## 대시보드 필터와 회귀 검증

사이드바 조건에 맞는 영상이 없거나 공포 키워드 포함·미포함 집단 중 한쪽만
남으면, 비교 차트와 검정을 실행하지 않고 필터 조정 안내를 표시합니다.
사이드바는 계속 사용할 수 있어 조건을 넓히면 분석 화면으로 돌아옵니다.
두 집단이 모두 있는 필터의 계산과 검증된 전체 데이터 PSM 스냅샷은 유지합니다.

```bash
pip install -r requirements.txt pytest
python scripts/test_pure_numpy_stats.py
python -m pytest scripts/test_dashboard_summary.py scripts/test_dashboard_filters.py -q
```

테스트는 저장소의 데이터와 Streamlit AppTest를 사용합니다. YouTube API 키,
새 데이터 수집이나 외부 모델은 필요하지 않습니다. CI에서도 같은 검사를 실행합니다.

## 📐 분석 방법론

### 통계 검정 (비모수)

| 분석 | 방법 | 목적 |
|------|------|------|
| 기초 비교 | Mann-Whitney U | 공포 키워드 효과 (H1) |
| 다중 비교 | Kruskal-Wallis + Dunn's Post-hoc | 37개 카테고리 쌍별 비교 |
| 인과 추정 | **PSM + Bootstrap CI** | 채널 규모 통제 후 순수 효과 |
| 패널 분석 | **채널 고정효과 (Within estimator)** | 채널 내 제목 효과 분리 |
| 자연실험 | **DiD (이중차분법)** | COVID-19 외생적 충격 활용 |
| 이상치 | Isolation Forest | 조회수 조작 의심 탐지 (3%) |

### 머신러닝

| 모델 | 목적 | 성능 |
|------|------|------|
| Random Forest (n=300, 5-Fold CV) | 조회수 예측 | R² ≈ 0.38 |
| SHAP TreeExplainer | 피처 기여도 해석 | 개별 예측 설명 |
| KoBERT (multilingual-e5-small) | 제목 의미 임베딩 | 9개 클러스터 (Silhouette=0.116) |

### 멀티모달

- **썸네일 CV** (OpenCV): 빨간색 비율, 밝기, 대비, 엣지 밀도, 텍스트 비율 → 모두 유의 (p<0.05)
- **댓글 감성**: 19,232개 댓글, 긍정/부정/공포 반응 분류
- **KoBERT 임베딩**: 2,512개 제목 벡터화 → PCA + K-Means 클러스터링

---

## 🛠 기술 스택

| 분류 | 라이브러리 |
|------|-----------|
| 데이터 처리 | `pandas` `numpy` |
| 통계 분석 | `scipy` `statsmodels` `scikit-posthocs` |
| 인과 추론 | PSM (`scikit-learn`) · 채널 고정효과 · DiD |
| 머신러닝 | `scikit-learn` · `shap` |
| 딥러닝/NLP | `transformers` · `torch` · `sentence-transformers` |
| 컴퓨터 비전 | `opencv-python` |
| 시각화 | `matplotlib` · `seaborn` · `plotly` |
| 대시보드 | `streamlit` |
| 데이터 수집 | YouTube Data API v3 · `google-api-python-client` |

---

## ⚠️ 연구 한계

| 한계 | 내용 | 대응 |
|------|------|------|
| 댓글 커버리지 | 840/2,512 영상 (33%) | 지속 수집 중 |
| 역인과 가능성 | 대형 채널이 공포 전략 강화 피드백 루프 | 채널 고정효과로 부분 통제 |
| Shorts 알고리즘 | 27%가 Shorts — 별도 추천 로직 미통제 | 포맷 분리 분석 수행 |
| PSM 외적 타당성 | Caliper 매칭 후 일부 처치군 제외 | ATT 해석 범위 제한 명시 |

---

## 📄 라이선스

MIT License — 학술·포트폴리오 목적 자유 사용 가능.
데이터는 YouTube ToS 범위 내에서 수집되었습니다.

---

*데이터 기준일: 2026-04-19 · Python 3.13 · YouTube Data API v3*
