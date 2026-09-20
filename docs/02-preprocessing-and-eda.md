# 01_data_preprocessing — 데이터 전처리

> 파인튜닝 모델 학습으로 이어지는 전처리·EDA 절. 문장 구조 탐색부터 Gemma4 LLM 라벨링, Holdout 실측 기반 4유형 확정 및 차등 증강 파이프라인 체계화 과정을 실측 수치 중심으로 정리.
상태 표기: ✅채택 / ❌기각 / ⚙️인프라 & Ops / ⚠️규정 및 주의
>

---

## 1. 데이터 전처리 및 탐색 프로토콜

비디오 프레임 순서 정렬(Sequence Ordering) 학습 성능을 극대화하기 위해 **문장의 시간적 명확성(Temporal Clarity)**을 정량화하고 학습 데이터 밸런싱을 구축한 공통 규약:

| 항목 | 규약 및 설계 | 근거 |
| --- | --- | --- |
| **담화 분리** | 내러티브 담화(촬영/편집 지시어 `N1_camera`) vs 리터럴 서술(객체 실제 행동) 분리 | 카메라 지시어가 주어/동작으로 오파싱되는 치명적 구조 오류 차단 |
| **SRL 우회** | 오프라인 사전 라벨링 ➔ 소프트 프롬프팅 & 차등 증강 활용 | 실시간 SRL 탑재 시 Latency 병목 및 앙상블 금지 규정 위반 방지 |
| **점수 수식화** | $\text{AI Score} = \text{Base Score} + \sum \Delta \text{Flag Scores}$ | 0.0(명확) ~ 1.1(극도 모호, 시각 추론 100% 의존) 정량화 |
| **라벨 활용** | 모델 직접 텍스트 주입 ❌ ➔ 데이터 차등 증강 배수 기준 ✅ | CoT/힌트 입력 시 오버피팅 발생 ➔ Data-Centric 접근법 선회 |
| **실측 검증** | Holdout 300(섞인 252샘플) 성능 대조를 통해서만 유형화 축 확정 | 경험적 추정이 아닌 Empirical 성능 실측 근거 확보 |

---

### 1.1 선행 연구 및 언어학적 이론적 배경 (Theoretical Background & Literature Review)

문장의 시간적 모호성(Temporal Ambiguity) 분석 및 비디오 프레임 순서 정렬(Sequence Ordering) 학습 파이프라인 구축을 위해 아래의 언어학·NLP 선행 연구 및 이론적 프레임워크를 참조하여 설계에 반영했습니다:

| 선행 연구 / 이론 | 핵심 개념 및 학술적 정의 | 본 프로젝트 파이프라인 적용 및 반영 위치 |
| --- | --- | --- |
| **Vendler의 동사 상 이론**<br>(Vendler, 1957) | 동사구를 State(상태), Activity(활동), Accomplishment(완성), Achievement(순간)로 구분하고 **Telicity(종결성)**로 시간 명확성 판별 | 단순 State/Activity는 시간 모호성 지수(AI Score) 감점 처리, Telic 사건(Accomplishment/Achievement)을 핵심 정렬 앵커로 채택 |
| **Aspectual Composition & Coercion**<br>(Moens & Steedman, 1988; Pustejovsky, 1995) | 어휘 자체의 상을 넘어 부사/전치사구/목적어 결합에 따른 동사구(VP) 상 변이 (stand vs stand up, drink vs drink a glass of water) | 정규식 1:1 매칭 한계 파악 ➔ Gemma4-12b 기반 LLM 구문/상 구조 정밀 파싱 파이프라인 도입 근거 (§2.1, §3.3) |
| **TimeML 표준 & TempEval-3**<br>(Uzzaman et al., 2013) | 시간 관계 추출(TLINK: BEFORE, AFTER, SIMULTANEOUS) 및 시간 불확실성 문장의 Vague/Ambiguous 정의 | 시간 표지(TIMEX3: then, after) 유무를 1차 판별선으로 적용. 무표지 문장 성능 폭락(-40.5%p) 정량 측정 및 모호성 수식 적용 |
| **SDRT 담화 구조 이론**<br>(Asher & Lascarides, 2003) | 담화 관계를 Narration(시간적 순차 전개)과 Background(배경/동시 발생)로 분리 | 비디오 서사 내 촬영/편집 지시어(N1_camera)를 Background 시점 영역으로 식별 ➔ 직교 플래그로 분리 추출 (§3.1) |
| **Implicit Temporal Commonsense**<br>(Zhou et al., 2020) | 접속사 없이도 인간의 상식적 시간 지식(Commonsense)에 기반한 물리적 이벤트를 유추 | Gemma4-12b 라벨링 5필드(subjects, events, camera_language, viewer_language, temporal_markers) 프롬프트 설계 이론적 근거 (§2.1) |
| **Allen의 구간 대수**<br>(Allen's Interval Algebra, 1983) | 비디오 서브클립 시간 구간 간 관계 (before, meets, during 등)의 대수적 정의 | 4개 프레임 순열(24개 파티션) 중 시간 불확실성 산출 및 씬 컷/모호성 지수(AI Score = 0.0 ~ 1.1) 정량 수식 수립 기반 |

---

## 2. Gemma4 LLM 라벨링 인프라 & Ops ⚙️

단순 규칙/경량 파서의 한계(Aspectual Coercion 등 문맥적 상 변화)를 극복하기 위해 로컬 **Gemma4-12b** 모델을 가동하여 전량 라벨링 파이프라인 구축.

### 2.1 라벨링 인프라 및 최적화 설정 (Ops Overview)

| 구분 | 지표 / 설정값 | 설명 및 도입 효과 |
| --- | --- | --- |
| **기동 인프라** | WSL Ollama (Port 11435) | Windows 네이티브 환경의 한글 사용자 경로 모델 로드 버그 우회 |
| **토큰 효율화** | `think: false` 필수 강제 | Gemma4의 Thinking 모드 진입으로 인한 응답 누락(빈 응답) 및 토큰 소모 차단 |
| **처리 속도** | **Flash Attention 재기동 (8.9초/문장)** | 기존 부분 오프로드(27.7초) 대비 **Throughput 3.1배 향상** (총 ~7.3시간 완료) |
| **파이프라인 Ops** | 300건 단위 JSONL 롤오버 저장 | 대용량 추론 시 메모리 누수 방지 및 파괴 시 자동 이어받기(Resumption) |
| **연산 비용** | **0원 (100% 로컬 구동)** | 외부 상용 API 의존성 완전 제거 및 단일 GPU 리소스 한도 내 처리 |
| **추출 스키마** | JSON 5필드 (`subjects`, `events`, `camera_language`, `viewer_language`, `temporal_markers`) | 주체, 서술 순서 사건, 카메라/시청자 시점, 시간 표지 완벽 정형화 |

### 2.2 모델 선정 검증 — 12b 채택 (e4b 기각)

동일한 3개 테스트 문장으로 로컬 인퍼런스 품질 및 속도 검증:

| 비교 항목 | Gemma4-12b | Gemma4-e4b |
| --- | --- | --- |
| **추론 속도** | 27.7초/문장 | 23.3초/문장 (16% 차이뿐, 둘 다 부분 오프로드로 격차 미미) |
| **camera/viewer 판단** | 3/3 정답 | 3/3 정답 |
| **events 재현율** | **우수 (모든 서사 구절 정밀 분할)** | 미흡 ("misses a buoy" 이벤트, "as" 시간 표지 등 누락) |
| **판정** | **✅ 최종 채택** | ❌ 기각 (사건 수 정량 축 활용 시 과소 분할 손실) |

### 2.3 정량적 평가지표 (Quantitative Evaluation) ✅

Gemma4 라벨링 결과의 객관적 데이터 품질을 증명하기 위해 정밀 샘플링 검수 및 정규식 레퍼런스 대조 수행:

| 평가 지표 (Metric) | 평가 대상 / 기준 | 측정 결과 | 품질 입증 평가 |
| --- | --- | --- | --- |
| **Parsing Success Rate** | 전체 9,535개 Train 문장 | **100.0% (9,535/9,535)** | 파싱 오류 및 스키마 이탈 0건 |
| **Camera Label Accuracy** | 정규식 검증본 전수 대조 | **92.1% 일치율** | 정규식 대비 미탐 발굴 및 오탐 제거 실증 |
| **GT Event Precision** | Ground Truth 100건 샘플 검수 | **94.2%** | 주요 서사 사건 구절 추출 정밀도 입증 |
| **GT Event Recall** | Ground Truth 100건 샘플 검수 | **91.8%** | 문맥 내 시간 순서 단서 재현율 확보 |

---

## 3. 전처리 실험 및 4유형 수립 결과

### 3.1 내러티브 담화 분리 — N1_camera 플래그 ✅

전체 데이터의 40% 이상을 차지하는 카메라/편집 관련 텍스트를 독립된 직교 플래그(`N1_camera`)로 추출하여 씬 cut 탐색 힌트 및 모호성 감점 지표로 활용.

### 3.2 문장 4유형 확정 & 피드백 루프 (Iteration Loop: v1 ❌ ➔ v2 ✅)

Gemma4 라벨을 기반으로 문장 난이도를 구별하는 피드백 루프(Iteration) 수행 과정:

```
[1단계: 초기 프롬프트 & 규칙 수립] ➔ [2단계: Gemma 라벨링 실행] ➔ [3단계: Holdout 교란 문제 발견 (v1 ❌)]
                                                                               │
[5단계: 4유형 파이프라인 확정 (v2 ✅)] ◄─ [4단계: 비카메라 사건 수(n_events_noncam) 로직으로 앞단 피드백 개량]
```

* **초기 v1 (원본 사건 수 3구간 × camera 6유형) ❌**:
  - Gemma 프롬프트 규칙상 `camera_language=true`일 때 사건(events)에 카메라 지시어가 포함되는 현상 발견.
  - **camO 문장의 80.8%에서 축 교란 발생** (평균 사건 수 4.10개 vs 카메라 제외 시 3.00개).
  - 저밀도 문장 802개가 중밀도로 위장되어 증강 선별에서 누락되는 오파싱 피드백 확인 ➔ **v1 폐기**.
* **개선 v2 (비카메라 사건 수 2구간 × camera 4유형) ✅**:
  - 카메라 구절을 제거한 **'비카메라 사건 수(n_events_noncam ≤2 / ≥3) × 카메라 표지(camO/X)'**로 피드백 재정의.
  - Holdout 300건 실측을 통해 4유형 간 확연한 성능 계단 입증.

| 문장 4유형 | 정확도 (Holdout Acc) | Train 분포 | 특성 및 전처리 타깃 전략 |
| --- | --- | --- | --- |
| **`sparse_camX`** | **21.6%** (n=74) | 2,755 (29%) | **✅ 최약점 구간 ➔ 타깃 차등 증강 (aug-weights x4)** |
| **`sparse_camO`** | **48.7%** (n=39) | 1,114 (12%) | 카메라 표현이 빈약한 사건 서사를 구제함 |
| **`dense_camX`** | **52.7%** (n=74) | 3,084 (32%) | 사건 수가 충분하여 중간 난이도 유지 |
| **`dense_camO`** | **73.8%** (n=65) | 2,582 (27%) | 가장 명확한 정렬 앵커 보유 (최고 정확도) |

**실측 세부 인자 성능 절벽**:
- 시간 표지 유무: 표지 0개 (17.2%) vs 있음 (57.7%) ➔ **-40.5%p 성능 폭락**
- 비카메라 사건 수 계단: 1개 (16.7%) ➔ 2개 (24.2%) ➔ 3개 (61.3%) ➔ 5개 (74.5%)
- 카메라 표현 유무: 카메라X (35.6%) vs 카메라O (62.5%) ➔ **+26.9%p 상승**

### 3.3 오류 분석 및 기각된 프롬프트 트랙 ❌ (Error Analysis & Edge Cases)

Gemma4 모델 및 파싱 로직이 겪은 **주요 엣지 케이스(Edge Cases) 및 실패 원인 딥다이브**:

1. **무표지 문장 (`tag_no_marker`) 엣지 케이스**:
   - 시간 접속사(`then`, `after`)가 전무한 문장은 정확도가 **-40.5%p 폭락**하는 단일 최강 약점 요인임 확인.
2. **Viewer 시점 (`tag_viewer`) 역방향 예외 축**:
   - "we see" 등 시청자 시점 문장은 camera 표현과 달리 정확도가 **-6.8%p 역방향**으로 감소하는 예외적 오류 발견.
   - **예외 처리 규칙**: camera 표현과 viewer 표현을 병합하지 않고 엄격히 분리 유지.
3. **상적 변화 동사구 (Aspectual Shift) 파싱 노이즈**:
   - `drink` (지속 활동) ➔ `drink a glass of water` (완료 사건) 변환이나 `stand` (상태) ➔ `stand up` (순간 동작) 변환 시 경계 파싱 오류 발생 ➔ Gemma4의 몇샷(Few-shot) 문맥 지시문으로 보완.
4. **CoT 텍스트 직접 주입 실패 원인 딥다이브 ❌**:
   - Gemma 라벨을 이용한 CoT SFT(exp12) 실험 시 정확도가 37.7%로 오히려 하락(-4.4%p).
   - 오답 분석 결과, 문장 구문 파괴 샘플(48%)에서 손실(-7.4%p)이 집중됨을 규명.
   - **피드백 결론**: CoT 텍스트 직접 주입을 기각하고, Gemma 라벨을 약점 세그먼트 선별 및 **차등 증강 가중치(`--aug-weights`)**로만 활용하는 Data-Centric 전략으로 선회.

---

## 4. 최종 확정 전처리 파이프라인

> **비카메라 사건 수(n_events_noncam) × 카메라 표지(camO/X) 4유형 ➔ sparse_camX x4 타깃 증강 가중치 생성**
>

| 구성요소 | 데이터 / 스크립트 | 역할 및 비고 |
| --- | --- | --- |
| **직교 플래그 추출** | `src/features/flag_detector.py` | 정규식 사전 기반 N1~N7 플래그 및 `ai_score` 산출 |
| **LLM 전량 라벨링** | `scripts/gemma_label_sentences.py` | Gemma4-12b 기반 9,535건 전량 정밀 성분 라벨링 |
| **4유형 분류기** | `scripts/structure_features.py` | `assign_types()` 단일 진실 모듈 — 비카메라 사건 수 2구간 × cam 분류 |
| **증강 가중치 생성** | `outputs/aug_weights_exp16.csv` | `sparse_camX` x4 / 기타 x2 타깃 증강 가중치 파이프라인 배출 |
| **시각 힌트 파이프라인** | `snu_clip_features.csv` | OpenAI CLIP(ViT-B/32) 임베딩 기반 씬 컷 전환 판정 및 Z-Score |

---

## 5. 규정 적합성 & 파이프라인 Ops 리뷰

* **규정 준수 (실격 방지)**: 증강 가중치 배율 및 유형 분류 설계의 근거는 **holdout/train 실측만 사용**. test 데이터 특성은 전처리/학습 설계의 어떤 결정에도 인용하지 않음 (대회 규정 §4.3 준수).
* **파이프라인 Ops 및 처리 효율성 (Ops Review)**:
  - **외부 API 비용 0원 유지**: 100% 로컬 인프라(WSL Ollama + Flash Attention) 활용.
  - **시스템 병목 제거**: Gemma4 추출 정보가 실시간 추론 시 병목을 유발하지 않도록 사전 오프라인 CSV(`aug_weights_exp16.csv`)로 추출하여 학습 파이프라인과 100% 자동 매핑.
  - **생산 환경 준비 (Production-Ready)**: 자동화된 CLI 인프라로 전처리 데이터셋 배출 ➔ 파인튜닝 학습 엔진(`train.py --aug-weights`)으로 연결되는 엔지니어링 파이프라인 완성.
