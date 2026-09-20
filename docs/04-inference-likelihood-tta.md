# 로컬 최종 후보 스펙 — exp17 + 우도 K4

> 로컬(RTX 5060 8GB)에서 만든 최종 제출 후보의 완전한 재현 스펙.
> = 검증된 최고 어댑터(exp17) + 추론 레버(우도 K4, holdout +4.76%p).
> Kaggle 8B가 실패할 경우의 **안전 폴백**이자, 규정상 완전히 깨끗한 구성.
>
> ℹ️ 이 문서는 대회 기간 중 작성된 작업 스펙을 정리한 것이다.
> **최종 리더보드 결과는 0.85365.**

---

## 요약

| 항목 | 값 |
|---|---|
| **베이스 모델** | Qwen3-VL-4B-Instruct (4bit QLoRA) |
| **어댑터** | exp17_4b_reorder_sparseaug |
| **최종 리더보드** | 0.85365 |
| **추론** | 우도 K=4 순열 TTA |
| **holdout (추론기법 적용)** | 52.38% → **57.14%** (+4.76%p) |
| **규정** | 단일 모델(Qwen+LoRA), 외부 주입 없음 → 완전 안전 |

---

## 1. 학습 스펙 (exp17 어댑터)

`outputs/runs/exp17_4b_reorder_sparseaug/run_config.json` 실측:

```yaml
model:        Qwen3-VL-4B-Instruct
load_4bit:    true              # QLoRA nf4
prompt:       v5_reorder        # 문장 후치 구조
aug_mult:     2
aug_weights:  aug_weights_exp16.csv   # sparse_camX ×4 / 나머지 ×2 (타깃 증강)
lr:           1e-4
lora_r:       16
lora_alpha:   32
lora_targets: q_proj,k_proj,v_proj,o_proj   # LLM attention만 (비전타워 제외)
grad_accum:   16
max_pixels:   307200            # 640×480 (원본 해상도 무손실)
epochs:       1
n_items:      23814             # 9235 × 타깃증강
total_opt_steps: 1488
```

**핵심 설계 근거** (상세: [05-final-model-rationale.md](05-final-model-rationale.md)):
- `v5_reorder`: 문장을 답 직전에 배치 (프롬프트 실험 유일 양성, +0.9%p)
- `aug_weights`: sparse_camX(최약점 21.6%) 4배 강조 (문장 4유형 EDA)
- **무작위 셔플** (어려운셔플은 Public -1.1%p로 기각)
- max_pixels 307200: 로컬 원본해상도 (8GB에 들어가는 최대)

---

## 2. 추론 스펙 (우도 K=4 순열 TTA)

**스크립트**: [`kaggle/INFER_ONLY_K4.py`](../kaggle/INFER_ONLY_K4.py)

수록된 구현체는 Kaggle(T4 ×2) 실행용이라 CLI 인자 대신 파일 상단 상수
(`MODEL_ID`, `MAX_PIXELS`, `USE_LIKELIHOOD`, `CHUNK`, `SAVE_EVERY`)로 설정하고,
데이터·어댑터 경로는 `/kaggle/input` 하위를 자동 탐색한다.

```bash
python kaggle/INFER_ONLY_K4.py
```

**알고리즘**:
1. 24개 순열 후보를 teacher-forcing 로그우도로 채점 (생성 아님, 읽기전용)
2. 이미지를 **4가지 순환배치**(라틴방진 e0/r1/r2/r3)로 제시하며 각각 채점
3. 후보별 점수를 **원본 좌표로 합산** → argmax
4. prior 차감(문자열 편향 제거)은 선택 — holdout에선 shuffled 무영향/identity↓

**KV 캐시 공유 구현** (M-RoPE): 프리픽스 1회 forward → 캐시 24배 확장 → 답토큰만 채점.
좌표 규약은 `kaggle/VERIFY_BEFORE_RUN.py`로 단위검증 (answer↔출력이 역순열 관계).

**비용**: test 819 × K4 ≈ 7시간 (4B 4bit, 로컬). holdout 300은 ~2.5h.

---

## 3. 검증 근거

| 지표 | greedy (exp17) | 우도 K=4 |
|---|---|---|
| holdout acc_shuffled | 52.38% | **57.14% (+4.76%p)** |

- **greedy 근시안 회수**: 첫 토큰 argmax가 놓치는 순열을 전수 채점으로 회수
- **위치 편향 상쇄**: K=4 순열 TTA가 "먼저 보여준 프레임=먼저" 편향 완화

> **최종 결과**: 리더보드 **0.85365**.
> holdout에서 관측된 +4.76%p 개선폭이 리더보드에서 같은 크기로 재현되지는 않았다.
> holdout 300(섞인 샘플 252개)의 표본 한계와, test 분포가 약점 구간
> (카메라X 56%, 사건 1~2개 33%)에 더 치우쳐 있던 점을 원인으로 본다.

---

## 4. 재현 절차 (전체)

```bash
# 1) exp17 어댑터는 이미 학습됨: outputs/runs/exp17_4b_reorder_sparseaug/adapter
# 2) prior 테이블도 생성됨: outputs/prior_exp17.csv
# 3) 우도 K4 추론 → 제출 생성:
python kaggle/VERIFY_BEFORE_RUN.py   # 좌표·어댑터 사전 검증 (3초, GPU 불필요) — 반드시 먼저
python kaggle/INFER_ONLY_K4.py       # 본 추론
# ⚠️ 절전차단 필수 (7h+ 소요)
# 산출: outputs/submissions/submission_exp17_likelihood_k4_*.csv
```

---

## 5. Kaggle 8B와의 관계

| | 로컬 (이 문서) | Kaggle 8B |
|---|---|---|
| 모델 | 4B | 8B (체급↑) |
| 학습 셔플 | 무작위 | 무작위 |
| 증강 | 타깃(원본해상도) | 타깃(max_pixels 224) |
| 추론 | 우도 K4 | 우도 K4 |
| 역할 | **안전 폴백** | 스케일업 시도 (최종 제출 미채택) |

- **최종 제출** = 로컬 exp17+K4 vs Kaggle 8B+K4 중 Public 높은 것
- 로컬은 **규정 100% 안전**(순수 Qwen+LoRA, 외부주입 0), 마감 리스크 없음
- Kaggle 8B가 시간/OOM으로 실패해도 이 로컬 후보가 든든한 백업

---

## 6. 규정 적합성
- 단일 모델 (Qwen3-VL-4B + LoRA 어댑터 1개), 앙상블 아님
- 우도 K4 = 추론 전략 (§4.3 TTA 명시 허용)
- prior = train 파생(holdout)에서 동결, test 특성 분석 무저촉
- 입력 = test 문장 + 이미지 4장만 (외부 피처 주입 0)
- gemma/CLIP은 타깃증강 CSV 생성(학습 데이터 선별)에만 사용, 추론 파이프라인 미포함
