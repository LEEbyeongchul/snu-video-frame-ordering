# 서울대 AI Challenge: 비디오 프레임 순서 예측 모델링

문장 하나와 순서가 섞인 이미지 4장을 받아 원래 시간 순서를 맞히는 문제입니다. SNU AI Challenge 2026에 3인 팀으로 참가해 130팀 중 25위를 했습니다.

<p align="center">
  <img src="assets/pipeline-overview.jpg" width="85%" alt="전체 파이프라인 구조도">
</p>

- 데이터: 학습 9,535건, 테스트 819건
- 채점: 4장의 순서를 모두 맞혀야 정답
- 모델: Qwen3-VL-4B를 4bit QLoRA로 파인튜닝
- 학습 환경: RTX 5060 노트북(VRAM 8GB), 1 epoch에 약 8시간 30분

## 나의 역할

이미지 전처리를 주로 맡았고, 모델링에도 일부 참여했습니다.

- 이미지 4장을 두 장씩 짝지어 CLIP 거리와 픽셀 차이(MSE)를 계산했습니다.
- CLIP 거리 0.20을 기준으로 비슷한 장면인지 나누고, 장면이 몇 번 바뀌는지 표시했습니다. ([코드](scripts/clip_labeling_model.py))
- OWL-ViT로 물체를 찾아 위치 변화를 힌트로 쓰는 방법도 실험했습니다.

CLIP으로 찾은 장면 전환을 모델에 힌트로 넣었을 때는 정확도가 오르지 않았습니다. 그래서 최종 모델에는 넣지 않고 오답 유형을 분석하는 데 썼습니다.

## 결과

| | 정확도 |
| :-- | --: |
| 무작위로 찍을 때 | 4.2% |
| 파인튜닝 전 (모델 5개) | 0.8~4.4% |
| 파인튜닝 후 | 52.4% |
| 추론 방식까지 바꾼 후 | 57.1% |
| 최종 리더보드 점수 | 0.85365 |

리더보드 점수를 뺀 나머지는 학습에서 뺀 300건 중 순서가 섞인 252건으로 잰 값입니다. 252건이라 4%p 이내 차이는 비슷한 것으로 봤습니다.

## 평가 기준

학습 데이터의 16%는 처음부터 순서가 섞이지 않은 샘플이었습니다. 그래서 무조건 `[1,2,3,4]`라고 답하는 모델도 점수가 높게 나왔습니다. Qwen2-VL-2B는 전체 정확도가 13.7%였는데 섞인 샘플만 보면 1.6%였습니다. 이후로는 섞인 샘플의 정확도(`acc_shuffled`)로만 비교했습니다.

## 방법

### 1. 문장 분류

모델이 어떤 문장에서 틀리는지 보려고 Gemma4-12b로 학습 문장 전체에서 사건과 카메라 표현을 뽑았습니다. 사건 수와 카메라 표현 유무로 네 가지로 나눴더니 정확도 차이가 컸습니다.

| 문장 유형 | 정확도 |
| :-- | --: |
| 사건 적음, 카메라 표현 없음 | 21.6% |
| 사건 적음, 카메라 표현 있음 | 48.7% |
| 사건 많음, 카메라 표현 없음 | 52.7% |
| 사건 많음, 카메라 표현 있음 | 73.8% |

### 2. 학습

이미지 순서를 다시 섞어 학습 데이터를 늘렸습니다. 가장 많이 틀리는 유형은 4배, 나머지는 2배로 늘렸습니다. 메모리가 8GB라서 LoRA는 언어 모델의 attention에만 적용했습니다.

### 3. 추론

답을 한 글자씩 생성하면 첫 숫자를 틀렸을 때 되돌릴 수 없습니다. 그래서 가능한 24가지 순서의 확률을 모두 계산해 가장 높은 것을 골랐습니다. 이미지를 보여 주는 순서도 네 가지로 바꿔 점수를 더했습니다. 이 방법으로 52.4%에서 57.1%로 올랐습니다.

이미지와 문장 부분의 계산 결과(KV 캐시)는 24가지 순서에서 같이 써서 시간을 줄였습니다.

## 효과가 없었던 것

- 풀이 과정을 같이 학습시키는 방식(CoT): 4.4%p 떨어짐
- 어려운 순서 위주로 섞어서 학습: 리더보드 1.1%p 떨어짐
- 문장 분류 결과를 프롬프트에 직접 넣기: 차이 없음
- CLIP으로 찾은 장면 전환 힌트: 차이 없음

처음 만든 문장 분류는 카메라 표현까지 사건 수로 세는 문제가 있어서 버리고 다시 만들었습니다.

## 실행

```bash
pip install -r requirements.txt
python scripts/download_models.py

# 문장 분류 (Ollama 필요, 약 7시간)
python scripts/gemma_label_sentences.py
python scripts/structure_features.py

# 학습
python scripts/train.py \
  --model ./models/Qwen3-VL-4B-Instruct --load-4bit \
  --run-name exp17_4b_reorder_sparseaug \
  --prompt v5_reorder --aug-mult 2 --aug-weights outputs/aug_weights_exp16.csv \
  --lr 1e-4 --lora-r 16 --lora-alpha 32 --grad-accum 16 \
  --max-pixels 307200 --epochs 1

# 평가
python scripts/eval_zero_shot.py \
  --model ./models/Qwen3-VL-4B-Instruct --load-4bit \
  --adapter ./outputs/runs/exp17_4b_reorder_sparseaug/adapter \
  --prompt v5_reorder

# 추론
python kaggle/VERIFY_BEFORE_RUN.py
python kaggle/INFER_ONLY_K4.py
```

대회 데이터는 저장소에 없습니다. `--data-dir`로 경로를 지정하면 됩니다. (`train.csv` 열: `Id, Input_1~4, Sentence, Answer`)

## 폴더

| 경로 | 내용 |
| :-- | :-- |
| `scripts/` | 문장 분류, 학습, 평가 |
| `src/` | 기본 추론, 특징 추출 |
| `kaggle/` | 8B 모델 학습과 추론 (T4 2장) |
| `docs/` | [실험 방법, 전처리, 모델, 추론 상세 문서](docs/README.md) |

## 팀

세 명이 함께 진행했습니다. 대회가 끝난 뒤 코드와 기록을 정리한 저장소이고, 원본은 [Song-exp/SNU_Challenge](https://github.com/Song-exp/SNU_Challenge)입니다. 개발할 때 Claude Code를 보조 도구로 썼습니다.

라이선스는 [MIT](LICENSE)이며 대회 데이터는 포함되지 않습니다.
