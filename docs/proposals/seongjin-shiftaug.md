# 개선안: 이미지 random shift augmentation (±3 %) — 전성진
> TL;DR (EN): E003 recipe plus a random image shift (±3 %, no rotation, no color jitter) on train frames only.
> Config-only change (`configs/train/act_orange_2cam_b8_val10_c50_shift3.yaml`); model, checkpoint format and the sim
> policy server are unchanged. Targets grasp misses that push episodes past the 30 s limit, on the hypothesis that
> E003 memorizes its 90 demos (train L1 0.153 vs held-out 0.432 @40k).

| 항목 | 값 |
|---|---|
| 축 / Axis | data augmentation |
| 겨냥하는 실패 | `grasp_pos`, `place_pos` (헛잡기 → 재시도 → 30 s 초과) |
| 기준 | E003 @40k (36/50), 같은 50개 배치 |
| 변경 | config 인자 2개 추가, 코드 변경 없음 |
| 브랜치 | `exp/seongjin-shiftaug` |

## 1. 관찰 / Observation (📏 `experiments/E003_act_orange_2cam_b8_c50/metrics/rollouts_sim.jsonl`)
- 미스가 없으면 이미 데모 속도로 끝남: 성공 36개의 `success_step` 중앙값 8.0 s (데이터 에피소드 중앙값 522.5 frame = 8.7 s @60 Hz)
- 느려지는 원인은 헛잡기 후 재시도: 11 s 이상 걸린 성공 6/36 (최대 21.5 s)
- 실패 14/50은 전부 `policy_time_limit` (30 s). 그중 8개는 오렌지 2개만 놓고 끝남 → 미스를 줄이면 바로 성공으로 전환될 후보

## 2. 가설 / Hypothesis
- 90개 데모에 과적합 → 처음 보는 배치에서 그리퍼 위치가 몇 cm씩 어긋나 헛잡음
  - 📏 E003 train L1 0.367 → 0.153 (5k → 40k), held-out L1 0.415 → 0.432 (오히려 악화) (`offline_eval.jsonl`)
  - 🔮 성공·느린 성공·실패가 초기 배치의 단순 특징(오렌지–접시 최소 거리, 오렌지 간 최소 거리)으로 뚜렷이 갈리지 않음 → 특정 드문 배치만의 문제보다 전반적인 위치 정밀도 문제일 가능성 (n 작음)
- 처방: 학습 frame마다 이미지를 무작위로 조금 이동 → 픽셀 위치를 외우지 못하게 하는 표준 정규화 (📚 DrQ의 random shift, Diffusion Policy의 random crop)

## 3. 구현 / Implementation
- `configs/train/act_orange_2cam_b8_val10_c50_shift3.yaml` = E003 config + 아래 2개 (40k step, 90/10 split, seed 1000 유지)
  ```
  --dataset.image_transforms.enable=true
  --dataset.image_transforms.tfs={"affine": {"weight": 1.0, "type": "RandomAffine", "kwargs": {"degrees": [0.0, 0.0], "translate": [0.03, 0.03]}}}
  ```
- lerobot 0.7.0 내장 기능 (`lerobot/transforms/transforms.py::ImageTransformsConfig`). `tfs`의 JSON 값은 기본 6종(color 5종 + affine ±5°/5 %)을 **대체**함
- 학습 frame에만, 카메라(front, wrist)마다 독립적으로 적용. held-out frame에는 적용 안 됨 (`datasets/factory.py`에서 eval dataset은 `image_transforms=None`) → held-out L1을 E003과 직접 비교 가능
- 설계 선택
  - **이동만**: sim 평가는 데이터와 조명·텍스처가 같음 → color jitter는 sim 성공률에 영향이 적고 DR(Model B)과 더 겹침
  - **±3 %, 회전 없음** (기본값 ±5 %, ±5°보다 작게): wrist 화면에서 그리퍼–오렌지 상대 위치가 크게 왜곡되지 않게
- 실행: `python scripts/run_train.py --config configs/train/act_orange_2cam_b8_val10_c50_shift3.yaml` (sim 평가는 E003_v1과 같은 조건, ckpt 40k)
- sim 평가 서버 수정 불필요 (`ACTPolicy` 그대로)

## 4. 확인한 것 / Checks (기여자 환경, lerobot 0.7.0 + torch 2.15 CPU)
- 📏 이 config의 인자를 `TrainPipelineConfig`로 draccus 파싱 → `image_transforms.enable=True`, `tfs = {affine}` 하나만 남음. policy 설정은 E003과 동일 (chunk 50, n_action_steps 25, decoder 1층, kl_weight 10)
- 📏 640×480 frame에서 이동량 x ±19 px, y ±14 px (점 하나 찍은 이미지로 400회 측정). 빈 테두리는 검은색
- 📏 RandomAffine 6.7 ms/frame (x86 CPU 1 thread) → 16 frame/step ÷ 8 worker ≈ 13 ms/step, step 시간 0.344 s 뒤에 가려짐
- 기존 테스트 통과 (`pytest -q`: 31 passed)
- ⚠️ 200-step smoke 학습은 **미실행**: 기여자 환경에서 huggingface.co(데이터셋)와 download.pytorch.org(ResNet18 가중치) 접근이 막혀 있었음

## 5. 비용 / Cost
- VRAM: E003과 동일 (모델 변경 없음). 학습 시간: 🔮 E003과 거의 같음 (40k ≈ 3.9 h on Mac Studio)
- Titan Xp (sm_61, fp32) 실행 가능. GPU 연산 추가 없음 (augmentation은 DataLoader worker의 CPU에서 실행)

## 6. 판정 / How to judge
- 주 지표: E003 @40k (36/50)와 같은 50개 배치에서 exact McNemar (README §8.2)
- 보조 지표 (모두 기존 `rollouts_sim.jsonl` 필드로 계산 가능)
  - 두 모델 모두 성공한 trial의 `success_step` 차이 (paired)
  - 30 s 초과 실패 중 `n_objects_placed == 2`인 ep 수 (E003: 8)
  - `max_objects_placed` 평균
- 조기 신호: held-out L1 @40k가 E003의 0.432보다 낮으면 과적합 완화로 봄
- 기각 조건: held-out L1이 안 내려가고 sim 성공률도 E003 이하 → 이동이 위치 정밀도를 오히려 흐린 것으로 보고 폐기 (변형: ±1.5 %)

## 7. DR과의 관계 / Overlap with Model B
- 이미지 augmentation이라 Model B의 DR과 영역이 겹침 → 채택되면 Model A·B에 **똑같이** 적용해야 함 (AGENTS.md §2 fairness note)
- 이동만 쓰므로 겹치는 항목은 DR의 `camera_pose` 정도이고, lighting·texture와는 겹치지 않음
