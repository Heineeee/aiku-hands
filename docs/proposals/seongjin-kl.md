# 개선안: CVAE의 KL 붕괴 살리기 (kl_weight 10 → 0.1) — 전성진
> TL;DR (EN): In every run so far the CVAE latent collapses (KL < 5e-4 from 30.5k steps in E003), so ACT is trained as a
> plain deterministic L1 regressor that averages demonstrations. The likely cause is loss scaling: L1 is a per-element
> mean while KL is a 32-dim sum, so with kl_weight 10 the KL term is 85 % of the loss at step 500 and keeping even 1 nat
> in z costs more than the whole L1. Proposal: kl_weight 0.1 on the E003 recipe (config-only). Success criteria: KL stays
> above zero, held-out L1 (computed with z = 0) does not degrade, and sim success / stall counts vs E003 @40k.

| 항목 | 값 |
|---|---|
| 축 / Axis | loss formulation (KL 가중치) |
| 겨냥하는 실패 | 멈춤 (`stall_jitter`), 데모 평균에서 오는 어중간한 동작 (🔮) |
| 기준 | E003 @40k (36/50), 같은 50개 배치 |
| 변경 | config 인자 1개 (`--policy.kl_weight=0.1`), 코드 변경 없음 |
| 브랜치 | `exp/seongjin-kl` |

## 0. CVAE의 역할 / What the CVAE does in ACT
- 사람 데모는 같은 상황에서도 푸는 방식이 갈림 (어느 오렌지부터 집는지, 어느 방향으로 접근하는지 등)
- 그냥 L1로 학습하면 decoder는 그 방식들의 **평균**을 냄 → 어느 데모에도 없는 어중간한 동작이 나올 수 있음
- CVAE는 학습 때 encoder가 정답 action chunk(+ 관절 상태)를 보고 "이번 데모가 어떤 방식이었는지"를 32차원 z로 요약해서 decoder에 넘김 → decoder는 "방식이 주어지면 그 방식대로" 예측하도록 배움 → 평균을 낼 필요가 없어짐
- KL 항은 z를 표준정규분포 근처에 묶어 둠 → 추론 때 encoder 없이 z = 0을 넣어도 decoder가 그럴듯한 **한 가지** 방식을 내게 하려는 장치
- 추론: encoder는 버리고 z = 0 (원문과 lerobot 모두 같음)
- 📚 ACT 논문 (arXiv 2304.13705) §VI-B: 사람 데모로 학습할 때 CVAE를 빼면 성공률 35.3 % → 2 %. "CVAE objective is crucial when learning from human demonstrations"

## 1. KL 붕괴 / The KL collapse (📏 사실)
- `kld_loss`가 모든 실험에서 0으로 떨어짐 (lerobot 로그는 소수 셋째 자리까지 → 0.000은 5e-4 미만)

| 실험 | step 500 | 5k | 10k | 20k | 0이 된 step |
|---|---|---|---|---|---|
| E001 (chunk 100) | 0.379 | 0.019 | 0.005 | 0.002 | 35.5k |
| E002 (chunk 100) | 0.382 | 0.019 | 0.005 | 0.002 | 36.5k |
| E003 (chunk 50) | 0.397 | 0.021 | 0.005 | 0.001 | 30.5k |
- 출처: `experiments/E00{1,2,3}_*/metrics/train.jsonl`
- 의미: encoder가 어떤 데모를 보든 z ≈ N(0, I)를 냄 → z에 정보가 없음 → decoder는 z를 무시함 (posterior collapse). 학습 후반의 ACT는 사실상 **CVAE 없는 L1 회귀 모델**

## 2. 어떤 효과가 있나 / What it does to the policy
- 📏 확실한 것: decoder가 "데모 방식"을 구분할 수단이 없음 → 방식이 갈리는 상황에서 평균 행동을 학습함
- 🔮 그 결과로 보이는 관찰 (인과는 미검증)
  - 멈춤: 진민재 님 150판 분석에서 실패 48판 중 46판에 3초 넘는 멈춤, 데모에서는 100개 중 1개뿐 → 데모에 없는 행동. 오렌지가 옮겨진 뒤 "원래 자리"와 "새 자리" 사이에서 평균을 내면 이런 정지가 나올 수 있음
  - 재질의 민감도: E001 sweep 2에서 h25 12/20, h10 4/20 (p = 0.008), temporal ensembling 5/20 (p = 0.039) → 자주 물어볼수록 나빠짐. 질의마다 다른 방식 쪽으로 흔들린다는 해석과 맞음
- ⚠️ 붕괴가 성공률을 얼마나 깎는지는 아직 아무도 측정하지 않음

## 3. 원인 추정 / Why it collapses
1. **loss 스케일 불균형** (📏 코드 + 로그)
   - loss = L1 (B × k × 6 원소의 **평균**) + kl_weight × KL (32차원 **합**, batch 평균) — `lerobot/policies/act/modeling_act.py` 148–163행. 원래 ACT 코드(`tonyzhaozh/act` `policy.py`)도 같은 정규화와 β = 10
   - 그 결과 학습 초반 KL 항이 loss를 지배함: E003 step 500에서 L1 0.624, 10 × KL 3.97 → **loss의 86 %**. decoder가 z를 쓰는 법을 배우기도 전에 z부터 눌림
2. **z가 손해만 보는 구조** (계산)
   - kl_weight 10에서 z에 1 nat(대략 2–3가지 방식을 구분하는 정보량)을 담는 비용은 loss 10
   - L1 전체가 0.15–0.7이므로, z가 L1을 0으로 만들어도 본전이 안 됨 → 대략적으로 따지면 최적해가 "z에 아무것도 안 담기"
3. **decoder의 암기** (📏 + 🔮)
   - E003 train L1 0.367 → 0.153인데 held-out L1 0.415 → 0.432 (5k → 40k) → decoder가 이미지만 보고 학습 데모를 외움
   - 학습 데이터에서는 z가 줄 추가 정보가 없어짐 → 붕괴가 30.5k에서 마무리됨
- 원문 모델도 같은 스케일이라 붕괴했을 수 있음 (논문에 KL 값 없음, 미확인)

## 4. 해결 / Proposal
- `--policy.kl_weight=0.1` (10 → 0.1). E003 레시피 그대로 (chunk 50, h25, 40k step, 90/10 split, seed 1000)
- 0.1인 이유: 1 nat 비용이 0.1로 L1 규모와 비슷해지는 첫 값. 1로는 1 nat 비용(1.0)이 여전히 L1 전체보다 커서 붕괴가 남을 것으로 예상
- 모델 구조, checkpoint 형식, 추론(z = 0)은 그대로 → `sim/act_policy_server.py` 수정 불필요
- config: `configs/train/act_orange_2cam_b8_val10_c50_kl01.yaml`

## 5. 판정 / How to judge (실행 전에 정함)
1. **붕괴 해소** (학습 로그만으로 판단): `kld_loss`가 40k까지 0으로 떨어지지 않으면 해소. 0이 되면 이 가설은 β만으로는 안 됨 → β 0.01 또는 free bits(코드 필요)로
2. **z 과의존 점검**: held-out L1은 eval 모드(z = 0)로 계산됨. E003의 0.432보다 크게 나빠지면 decoder가 z에 기대게 된 것 → z = 0 추론에 불리
3. **sim**: E003 @40k (36/50)와 같은 50개 배치에서 exact McNemar. 보조로 3초 이상 멈춘 판 수, `max_objects_placed` 평균
- 위험: z가 너무 많은 정보를 담으면 z = 0이 학습 때 본 z와 동떨어져 오히려 나빠질 수 있음 (2번으로 조기 감지)

## 6. 비용 / Cost
- E003과 동일: VRAM, 학습 시간(40k ≈ 3.9 h on Mac Studio), 평가 시간 모두 그대로. Titan Xp (fp32) 실행 가능
- 확인: 이 config를 lerobot 0.7.0 `TrainPipelineConfig`로 파싱 → `kl_weight=0.1`, 나머지 policy 설정 E003과 동일. 기존 테스트 통과 (`pytest -q`: 31 passed). 200-step smoke는 미실행 (기여자 환경에서 데이터셋 접근 불가)
