# Jonghun Gim (김종훈)

M.S. candidate · Department of Artificial Intelligence, Jeonju University (Jeonju, Korea)  
Researcher · Korea Electronics Technology Institute (KETI), 2026.12 –  

**Research question I keep returning to:** *before a simulation result or an AI judgement is sent to a real machine or a real person, under which conditions can it be trusted — and how do we measure that?*

- 📧 gimaiden19@gmail.com
- 📍 Jeonbuk, Korea

---

## Research

### 1. Sim-to-real gap: measure it before correcting it

Models trained in simulation often fail on real data. I measure where the two differ, using distributional distances (Wasserstein, sliced-Wasserstein, JSD), and use that measurement to decide what to correct.

- **Image appearance** — Separating the Fourier amplitude into colour and texture components showed that simulated soil lacked texture. Correcting only that component raised rare-class IoU from 0.465 to 0.565, with no generator and no retraining. [SIVP, under review](publications/2026-SIVP-fourier-component-selection.md)
- **Scene layout** — Synthetic assembly scenes generated from real hand–product statistics came 73 % closer to real layouts than random placement, on a distance not used for generation. [INTCOM 2026](publications/2026-INTCOM-synthetic-layouts.md)
- **Robot dynamics** — A replay-based procedure that tells whether simulator calibration improves dynamics or only a single metric. [Manuscript](publications/2026-KROS-sim2real-gap-diagnosis.md)

### 2. Selective prediction: decide only when the evidence is sufficient

Nutrition data is often incomplete, yet recommenders answer anyway. I design systems that separate what can be decided from what should be left open, and that show the user the difference.

- **Serving policy** — A three-state policy (satisfied / violated / undecidable) that still returns the requested number of recipes. [JIIS 2026](publications/2026-JIIS-topn-serving-policy.md)
- **NutriHeal** — Knowledge-graph evidence with a confidence gate for each health goal, reaching a pooled test precision of 0.827. [Knowledge-Based Systems, accepted](publications/2026-KBS-nutriheal.md)
- **Patents** — Two applications on Top-N recipe recommendation. [Details](publications/patents.md)

### 3. Digital twins for manufacturing

A digital twin is often trusted because it reproduces current output. I test whether that is enough when the twin is used to choose between changes to the factory.

- **Tool removal in a semiconductor fab** — On the public SMT2020 testbed, a twin with dispatching learned from operating records had a throughput error of only 0.74 %, the lowest of four twins in the first experiment. Yet in all 16 simulated fab histories across two experiments, it picked the wrong one of two removal plans as the less costly. [Journal of the Korea Society for Simulation, under review](publications/2026-JKSS-fab-twin-tool-removal.md)
- **M.S. thesis** — Learned and rule-based dispatching compared in a semiconductor-fab digital twin. [Thesis](publications/thesis-digital-twin.md)

---

## Publications at a glance

| # | Title | Venue | Status |
|---|---|---|---|
| J1 | 결측 영양 정보 환경에서 제약 기반 레시피 추천의 Top-N 반환 보장을 위한 운영 정책 | 지능정보연구 32(1) · KCI | **Published** 2026.03 |
| C1 | Designing Synthetic Training Layouts from Real Hand–Product Priors for Industrial Assembly Vision | KSII INTCOM 2026 | **Presented** |
| J2 | Measurement-guided selection of Fourier amplitude components for training-free sim-to-real correction | Signal, Image and Video Processing · SCI | Under review |
| J3 | NutriHeal: Graph-Derived APWIS Evidence with Goal-Conditioned Selective Verification | Knowledge-Based Systems · SCI | **Accepted** 2026.11 |
| J4 | 다중 지표 기반 Sim-to-Real 갭 진단: 시뮬레이터 보정 효과의 예측 구간 및 구동 조건 의존성 분석 | – | Unpublished manuscript |
| J5 | 운영 기록으로 디스패칭을 학습한 반도체 공장 트윈의 설비 감축 효과 검증: 산출량 재현 정확도와 손실 순위 예측의 불일치 | 한국시뮬레이션학회 논문지 | Under review |
| P1–P2 | Top-N 레시피 추천 방법 및 장치 (×2) | KR 10-2026-0166621 / 0166622 | Filed 2026.09 |
| T | Learned vs. rule-based dispatching in a semiconductor-fab digital twin | M.S. thesis, Jeonju University | Expected 2027.02 |

Full list with abstracts → [`publications/`](publications/README.md)

---

## Projects

- **Operations-management LLM Agent app** (2026.09 –) — Next.js 15 + SQLite/Drizzle, role-based agents (accounting / content / HR) on the Claude Messages API with an Ollama-swappable adapter, Electron installer. → [projects/theone-agent-app.md](projects/theone-agent-app.md)
- **Carrot-washing line transport automation** (2026, team lead) — field measurement, bottleneck analysis and specification of a smart transport cart, now being built. → [projects/smart-cart.md](projects/smart-cart.md)
- **Teaching** — Isaac Lab RL labs, synthetic-data & sim-to-real gap module, ROS2/Gazebo SLAM lab (bootcamp / undergraduate TA). → [projects/teaching.md](projects/teaching.md)

---

## Study notes

[Digital twin](notes/README.md#digital-twin) · [Neural networks](notes/README.md#neural-networks) · [AI](notes/README.md#ai) · [Mathematics](notes/README.md#mathematics) · [Programming](notes/README.md#programming) · [Quality management](notes/README.md#quality-management)

---

## Tools

Isaac Sim 6 · Isaac Lab · Python (NumPy / SciPy / pandas / scikit-learn / PyTorch) · SimPy-style event simulation · Next.js · SQLite · Claude API · Linux GPU server (RTX 5090 ×2)

> How I work: I design the experiment, the data split and the acceptance criteria myself; implementation is done in close collaboration with AI coding agents, and I review and verify the resulting code. I say this up front because it is how the work above was actually produced.

_Last updated 2026-12-22_
