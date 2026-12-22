# Learned vs. rule-based dispatching in a semiconductor-fab digital twin

| | |
|---|---|
| **Type** | M.S. thesis, Department of Artificial Intelligence, Jeonju University |
| **Expected** | February 2027 |
| **Testbed** | SMT2020 (public semiconductor-fab simulation testbed) |

## 한 줄 요약

운전 기록에서 학습한 작업 선택(dispatching)을 넣은 반도체 공장 디지털 트윈을, 규칙으로 작업을 고르는 트윈과 비교해 평가합니다.

## 배경

반도체 공장에서는 많은 로트가 같은 설비를 두고 대기합니다. 설비가 비었을 때 어떤 로트를 먼저 처리할지 정하는 일이 작업 선택입니다. 공장을 모사하는 디지털 트윈에도 이 선택 방식을 넣어야 하며, 보통은 정해진 규칙을 사용합니다.

## 비교 대상

| 트윈 | 작업 선택 방식 |
|---|---|
| 규칙 트윈 | 정해진 디스패칭 규칙 |
| 학습 트윈 | 운전 기록에서 학습한 작업 선택 |

## 관련 논문

학위논문의 확증 실험 두 개를 바탕으로, 트윈이 설비 감축에 따른 생산 손실을 맞히는지 검증한 논문을 투고했습니다. 현재 산출량을 잘 재현한 트윈도 두 감축안의 손실 순위는 반대로 예측했습니다. [논문 소개](2026-JKSS-fab-twin-tool-removal.md)

## Related

- [시뮬레이션과 실제 영상의 차이를 측정하고 보정한 연구 (SIVP)](2026-SIVP-fourier-component-selection.md)
- [시뮬레이터 보정 효과를 진단한 연구](2026-KROS-sim2real-gap-diagnosis.md)
