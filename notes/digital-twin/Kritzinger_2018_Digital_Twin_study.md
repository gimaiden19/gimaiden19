# [Study] Digital Twin in manufacturing: A categorical literature review and classification

> **Kritzinger, W., Karner, M., Traar, G., Henjes, J., & Sihn, W. (2018).**
> *Digital Twin in manufacturing: A categorical literature review and classification.*
> IFAC-PapersOnLine, 51(11), 1016–1022. https://doi.org/10.1016/j.ifacol.2018.08.474
> (16th IFAC Symposium on Information Control Problems in Manufacturing, INCOM 2018, Bergamo, Italy)

| 항목 | 내용 |
|---|---|
| 소속 | Fraunhofer Austria Research GmbH |
| 논문 유형 | 문헌 리뷰 및 분류 (Categorical literature review) |
| 핵심 기여 | 데이터 통합 수준에 따라 **Digital Model / Digital Shadow / Digital Twin**을 구분하는 3단계 분류 제안 |
| 분석 대상 | 문헌 42편 (Google Scholar, Scopus, 주로 2014년 이후) |
| 키워드 | Digital Model, Digital Shadow, Digital Twin, Production, Manufacturing, Literature Review |

---

## 목차

1. [한 줄 요약](#1-한-줄-요약)
2. [연구 배경과 문제의식](#2-연구-배경과-문제의식)
3. [Digital Twin의 정의 변천](#3-digital-twin의-정의-변천)
4. [핵심: 통합 수준에 따른 3단계 분류](#4-핵심-통합-수준에-따른-3단계-분류)
5. [제조 분야의 초점 영역](#5-제조-분야의-초점-영역)
6. [핵심 구현 기술](#6-핵심-구현-기술)
7. [범주화 방법론](#7-범주화-방법론)
8. [분석 결과](#8-분석-결과)
9. [결론 및 향후 연구 방향](#9-결론-및-향후-연구-방향)
10. [비판적 검토](#10-비판적-검토)
11. [스터디 토론 질문](#11-스터디-토론-질문)
12. [용어 정리](#12-용어-정리)

---

## 1. 한 줄 요약

> "Digital Twin"이라는 용어는 문헌마다 다르게 쓰인다. 이 논문은 물리 객체와 디지털 객체 사이에서 **데이터가 자동으로 흐르는 방향**을 기준으로 DM, DS, DT를 구분하자고 제안한다. 이 기준으로 문헌 42편을 분류해 보니 진짜 DT(양방향 자동)는 약 18%에 그쳤다.

---

## 2. 연구 배경과 문제의식

- **배경**
  - 대량 맞춤화(mass customization)와 소프트웨어 비중 증가로 제조 경쟁 환경이 바뀌고 있다.
  - Industry 4.0 기술(IoT, CPS, Cloud 등)이 shopfloor의 원격 감지, 실시간 모니터링, 제어를 가능하게 한다. 그 결과 물리 세계와 가상 세계를 직접 통합하고 동기화할 수 있게 되었다.
  - 이렇게 쌓인 대량 데이터를 시뮬레이션과 최적화 도구로 처리해 실시간 계획에 활용하려는 흐름이 생겼다. 그 대표 개념이 **Digital Twin**이다.
- **문제의식**
  - DT가 디지털 전환의 key enabler라고 불리지만, **공통된 정의가 없다**.
  - 분야마다 DT를 조금씩 다르게 사용하고, DM·DS·DT를 **동의어처럼 혼용**한다.
- **연구 목적**
  1. 제조 분야의 DT 문헌을 범주적으로 리뷰한다.
  2. 기존 출판물을 **DT의 통합 수준**에 따라 분류한다.
  3. 핵심 구현 기술, 적용 분야, 성숙도를 개관한다.

---

## 3. Digital Twin의 정의 변천

| 연도 | 출처 | 정의 요지 |
|---|---|---|
| 2002 | Michael Grieves (PLM 산업 발표) | 물리 시스템에 대한 **디지털 정보 구성체**. 독립된 개체로 만들어지고 물리 시스템과 연결된다. 실제 시스템을 철저히 검사해 얻을 수 있는 모든 정보를 담는 것이 이상적이다. |
| 2010 | NASA Technology Roadmap (Shafto et al.) | 항공우주 분야에서 DT 개념이 처음으로 인정받았다. |
| 2012 | Glaessgen & Stargel (NASA/US Air Force) | 복잡한 제품에 대한 **통합된 multi-physics, multi-scale, 확률적 시뮬레이션**. 최선의 물리 모델과 센서 업데이트 등을 이용해 대응하는 트윈의 일생을 반영(mirror)한다. |
| 2012 | Garetti et al. (제조 관점) | 생산 시스템의 가상 표현으로, 센서 데이터·스마트 장치·수학 모델·실시간 데이터 처리를 통해 **가상과 실제가 동기화**된다. 각 수명주기 단계에서 생산 시스템의 거동을 실시간으로 예측하고 최적화한다. |

**정의에서 짚을 점**

- DT는 원래 **제품**을 반영하는 개념이었다. 지금은 **공정**(제조, 발전 등)도 트위닝의 대상이 된다.
- DT는 단순한 데이터가 아니다. 실제 대응물을 기술하고 **행동을 결정하는 알고리즘**까지 포함한다.
- DT의 핵심 능력 중 하나는 서로 다른 정보를 **일관된 형식**으로 제공하는 것이다.

---

## 4. 핵심: 통합 수준에 따른 3단계 분류

이 논문에서 가장 중요한 부분이다. 구분 기준은 **물리 객체와 디지털 객체 사이의 데이터 흐름이 자동인지 수동인지, 그리고 어느 방향인지**이다.

### 4.1 데이터 흐름 다이어그램

```mermaid
flowchart LR
    subgraph DM["① Digital Model"]
        P1[Physical Object] -. 수동 .-> D1[Digital Object]
        D1 -. 수동 .-> P1
    end
    subgraph DS["② Digital Shadow"]
        P2[Physical Object] == 자동 ==> D2[Digital Object]
        D2 -. 수동 .-> P2
    end
    subgraph DT["③ Digital Twin"]
        P3[Physical Object] == 자동 ==> D3[Digital Object]
        D3 == 자동 ==> P3
    end
```

> 점선은 수동 데이터 흐름(Manual Data Flow), 굵은 선은 자동 데이터 흐름(Automatic Data Flow)이다.

### 4.2 비교표

| 구분 | 물리 → 디지털 | 디지털 → 물리 | 상태 변화의 전파 | 예시 |
|---|---|---|---|---|
| **Digital Model (DM)** | 수동 | 수동 | 서로 직접적인 영향 없음 | 계획 중인 공장의 시뮬레이션 모델, 신제품의 수학 모델 |
| **Digital Shadow (DS)** | **자동** | 수동 | 물리 → 디지털로만 전파 | 센서 데이터로 갱신되는 모니터링 대시보드 |
| **Digital Twin (DT)** | **자동** | **자동** | 양방향 전파. 디지털 객체가 **제어 주체** 역할도 가능 | 실시간 데이터로 판단하고 설비에 직접 명령하는 시스템 |

### 4.3 각 단계의 세부 정의

**① Digital Model**
- 기존의 또는 **계획된** 물리 객체의 디지털 표현이다.
- 물리 객체와 디지털 객체 사이에 **어떤 형태의 자동 데이터 교환도 없다**.
- 실제 시스템의 데이터를 모델 개발에 쓸 수는 있지만, 모든 데이터 교환은 수동으로 이루어진다.

**② Digital Shadow**
- DM에 **물리 → 디지털 방향의 자동 단방향 데이터 흐름**이 추가된 형태이다.
- 물리 객체의 상태가 바뀌면 디지털 객체의 상태도 바뀐다. 그 역은 성립하지 않는다.

**③ Digital Twin**
- 데이터 흐름이 **양방향 모두 완전히 통합**된 형태이다.
- 디지털 객체가 물리 객체를 **제어하는 주체**가 될 수 있다.
- 다른 물리 객체나 디지털 객체가 디지털 객체의 상태 변화를 유발할 수도 있다.

### 4.4 비유로 이해하기

| 구분 | 비유 |
|---|---|
| DM | **건물 설계도.** 실제 건물을 바탕으로 그렸더라도 건물이 바뀌면 사람이 직접 다시 그려야 한다. |
| DS | **CCTV 모니터.** 현장 상황이 화면에 자동으로 비치지만, 화면을 보고 조치하는 것은 사람이다. |
| DT | **자율주행차의 두뇌.** 센서로 상황을 자동으로 읽고, 판단해서 핸들과 브레이크를 직접 움직인다. |

---

## 5. 제조 분야의 초점 영역

제조 DT는 물류를 포함해 생산 시스템을 시뮬레이션하고 최적화할 수 있다. 단일 부품부터 전체 조립까지 제조 공정을 상세하게 시각화할 수도 있다.

| 영역 | 주요 활용 내용 | 대표 문헌 |
|---|---|---|
| **생산 계획 및 통제 (PPC)** | 통계적 가정 기반 주문 계획 / 상세 진단을 통한 의사결정 지원 / 생산 단위의 자동 계획 및 실행 | Rosen et al. (2015) |
| **유지보수 (Maintenance)** | 상태 변화가 상·하류 공정에 미치는 영향 파악 / 예방 정비 조치 식별 및 평가 / 기술적 방법과 ML로 기계 상태 평가 / 수명주기 전반의 데이터 통합으로 기계 건강 상태의 투명성 확보 | D'Addona et al. (2017), Susto et al. (2015), Lee et al. (2013b) |
| **레이아웃 계획 (Layout planning)** | 생산 시스템의 지속적 평가 및 계획 / 애플리케이션 독립적인 자동 데이터 취득 및 변경 | Uhlemann et al. (2017a) |

---

## 6. 핵심 구현 기술

DT 개념마다 성격과 통합 수준이 다르기 때문에 필요한 기술 조합도 크게 다르다.

| 범주 | 기술 예시 |
|---|---|
| 시뮬레이션 | Discrete Event Simulation (DES), Continuous Simulation, Plant Simulation, Material Flow Simulation |
| 통신 프로토콜 | OPC-UA, MQTT, MTConnect, TCP/IP |
| Industry 4.0 핵심 기술 | IoT, Cloud Computing, Big Data, CPS / CPPS |
| 데이터 모델·표준 | AutomationML, XML, Semantic Web, UML |
| 시스템 연동 | Middleware, SOA, ERP, MES, SAP, PLC |
| 분석·진단 | PHM, TCM, Machine Learning, optimization |
| 기타 | RFID, Machine Vision, SmartGlass, MBSE, eRobotics, virtual testbed |

> 통합 수준이 높을수록(DT에 가까울수록) 실시간 양방향 연결을 위한 **통신 프로토콜과 미들웨어**가 자주 등장한다.

---

## 7. 범주화 방법론

### 7.1 문헌 수집

- **검색 엔진:** Google Scholar, Scopus
- **대상:** 학술대회 논문과 저널 논문
- **검색어:** `Digital Twin`, `Digital Twin in manufacturing`, `Digital Twin in maintenance`, `Digital Twin in PPC`, `Digital Twin in production planning`, `Digital Twin in layout planning`
- **기간:** 주로 2014년 이후 출판물 (일부 그 이전 문헌 포함)

### 7.2 분류 프레임워크

```mermaid
flowchart TB
    A[수집된 문헌] --> B[유형<br/>Type]
    A --> C[통합 수준<br/>Level of integration]
    A --> D[초점 분야<br/>Focused area]
    A --> E[기술<br/>Technology]

    B --> B1[정의 / 리뷰 / 개념 / 사례 연구]
    C --> C1[DM / DS / DT / 미정의]
    D --> D1[레이아웃 계획 / 제품 수명주기 / 제조 일반<br/>PPC / 공정 설계 / 유지보수]
    E --> E1[DES / OPC-UA / CPS·CPPS / ...]
```

- 한 문헌이 여러 유형에 걸치면 **지배적인 유형**을 선택했다.
- 대부분의 논문이 "Digital Twin"이라는 단어를 쓰지만 의미는 조금씩 달랐다. 그래서 용어가 아니라 **실제로 기술된 내용의 통합 수준**으로 재분류했다.

---

## 8. 분석 결과

### 8.1 출판물 유형 분포

| 유형 | 비율 |
|---|---:|
| 개념 (concept) | **55%** |
| 사례 연구 (case-study) | 26% |
| 리뷰 (review) | 14% |
| 정의 (definition) | 5% |

→ 개념 논문이 절반을 넘는다. DT 연구가 아직 **초기 단계**라는 뜻이다.

### 8.2 통합 수준 분포 (본문 기준)

| 통합 수준 | 비율 |
|---|---:|
| Digital Shadow | **35%** |
| Digital Model | 28% |
| Digital Twin | 18% |
| 미정의 | 나머지 |

→ 대부분의 논문이 "Digital Twin"이라는 용어를 썼지만, **양방향 데이터 전송을 갖춘 진짜 DT는 18%뿐**이다.

### 8.3 통합 수준 × 유형 매트릭스 (Table 2)

| | 개념 | 사례 연구 | 리뷰 | 정의 |
|---|---:|---:|---:|---:|
| 미정의 | 11.90% | 4.76% | 2.38% | 0.00% |
| DM | 14.29% | 11.90% | 0.00% | 0.00% |
| DS | **26.19%** | 7.14% | 2.38% | 0.00% |
| DT | 2.38% | 2.38% | 9.52% | 4.76% |

**관찰**
- 통합 수준이 DM → DS → DT로 올라갈수록 **사례 연구 비중이 줄어든다**.
- DT 사례 연구는 **단 1편**이며, 실험실 환경에서 구현되었다(Bottani et al. 2017).
- DT로 분류된 리뷰들은 실제 구현 때문이 아니라 양방향 데이터 교환이 **가정되었기 때문에** DT로 분류되었다.
- DM과 DS에는 개념 논문이 많지만 DT 개념 논문은 적다. 이는 **DT의 개념적 기반이 부족하다**는 지적(Salleh et al. 2017)과 같은 맥락이다.

### 8.4 초점 분야 분포

| 초점 분야 | 비율 |
|---|---:|
| PPC (생산 계획 및 통제) | **49%** |
| 유지보수 | 14% |
| 제품 수명주기 (PLM) | 12% |
| 제조 일반 | 9% |
| 레이아웃 계획 | 9% |
| 공정 설계 | 7% |

**분야별 해석**
- **PPC:** 가장 많이 다뤄졌다. 생산 시스템의 모든 데이터가 모이는 **data-sink**이기 때문이다.
- **유지보수:** 특히 상태 기반 유지보수(CBM)가 많다.
- **PLM:** DT의 원래 아이디어가 나온 곳이지만 주로 DM과 DS 수준에 머문다. 제품 수명주기 전체에 데이터를 동반시키는(data escort) 연구가 중심이다.
  - 설계 단계: CAD, FEM 같은 CAx 방법으로 빠르게 엔지니어링하고, 가상 시험과 파라미터 반복으로 성능과 생산성을 최적화한다.
  - 운영 단계: 유지보수, 부품 탐색, 운영 상태의 가상 시각화에 활용한다. 운영 상태 시각화는 DS에 해당한다.
- **레이아웃 계획·공정 설계:** 주로 엔지니어링용 DM이다. 다만 **재구성 가능한 레이아웃**에서는 DT가 필요해지고 있다.

### 8.5 연구자들이 제시한 향후 과제

| 관점 | 주장 | 관련 문헌 |
|---|---|---|
| 방법론 | 최적화와 시뮬레이션 방법을 더 개발해야 한다 (주로 DS 계열 연구자) | Yang et al. 2016, Frazzon et al. 2016, Stark et al. 2017 등 |
| 연결성 | **데이터 연결성**이 주요 문제이다 | Um et al. 2017b, Vachálek et al. 2017, Singh et al. 2017 등 |
| 개념 (합의된 의견) | DT의 **개념적 기반**에 대한 연구가 더 필요하다 | Zhang et al. 2017, Salleh et al. 2017 |
| 실증 | 개념을 실제로 적용한 **사례 연구가 부족**하다 | Weyer et al. 2016, Uhlemann et al. 2017a, Lindström et al. 2017, Kuhn 2017 |

---

## 9. 결론 및 향후 연구 방향

1. **공통 정의가 없다.** DT가 DM, DS와 동의어처럼 쓰이고 있으며, 주된 원인은 분야마다 초점이 다르기 때문이다.
2. **공통 정의를 확립하고 도메인별 참조 모델을 개발해야 한다.** 이 논문의 통합 수준 기반 분류가 그 첫걸음으로 제안된다.
3. **DT 개발은 아직 초기 단계이다.** 문헌 대부분이 구체적 사례 없는 개념 논문이다. 적용된 사례는 주로 낮은 통합 수준(DM, DS)에 있다.
4. **PPC가 주요 초점이다.** PPC는 시간 지평이 중간 수준이라 시뮬레이션을 자주 활용한다.
5. **고빈도 도메인으로 확장할 수 있다.** 공정 제어나 상태 기반 유지보수처럼 시간 빈도가 높은 도메인에서는 시간이 많이 드는 시뮬레이션 대신 **데이터 기반(data-driven) 접근**으로 DT를 활용할 수 있다.
6. **산업 환경에서 사례 연구가 더 필요하다.** DT의 실제 이점을 평가하기 위해서다.

---

## 10. 비판적 검토

### 강점
- **단순하고 실용적인 분류 기준.** 데이터 흐름이 자동인지, 어느 방향인지라는 기준만으로 DM, DS, DT를 명확히 구분한다. 이후 많은 연구가 이 3단계 분류를 인용하고 있다.
- **용어 혼용 문제를 정량적으로 보여 줌.** "DT라고 부르지만 실제로는 DT가 아닌" 문헌의 비율을 수치로 제시했다.

### 한계
- **수치 불일치.** 본문에서는 DS 35%, DM 28%, DT 18%라고 하지만, Table 2의 행을 합산하면 DS ≈ 35.7%, DM ≈ 26.2%, DT ≈ 19.0%이다.
- **DT 분류 근거의 약점.** DT로 분류된 8편 중 6편이 리뷰나 정의 논문이며, 양방향 데이터 교환이 "가정"되었다는 이유로 DT로 분류되었다. 실제로 구현된 DT는 1편뿐이다.
- **구성 안내와 실제 구성 불일치.** 서론에서 소개한 절 구성(3절 방법론, 4절 결과, 5절 결론)이 실제 구성(2절 정의 및 방법론, 3절 논의, 4절 결론)과 맞지 않는다.
- **표본 규모와 체계성.** 문헌 42편, 검색어 6개로 진행했고 PRISMA 같은 체계적 리뷰 절차(포함·배제 기준, 선별 흐름)가 명시되지 않았다.
- **분류의 이분법적 한계.** 데이터 흐름 방향만 보고, 동기화 주기(실시간인지 배치인지), 모델 충실도(fidelity), 자율성 수준은 고려하지 않는다.
- **일부 분류의 타당성.** 예를 들어 Mell & Grance (2011)은 NIST의 클라우드 컴퓨팅 정의 문서인데 "DS / PPC / 사례 연구"로 분류되어 있다.

---

## 11. 스터디 토론 질문

1. 디지털 객체에서 물리 객체로 가는 흐름이 "자동"이라는 것은 정확히 무엇을 뜻하는가? 사람의 승인(human-in-the-loop)을 거치는 제어 명령은 DS인가, DT인가?
2. 동기화 주기가 하루에 한 번인 배치 업데이트도 "자동 데이터 흐름"이므로 DS로 볼 수 있는가? 실시간성은 분류 기준에 포함되어야 하는가?
3. 2018년 이후 DT 연구에서 DT 수준의 사례 연구 비중은 늘었을까? 지금 같은 방법으로 리뷰하면 결과가 어떻게 달라질까?
4. PPC가 49%를 차지한 이유를 "data-sink"로 설명하는데, 이 설명은 충분한가? 다른 요인(예: 시뮬레이션 도구의 성숙도)은 없는가?
5. 결론의 "고빈도 도메인에서는 시뮬레이션 대신 데이터 기반 접근"이라는 제안은, 시뮬레이션 모델 없이도 DT라고 부를 수 있다는 뜻인가?
6. 우리가 다루는 시스템(예: 실증 현장의 모니터링 플랫폼)은 DM, DS, DT 중 어디에 해당하는가? DT로 가려면 무엇이 더 필요한가?

---

## 12. 용어 정리

| 약어 | 원어 | 의미 |
|---|---|---|
| DT | Digital Twin | 물리 객체와 양방향 자동 데이터 흐름으로 통합된 디지털 객체 |
| DS | Digital Shadow | 물리 → 디지털 단방향 자동 데이터 흐름을 가진 디지털 객체 |
| DM | Digital Model | 자동 데이터 교환이 없는 디지털 표현 |
| PPC | Production Planning and Control | 생산 계획 및 통제 |
| PLM | Product Lifecycle Management | 제품 수명주기 관리 |
| CPS / CPPS | Cyber-Physical (Production) System | 사이버 물리 (생산) 시스템 |
| DES | Discrete Event Simulation | 이산 사건 시뮬레이션 |
| OPC-UA | Open Platform Communications Unified Architecture | 산업용 통신 표준 프로토콜 |
| MQTT | Message Queuing Telemetry Transport | 경량 메시지 발행/구독 프로토콜 |
| PHM | Prognostics and Health Management | 고장 예측 및 건전성 관리 |
| TCM | Tool Condition Monitoring | 공구 상태 모니터링 |
| CBM | Condition Based Maintenance | 상태 기반 유지보수 |
| MBSE | Model-Based Systems Engineering | 모델 기반 시스템 엔지니어링 |
| MES / ERP | Manufacturing Execution System / Enterprise Resource Planning | 제조 실행 시스템 / 전사적 자원 관리 |

---

## Reference

```bibtex
@article{kritzinger2018digital,
  title   = {Digital Twin in manufacturing: A categorical literature review and classification},
  author  = {Kritzinger, Werner and Karner, Matthias and Traar, Georg and Henjes, Jan and Sihn, Wilfried},
  journal = {IFAC-PapersOnLine},
  volume  = {51},
  number  = {11},
  pages   = {1016--1022},
  year    = {2018},
  doi     = {10.1016/j.ifacol.2018.08.474}
}
```
