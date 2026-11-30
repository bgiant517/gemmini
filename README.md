# Gemmini 수정 내역 정리 (Multi-Model NPU 를 위한 Gemmini 확장)

> upstream Gemmini 의 원래 README(빌드·시뮬레이션 방법)는 [README_upstream.md](README_upstream.md) 에 있습니다.

이 문서는 `generators/gemmini` (하드웨어, Chisel 언어로 작성) 와 `software/gemmini-rocc-tests` (소프트웨어 라이브러리 `gemmini.h`) 에서 **upstream Gemmini (`ucb-bar/gemmini` 커밋 `25809f7`) 대비 무엇이 바뀌었는지**를 정리합니다. 각 기능마다 (1) 어떤 명령/비트로 켜는지, (2) 하드웨어가 어떻게 동작하는지, (3) 어느 파일 어느 줄에 있는지, (4) 소프트웨어에서 어떤 함수로 쓰는지를 코드와 함께 설명합니다.

> 변경 규모: 하드웨어 34 파일 +3,418 / −1,331 줄, 신규 Scala 14 파일(약 3,200 줄). 소프트웨어 `gemmini.h` 는 3,591 → 6,616 줄.

## 목차

1. [배경: 왜 바꿨나](#1-배경-왜-바꿨나)
2. [전체 구조와 변경 위치](#2-전체-구조와-변경-위치) — 블록도, 모듈 인스턴스 트리, src 파일별 역할·변경량
3. [빌드 구성 (MergedGemminiConfig)](#3-빌드-구성-mergedgemminiconfig)
4. [연산 기능](#4-연산-기능) — 어레이 교체, fp16, fp32 I/O, per-channel scale, pooling, resadd, PWL, transpose, fusion
5. [스케줄링 기능](#5-스케줄링-기능-여러-모델이-npu-를-나눠-쓰기-위한-수정) — 완료 인터럽트, FENCE, rank queue, slice, HOLD/ABORT
6. [ISA 요약표](#6-isa-요약표)
7. [소프트웨어 (gemmini-rocc-tests) 변경](#7-소프트웨어-gemmini-rocc-tests-변경)
8. [용어 정리](#8-용어-정리)

---

## 1. 배경: 왜 바꿨나

목표는 **하나의 NPU 위에서 성격이 다른 세 모델(BitNet LLM, ResNet50, YOLO)을 동시에 실행**하는 것입니다. 기존 Gemmini 로는 두 가지가 막혔습니다.

| 문제 | 기존 Gemmini | 수정 방향 |
|---|---|---|
| **데이터 형식** | int8 입력 × int8 가중치 → int8 출력 하나만. fp16 attention, ternary(int2) 가중치, fp32 residual add, 채널별 scale, SiLU/leaky-ReLU activation 은 모두 CPU 에서 처리해야 함 | 같은 16×16 엔진에 int8 / **int2** / **fp16** 경로를 통합하고, fp32 입출력·per-channel scale·PWL activation 을 mvout/mvin 경로에 추가 (→ §4) |
| **공유** | 명령 큐가 단일 FIFO, 완료 통지는 CPU `fence` 대기만 가능. 여러 프로세스가 명령을 섞어 넣으면 순서·소유권이 깨짐 | 프로세스별 명령 bank 8개 + 마감 기반 선택기, 완료 인터럽트, slice 단위 선점, 죽은 프로세스 회수 (→ §5) |

## 2. 전체 구조와 변경 위치

```mermaid
flowchart TB
  CPU["Rocket core<br/>(RoCC 명령 발행)"] --> FE

  subgraph FE["명령 프런트엔드 (Controller.scala) — §5"]
    direction LR
    RB["rank bank ×8 + 명령 pool 2048<br/>satp 기반 라우팅, 마감 순 선택"] --> UNR["LoopConv / LoopMatmul<br/>언롤러"]
    IRQ["COMPLETE 회계<br/>→ io.interrupt"]
  end
  UNR --> RS["ReservationStation<br/>+ FENCE / COMPLETE / scale_buf 의존성"]
  RS --> LD["LoadController<br/>+ fp16 2행 분할<br/>+ fp32→int8 mvin"]
  RS --> EX["ExecuteController<br/>+ xt_mem (A-transpose)<br/>+ int/fp dispatch"]
  RS --> ST["StoreController<br/>+ CONFIG_PWL 디코드<br/>+ scale/pwl id 전달"]
  LD --> SP
  subgraph SP["Scratchpad.scala"]
    direction LR
    SPM["spad 512 KB"]
    ACC["accumulator 256 KB<br/>int32 adder ×4 + 공유 fp32 adder"]
    SB["scale_buf 32×16×fp32"]
    FMS["FpMvinScaler"]
    AS["AccumulatorScale<br/>per-ch/row scale → PWL → fp/int 변환"]
  end
  EX --> ARR["WontolicWithDelays (MpWontolic.scala)<br/>MpExeUnit: int8 lane 16 + ternary lane 48<br/>FpExeUnit: fp16 lane 16 × 8 PE, 2-pass"]
  ARR --> ACC
  AS --> DMA["DMA.scala<br/>+ fp32 max pooling"] --> MEM["DRAM"]
  RS -. COMPLETE 은퇴 .-> IRQ
  style FE fill:#fff3cd,stroke:#b8860b
  style ARR fill:#d1ecf1,stroke:#0c5460
  style SB fill:#d1ecf1,stroke:#0c5460
  style FMS fill:#d1ecf1,stroke:#0c5460
  style AS fill:#d1ecf1,stroke:#0c5460
```

파랑 = 연산 기능(§4), 노랑 = 스케줄링 기능(§5) 으로 바뀐 블록입니다.

### 모듈 인스턴스 트리

코드의 모듈 생성 호출(`Module(new …)`)을 따라간 실제 포함 관계입니다. 괄호 안은 그 모듈이 정의된 파일, `×N` 은 인스턴스 개수입니다. ★ 신규, ☆ 수정, (삭제) 는 upstream 에서 사라진 자리.

```text
Gemmini  (Controller.scala ☆)                      ← RoCC 가속기 최상위
├── rank bank ×8 · 명령 pool 2048 · slice 경계 selector · IRQ 회계   (Controller.scala 안에 직접 구현 ☆)
├── CounterController  (CounterFile.scala)          ← 성능 카운터
│   └── CounterFile
├── FrontendTLB  (FrontendTLB.scala ☆)              ← 가속기 전용 TLB, DMA reader/writer 가 공유
├── LoopConv  (LoopConv.scala ☆)                    ← conv 루프 언롤러
│   ├── LoopConvLdBias · LoopConvLdInput · LoopConvLdWeight · LoopConvExecute · LoopConvSt
│   ├── LoopMatmulLdScale  (LoopMatmul.scala ★)     ← per-channel scale 적재 FSM (공유)
│   └── Arbiter ×6-way
├── LoopMatmul  (LoopMatmul.scala ☆)                ← matmul 루프 언롤러
│   ├── LoopMatmulLdA · LoopMatmulLdB · LoopMatmulLdD · LoopMatmulExecute · LoopMatmulStC
│   ├── LoopMatmulLdScale ★
│   ├── WeightedArbiter  (WeightedArbiter.scala)    ← LdA/LdB 사이 가중 중재
│   └── Arbiter ×5-way
│   (GemvLoopMatmul  (GemvLoopMatmul.scala) — 폐기: 인스턴스화 주석 처리, 빌드에 미포함)
├── ReservationStation  (ReservationStation.scala ☆) ← ld/ex/st 큐 + 의존성, FENCE/COMPLETE 은퇴
├── LoadController  (LoadController.scala ☆)
│   └── DMACommandTracker  (DMACommandTracker.scala)
├── StoreController  (StoreController.scala ☆)
│   └── DMACommandTracker
├── ExecuteController  (ExecuteController.scala ☆)
│   ├── xt_mem  DIM×DIM Reg  (직접 구현 ★)          ← A-transpose 버퍼
│   ├── Queue(ComputeCntlSignals)
│   └── WontolicWithDelays  (MpWontolic.scala ★)    ← 연산 어레이 외피   [(삭제) MeshWithDelays 자리]
│       ├── TagQueue  (TagQueue.scala)
│       ├── MpExeUnit  (MpExeUnit.scala ★)          ← int 연산 유닛      [(삭제) Mesh/Tile 자리]
│       │   ├── Buffvector ×16  (Buffervector.scala ★)   ← A 행 double-buffer
│       │   ├── Mularray ×16  (Mularray.scala ★)         ← int8 lane
│       │   │   ├── PE ×16  (PE.scala ☆)
│       │   │   └── AdderTree
│       │   ├── MpMularray ×48  (MpArray.scala ★)        ← ternary lane
│       │   │   ├── MpPE ×16  (MpPE.scala ★)  └ TernaryMulUnit
│       │   │   └── MpAdderTree
│       │   └── Buffadderlight ×64  (Bufferadder.scala ★) ← + bias D
│       └── FpExeUnit  (FpExeUnit.scala ★)          ← fp16 연산 유닛 (support_fp 일 때)
│           ├── Buffvector ×8
│           ├── FpMularray ×16  (FpUnit.scala ★)         ← fp16 lane
│           │   ├── FpPE ×8  └ Fp16MulUnit (MulRecFN + RecFNToRecFN)
│           │   └── FpAdderTree (AddRecFN ×7, 3단)
│           └── FpBuffadderlight ×16  (Bufferadder.scala ★) ← 2-pass 누적 (AddRecFN)
├── Im2Col  (Im2Col.scala)                          ← 인스턴스만 존재. hasIm2Col=false 고정이라 요청이 가지 않음 (conv 의 im2col 은 LoopConv 주소 생성이 담당)
└── Scratchpad  (Scratchpad.scala ☆)                ← 온칩 메모리 서브시스템
    ├── StreamReader  (DMA.scala ☆)                 ← DRAM → spad/acc
    │   └── StreamReaderCore
    │       ├── XactTracker  (XactTracker.scala ☆)
    │       └── BeatMerger  (BeatMerger.scala ☆)
    ├── StreamWriter  (DMA.scala ☆)                 ← acc → DRAM, max pooling (int8 / fp32 ★)
    ├── read_issue_q · write_dispatch_q · write_norm_q · write_scale_q · write_issue_q  (Queue)
    ├── ZeroWriter  (ZeroWriter.scala) → PixelRepeater  (PixelRepeater.scala)
    ├── VectorScalarMultiplier  (VectorScalarMultiplier.scala) → PixelRepeater   ← int8 mvin scale
    ├── FpMvinScaler  (FpMvinScaler.scala ★)        ← fp32 → int8 양자화 mvin
    ├── scale_buf  Reg 32×16×32b  (직접 구현 ★)     ← per-channel/row scale 저장소
    ├── ScratchpadBank ×4  (Scratchpad.scala)       ← spad 512 KB
    │   └── SyncReadMem
    ├── AccumulatorMem ×4  (AccumulatorMem.scala ☆) ← accumulator 256 KB
    │   └── SyncReadMem (+ 읽기 응답 Queue)
    ├── AccPipeShared ×4  (AccumulatorMem.scala)    ← 뱅크별 int32 adder
    ├── AccPipeShared(fp=true) ×1  (AccumulatorMem.scala ★) ← 4 뱅크 공유 fp32 adder (AddRecFN ×16)
    ├── AccumulatorScale  (AccumulatorScale.scala ☆) ← acc 읽기 → 출력 변환 (3단 파이프)
    │   ├── Stage 0: INToRecFN · MulRecFN ×16 (+ row_mul ×1 ★)
    │   ├── Stage 1: pwl_bp/pwl_m/pwl_c Reg 4×12×32b · MulAddRecFN ×16  ★
    │   └── Stage 2: RecFNToIN ×16
    └── Normalizer  (Normalizer.scala, NormCmd.scala) ← has_normalizations=false 로 현재 미생성
```

읽는 법: 명령은 트리의 위쪽(`Controller` → 언롤러 → `ReservationStation` → 세 컨트롤러)을 타고 내려오고, 데이터는 `Scratchpad` 가 DMA 로 들여와 `ExecuteController` 가 어레이에 넣고 결과를 `AccumulatorMem` 에 쌓은 뒤 `AccumulatorScale` → `StreamWriter` 로 나갑니다.


### src 파일별 역할 (하드웨어 구성 요소 기준)

`src/main/scala/gemmini/` 의 모든 파일을 담당 구성 요소별로 묶었습니다. 상태 열은 upstream 대비 **신규** / **수정** / 기존(변경 없음) / 삭제 / 미사용 이고, 괄호 안은 추가(+)/삭제(−)된 줄 수입니다. 전체 규모는 34 파일 +3,418 / −1,331 줄, 신규 14 파일 약 3,200 줄입니다.

**① 최상위·명령 프런트엔드** — CPU 에서 온 RoCC 명령을 받아 큐에 넣고 꺼내는 입구

| 파일 | 상태 | 역할 |
|---|---|---|
| `Controller.scala` | 수정 (+803) | Gemmini 최상위 모듈. RoCC 명령 수신, rank bank 8개와 명령 pool(2048), 마감 순 selector, 완료 인터럽트 회계, `IRQ_STATUS` 응답, 하위 모듈(언롤러·ReservationStation·세 컨트롤러·Scratchpad) 연결 |
| `GemminiISA.scala` | 수정 (+143) | funct 번호와 rs1/rs2 비트 레이아웃 정의. HW 와 `gemmini.h` 사이의 계약서 |
| `CounterFile.scala` | 기존 | 성능 카운터(명령 수, 대기 사이클 등)를 `COUNTER_OP` 로 읽어 주는 레지스터 파일 |
| `CmdFSM.scala`, `TilerController.scala`, `TilerFSM.scala`, `TilerScheduler.scala` | 미사용 | upstream 의 실험적 HW 타일러(matmul 전체를 HW 가 쪼개는 FSM). 기본 구성에서는 인스턴스화되지 않음 |
| `InstructionCompression.scala`, `LoopUnroller.scala` | 미사용 | upstream 의 옛 명령 압축/언롤 실험 코드 |

**② 루프 언롤러** — `LOOP_WS`/`LOOP_CONV_WS` 한 명령을 수백 개의 mvin/preload/compute/mvout 으로 풀어내는 상태 기계(FSM)

| 파일 | 상태 | 역할 |
|---|---|---|
| `LoopMatmul.scala` | 수정 (+438) | matmul 루프 언롤러(LdA/LdB/LdD/Ex/StC 5개 FSM). fp16 2행 주소, ternary 4뱅크 주소, `resadd_fp`, per-channel scale 적재 FSM `LoopMatmulLdScale`, funct 32 처리 |
| `LoopConv.scala` | 수정 (+173) | conv 루프 언롤러(bias/weight/input 로더, Ex, St + pooling). fp32 입력/출력 원소 크기, per-channel scale, PWL set, funct 33 처리 |
| `GemvLoopMatmul.scala` | **폐기** (+1,207, 빌드 미포함) | `LoopMatmul` 복제본. 결과를 scratchpad 에 남기는 `c_ex_spad_id` 모드를 시도했으나 폐기. `Controller` 에서 인스턴스화가 주석 처리됨 |

**③ 발행·의존성 추적** — 언롤된 명령을 세 컨트롤러로 보내되 데이터 의존성을 지키는 곳

| 파일 | 상태 | 역할 |
|---|---|---|
| `ReservationStation.scala` | 수정 (+264) | ld/ex/st 세 큐와 명령 사이의 읽기·쓰기 순서 의존성(RAW/WAR/WAW) 행렬. `FENCE`/`COMPLETE` 은퇴 규칙, `scale_buf` 슬롯 의존성, `complete_cmd` 펄스 출력 |
| `LocalAddr.scala` | 수정 (+49) | scratchpad/accumulator 로컬 주소 포맷(뱅크·행·accumulate 여부·무효(garbage) 표시 비트). `is_fp`/`is_scale`/`scale_buf_id` 메타 비트 추가 |

**④ 세 컨트롤러** — 각각 load / execute / store 명령을 실제 요청으로 바꾸는 상태 기계

| 파일 | 상태 | 역할 |
|---|---|---|
| `LoadController.scala` | 수정 (+59) | mvin → DMA 읽기 요청. fp16 "DRAM 1행 → spad 2행" 분할, `is_fp_mvin`(4 B 읽기 → 1 B 쓰기), scale 적재 시 파라미터 정리 |
| `ExecuteController.scala` | 수정 (±630, 재작성) | preload/compute → 연산 어레이 구동, scratchpad 읽기·accumulator 쓰기. 어레이 교체에 맞춰 재작성, int/fp dispatch, `xt_mem` A-transpose, ternary 4뱅크 동시 쓰기 |
| `StoreController.scala` | 수정 (+62) | mvout → DMA 쓰기 요청, pooling FSM. `CONFIG_PWL` 디코드, `output_as_float`/scale/pwl set 비트 전달 |

**⑤ 연산 어레이** — 실제 곱셈·누적이 일어나는 곳 (upstream 의 Mesh/Tile/PE 를 대체). 신규 파일 합계 약 +1,400 줄, 삭제 −571 줄

| 파일 | 상태 | 역할 |
|---|---|---|
| `MpWontolic.scala` | 신규 | `WontolicWithDelays`: 어레이 외피. 요청 큐·tag 큐·입력 수락 횟수 카운터(fire counter), a/b 버퍼, int 유닛과 fp 유닛 동시 구동 및 응답 선택, 위상 맞춤 지연 |
| `Wontolic.scala` | 신규 | 어레이 요청/응답 bundle(`WontolicReq`/`WontolicResp`) 정의. 본체 class 는 주석 처리 |
| `ExeUnitIO.scala` | 신규 | int 유닛과 fp 유닛이 공유하는 입출력 인터페이스(`in_a`, `in_b`, `in_d`, `out_c` …) |
| `MpExeUnit.scala` | 신규 | int 연산 유닛. A 행 double-buffer 16개 + lane 64개(int8 16, ternary 48) + bias adder, `is_mpgemm` 에 따른 lane 활성/B 재해석 |
| `Mularray.scala` | 신규 | int8 lane 하나: PE 16개 + 정수 adder tree |
| `MpArray.scala` | 신규 | ternary(int2) lane 하나: `MpPE` 16개 + adder tree |
| `PE.scala` | 수정 (−130) | int8 PE: 가중치 레지스터 2개(double-buffer) + 곱셈기. upstream 의 MAC·전파 포트 제거 |
| `MpPE.scala` | 신규 | ternary PE: `TernaryMulUnit`(부호 선택 + enable, 곱셈기 없음) |
| `Buffervector.scala` | 신규 | A 원소 하나의 double-buffer(`Buffvector`). int/fp 공용 |
| `Bufferadder.scala` | 신규 | lane 출력에 bias D 를 더하는 adder. int `Buffadderlight`, fp `FpBuffadderlight`(2-pass 누적) |
| `FpExeUnit.scala` | 신규 | fp16 연산 유닛. lane 16 × `FpPE` 8, 입력 수락 횟수로 lo/hi slot 과 pass 번호를 결정 |
| `FpUnit.scala` | 신규 | fp16 기본 블록: `Fp16MulUnit`(fp16 곱 → fp32), `FpAdderTree`(8→1, 3단), `FpPE`(가중치 slot 4개) |
| `Mesh.scala`, `Tile.scala`, `MeshWithDelays.scala`, `Shifter.scala` | 삭제 | upstream systolic array 와 그 외피·지연 shifter |
| `Transposer.scala`, `TransposePreloadUnroller.scala` | 미사용 | upstream A-transpose 경로. `xt_mem` 으로 대체되어 참조되지 않음 |

**⑥ 온칩 메모리** — scratchpad, accumulator 와 그 주변 데이터 변환

| 파일 | 상태 | 역할 |
|---|---|---|
| `Scratchpad.scala` | 수정 (+300) | spad 뱅크 4개 + acc 뱅크 4개 + DMA reader/writer 를 묶는 메모리 서브시스템. `scale_buf`, `FpMvinScaler` 연결, 공유 fp32 adder, fp32 pooling 패딩, 쓰기 큐 |
| `AccumulatorMem.scala` | 수정 (+56) | accumulator 뱅크 하나(SRAM + 읽기-수정-쓰기 파이프). `AccPipe(fp=true)` fp32 덧셈, `is_fp` 쓰기 요청 |
| `AccumulatorScale.scala` | 수정 (+416) | accumulator 읽기 → 출력 변환 파이프라인(scale 곱, activation, fp→int). 3단 분할, per-channel/row scale, PWL, fp32 출력 |
| `Normalizer.scala`, `NormCmd.scala` | 수정 (±333, 타이밍 분할만) / 기존 | LayerNorm/Softmax 용 통계(합·최댓값) 계산기와 그 명령 코드. 현재 빌드는 `has_normalizations=false` 로 미생성 |
| `FpMvinScaler.scala` | 신규 (86줄) | DRAM fp32 16개 → `round(x·scale)` → int8 ±127 clamp. `is_fp_mvin` 전용 |
| `VectorScalarMultiplier.scala` | 기존 | mvin 데이터에 스칼라 scale 을 곱하는 유닛(int 경로). fp 는 identity 통과 |
| `PixelRepeater.scala` | 기존 | conv 첫 레이어 최적화용 픽셀 복제기(mvin 경로) |
| `Im2Col.scala` | 수정(소규모) | conv 입력을 행렬로 펼치는(im2col) HW 유닛. `Controller.scala:901` 에서 인스턴스화되지만 `GemminiConfigs.scala:189` 의 `hasIm2Col = false` 고정(upstream 과 동일)으로 `im2col_en` 이 상수 0 이라 동작하지 않음. 실제 conv 의 im2col 은 `LoopConv` 가 `LOOP_CONV_WS` 주소 계산으로 수행 |
| `SharedExtMem.scala` | 수정 | 두 Gemmini 인스턴스가 메모리를 공유할 때의 외부 SRAM 래퍼(`DualGemminiFp16Config` 용) |
| `SyncMem.scala` | 기존 | 단일/듀얼 포트 SRAM 래퍼 |
| `ZeroWriter.scala` | 기존 | 패딩 영역에 0 을 쓰는 mvin 보조 유닛 |

**⑦ DMA·주소 변환** — DRAM 과 온칩 메모리 사이의 데이터 이동

| 파일 | 상태 | 역할 |
|---|---|---|
| `DMA.scala` | 수정 (+99) | `StreamReader`(DRAM → spad/acc) 와 `StreamWriter`(acc → DRAM, pooling 포함). `is_scale`/`is_fp` 태그 전달, `fpMax` fp32 pooling |
| `DMACommandTracker.scala` | 수정(소규모) | 진행 중인 DMA 명령의 바이트 수 추적 → 완료 통지 |
| `XactTracker.scala` | 수정(소규모) | TileLink(온칩 버스) 트랜잭션별 메타데이터(목적지 주소, 태그) 보관 |
| `BeatMerger.scala` | 수정(소규모) | 버스 전송 단위(beat) 여러 개를 spad 한 행으로 합침. 태그 비트 전달 |
| `FrontendTLB.scala` | 수정(소규모) | 가속기 전용 주소 변환 캐시(TLB, 가상 → 물리 주소). 미스 시 페이지 테이블 워커(PTW)에 요청 |

**⑧ 설정·파라미터** — 어떤 크기·타입으로 회로를 생성(elaborate)할지

| 파일 | 상태 | 역할 |
|---|---|---|
| `GemminiConfigs.scala` | 수정 (+22) | 파라미터 case class `GemminiArrayConfig`. `weightType`, `support_fp`, `has_pwl`/`pwl_segments`/`pwl_sets` 추가 |
| `Configs.scala` | 수정 (+18) | int 기본 구성(`defaultConfig`, `chipConfig`, `leanConfig` …). `weightType SInt(2)`, 용량 512/256 KB |
| `ConfigsMixed.scala` | 신규 (+233) | **현재 빌드 구성 `MergedGemminiConfig`**, 실험용 `mixedFp16Config`, `DualGemminiFp16Config` |
| `ConfigsFP.scala`, `DSEConfigs.scala`, `CustomConfigs.scala`, `CustomCPUConfigs.scala`, `CustomSoCConfigs.scala` | 기존(소규모 수정) | upstream 의 fp 구성, 설계공간탐색 구성, 사용자 정의 구성 템플릿 |
| `Dataflow.scala` | 기존 | dataflow 종류(output-stationary / weight-stationary / 둘 다) 상수 |
| `Activation.scala` | 수정 | activation 코드 상수. `PWL = 3`(IGELU 코드 재사용) 추가 |

**⑨ 산술·공용 유틸리티**

| 파일 | 상태 | 역할 |
|---|---|---|
| `Arithmetic.scala` | 수정(소규모) | SInt/Float 등 데이터 타입별로 곱·덧셈·반올림·clip 을 정의한 연산 모음(typeclass). Float 곱셈기를 파이프라인 버전으로 교체 |
| `Pipeline.scala` | 기존 | 지연 단수 파라미터화된 레지스터 파이프라인 |
| `TagQueue.scala` | 기존 | 어레이 요청에 붙는 tag 큐 |
| `MultiHeadedQueue.scala`, `MultiTailedQueue.scala` | 기존 | 한 사이클에 여러 개를 꺼내거나 넣는 큐 |
| `WeightedArbiter.scala` | 기존 | LdA/LdB 등 두 요청자 사이의 가중 중재기(arbiter) |
| `Util.scala` | 기존 | `wrappingAdd`, `floorAdd` 등 공용 헬퍼 |

---

## 3. 빌드 구성 (MergedGemminiConfig)

FPGA 시뮬레이션(FireSim) 타깃(`FireSimSaturnMergedNPUConfig`, `firechip/.../TargetConfigs.scala:438`)이 쓰는 구성은 `gemmini.MergedGemminiConfig` = `GemminiMixedConfigs.mergedConfig` (`ConfigsMixed.scala:91-121`) 입니다.

| 파라미터 | 값 | 비고 |
|---|---|---|
| `inputType` / `weightType` / `accType` | `SInt(8)` / **`SInt(2)`** / `SInt(32)` | `weightType` 은 신규 파라미터. int8 모드에서는 B 행을 int8 로 재해석 |
| `meshRows × meshColumns` | 16 × 16 (`tileRows = tileColumns = 1`) | DIM = 16, spad 행 = 128 bit |
| `dataflow` | `WS` 만 | OS 경로 삭제 |
| `sp_capacity` / `acc_capacity` | 512 KB / 256 KB (`BANK_ROWS 8192`, `ACC_ROWS 4096`) | upstream 256 / 64 KB |
| `sp_banks` / `acc_banks` | 4 / 4 | ternary 모드가 4 뱅크에 동시 쓰기 |
| `spatialArrayOutputType` | `SInt(32)` | fp 결과도 32 bit 비트 패턴으로 같은 lane 사용 |
| `support_fp` | `true` | fp16 유닛 + 공유 fp32 accumulator adder 생성 |
| `has_pwl` / `pwl_segments` / `pwl_sets` | `true` / 12 / 4 | |
| `opcodes` | `custom3` | RoCC 명령 opcode |
| `max_in_flight_mem_reqs` | 32 | upstream 16 |

같은 파일에 실험용 구성 `mixedFp16Config`(Float 타입 전용), `DualGemminiFp16Config`(int + fp 두 인스턴스가 scratchpad 공유) 도 있지만 현재 빌드는 `mergedConfig` 하나입니다.

---
## 4. 연산 기능

### 4.0 한눈에 보기

| # | 기능 | ISA (명령 / 비트) | 핵심 | 주 파일 |
|---|---|---|---|---|
| 4.1 | 연산 어레이 교체 (int8 × int8 / int8 × int2) | `LOOP_WS` rs1 bit20 `is_mpgemm`, `PRELOAD/COMPUTE` rs2 bit63 | systolic mesh → 내적 lane 64개 (int8 16 + ternary 48) | `MpWontolic.scala`, `MpExeUnit.scala`, `MpPE.scala` |
| 4.2 | fp16 matmul | `CONFIG_LD` bit5, `CONFIG_EX` bit10, `LOOP_WS` rs1 bit21 | mvin 이 한 행을 spad 2행으로 분할, fp lane 16개 × 8 PE, K 를 8씩 2-pass 누적 | `FpExeUnit.scala`, `FpUnit.scala`, `Bufferadder.scala` |
| 4.3 | fp32 출력 | `CONFIG_ST` bit12 `output_as_float`, bit13 `is_fp`; `LOOP_CONV_WS` rs1 bit7 `full_c` | 반올림·포화(saturation)·int8 clip 우회, 4 B/elem 쓰기 | `AccumulatorScale.scala`, `Scratchpad.scala` |
| 4.4 | fp32 → int8 양자화 mvin | `CONFIG_LD` bit6 `is_fp_mvin`; `LOOP_CONV_WS` rs1 bit20 `input_fp32` | DRAM fp32 를 읽으며 `round(x·scale)` 후 ±127 clamp | `FpMvinScaler.scala`, `LoadController.scala` |
| 4.5 | per-channel / per-row scale | `CONFIG_ST` bit14/15; funct 32·33; `MVOUT` rs2[57:53] | 32 slot × 16 ch fp32 scale 레지스터 파일 + 전용 적재 FSM | `Scratchpad.scala`, `LoopMatmul.scala`(LdScale) |
| 4.6 | fp32 max pooling | 새 비트 없음 (pooling + fp32 출력 동시) | store DMA 에 32 bit 비교 lane, -inf 패딩 | `DMA.scala` |
| 4.7 | fp32 residual add | `LOOP_WS` rs2 bit3 `resadd_fp` | 어레이 미사용, 뱅크 공유 fp32 accumulator adder | `AccumulatorMem.scala`, `Scratchpad.scala` |
| 4.8 | PWL activation | `ACT_PWL=3`, funct 34 `CONFIG_PWL`, `CONFIG_ST` bit17:16 `pwl_set_id` | 4 set × 12 segment 계수 레지스터 파일, lane 당 곱셈-덧셈기(FMA) 1개 | `AccumulatorScale.scala`, `StoreController.scala` |
| 4.9 | A-transpose | `CONFIG_EX` bit8 (기존) | Transposer 모듈 → ExecuteController 내부 DIM×DIM 레지스터 | `ExecuteController.scala` |
| 4.10 | fusion 노브 | 새 HW 없음 (`LOOP_CONV_WS` in/out stride 재사용) | concat 버퍼 직접 기록, 채널 슬라이스 제자리 읽기 | `gemmini.h` |
| 4.11 | GEMV loop (**폐기**) | funct 23~28 | LoopMatmul 복제 + 출력을 scratchpad 에 남기는 모드. **폐기된 시도. Controller 에서 인스턴스화 주석 처리됨** | `GemvLoopMatmul.scala` |

### 4.1 연산 어레이 교체: systolic mesh → 내적 lane 배열

**무엇인가.** 기존 Gemmini 의 핵심은 `Mesh → Tile → PE` 로 구성된 16×16 systolic array 였습니다. 데이터가 PE 사이를 한 칸씩 흘러가며 곱셈·누적을 합니다. 수정판은 이 네 파일(`Mesh.scala`, `Tile.scala`, `MeshWithDelays.scala`, `Shifter.scala`)을 삭제하고, **입력 행 하나를 모든 lane 에 동시에 뿌리고(broadcast), 각 lane 이 내적(dot product) 하나를 계산해 합산(reduce)하는 구조**로 바꿨습니다. 목적은 BitNet 의 **ternary(int2) 가중치**를 같은 어레이에서 처리하는 것입니다. int2 가중치는 int8 의 1/4 폭이므로 같은 128 bit scratchpad 행에 가중치가 4배 들어가고, lane 도 4배(64개)로 늘려 한 pass 에 16×64 출력 타일을 만듭니다.

| 항목 | 내용 |
|---|---|
| ISA | `LOOP_WS` rs1 bit20 `is_mpgemm`(ternary 모드), `PRELOAD`/`COMPUTE` rs2 bit63 `is_mpgemm` (`ExecuteController.scala:250`) |
| 타입 | `inputType SInt(8)`, **`weightType SInt(2)` (신규 파라미터, `GemminiConfigs.scala:21`)**, `accType SInt(32)` |
| 구조 | `WontolicWithDelays` (`MpWontolic.scala:10-332`) → `MpExeUnit` (`MpExeUnit.scala`) : lane 64 = `Mularray`(int8) 16 + `MpMularray`(int2) 48 |
| dataflow | Weight-Stationary 만 지원 (OS 경로 삭제, `ExecuteController.scala:534-538`) |
| SW API | `tiled_matmul(..., is_mpgemm, irq_enable, output_as_float)` (`gemmini.h:2583`), `ternary_gemm_auto()` (`:2817`), `ternary_gemm_auto_irq()` (`:2931`) |

```mermaid
flowchart LR
  subgraph OLD["기존: systolic mesh 16×16"]
    direction LR
    P1["PE"] --> P2["PE"] --> P3["…"] --> P4["PE"]
    P1 -.-> Q1["PE"]
  end
  subgraph NEW["수정판: 내적 lane 64개"]
    direction TB
    A["A 행 (16 × int8)<br/>Buffvector 로 double-buffer"] --> L0["lane 0~15<br/>int8 PE ×16 → adder tree"]
    A --> L1["lane 16~63<br/>ternary PE ×16 → adder tree<br/>(is_mpgemm 일 때만 유효)"]
    L0 --> D0["+ bias D<br/>(Buffadderlight)"] --> C0["C 행 16개"]
    L1 --> D1["+ bias D"] --> C1["C 행 48개"]
  end
```

**동작.**

- **PE.** 기존 PE 는 `MacUnit` + 전파 포트(out_a/out_b/out_c)와 OS/WS 제어를 모두 가졌습니다(147줄). 새 PE 는 가중치 레지스터 2개(`c1`/`c2`, preload 와 compute 를 겹치기 위한 double-buffer)와 곱셈기 하나만 있습니다(68줄). 각 lane 은 K 깊이 16개의 PE 가 가중치 열 하나(`w[0..15][j]`)를 들고 있다가, 매 사이클 들어오는 A 행과 곱해 adder tree 로 더합니다. 그래서 **매 사이클 출력 행 하나**가 나옵니다 (lane latency 3 사이클).
- **ternary 곱셈기.** `weightType` 이 `SInt(2)` 이면 `MpMulUnit` 이 `TernaryMulUnit` 으로 생성됩니다. 곱셈기 없이 부호 선택과 enable 만으로 ±a / 0 을 만듭니다.
  ```scala
  // MpPE.scala:19-29
  class TernaryMulUnit(val inWidth: Int) extends Module {
    val io = IO(new Bundle {
      val in_a = Input(SInt(inWidth.W)); val in_b = Input(SInt(2.W))
      val out_result = Output(SInt(inWidth.W)) })
    val b = io.in_b.asUInt
    val neg = -io.in_a
    val signed = Mux(b(1), neg, io.in_a)    // b[1] = 부호
    io.out_result := Mux(b(0), signed, 0.S) // b[0] = 0 이면 결과 0
  }
  ```
- **두 모드.** `is_mpgemm=0` 이면 128 bit B 행을 `Vec(16, SInt(8))` 로 보고 lane 0~15 만 쓰며 lane 16~63 은 0 으로 막습니다 → 기존과 같은 16×16. `is_mpgemm=1` 이면 같은 행을 `Vec(64, SInt(2))` 로 보고 64 lane 모두 사용합니다. lane 0~15 는 int2 를 int8 로 부호 확장해 int8 곱셈기를 그대로 씁니다 (`MpExeUnit.scala:45-54, 74-77, 123-125`).
- **출력 쓰기.** 64 lane 결과를 16개씩 4 묶음으로 나눠 **4개 accumulator 뱅크에 같은 사이클에** 씁니다 (`ExecuteController.scala:945-978`). `LoopMatmul` 은 C 주소를 `block_size*4` 간격으로 띄우고 StC 가 `max_j*4` 번 돕니다 (`LoopMatmul.scala:555-556, 1370`).
- **B-transpose.** 별도 전치 버퍼 없이, preload 때 k 번째로 들어온 B 행을 lane k 가 통째로 자기 가중치 벡터로 받는 식으로 처리합니다 (`Mularray.scala:87-94`).

소프트웨어에서 ternary 가중치는 바이트당 int2 4개로 packing 되어 있고, `ternary_gemm_auto` 는 `dim_J` 를 packing 된 폭(J_out/4)으로 넘기며 출력 열 offset 에 4를 곱합니다 (`gemmini.h:1935, 2109-2110`).

### 4.2 fp16 matmul (2-pass 누적)

**무엇인가.** 같은 엔진에서 fp16 입력 × fp16 가중치 → fp32 누적 matmul 을 수행합니다. BitNet 의 attention(QKᵀ, softmax·V)과 projection 등 int8 로 양자화할 수 없는 레이어가 대상입니다. scratchpad 행이 128 bit 로 고정되어 있어 fp16 은 한 행에 8개만 들어갑니다. 그래서 **K=16 내적을 8 + 8 두 pass 로 나눠 누적**합니다.

| 항목 | 내용 |
|---|---|
| ISA | `CONFIG_LD` rs1 bit5 `is_fp`, `CONFIG_EX` rs1 bit10 `is_fp`, `LOOP_WS` rs1 bit21 `is_fp`, `CONFIG_ST` bit12+13 |
| fp 유닛 | `FpExeUnit(Float(5,11) in, Float(8,24) acc, fp_dim=8, ma_num=16, num_passes=2)` — int 유닛과 **동시에 인스턴스화**, `support_fp=true` 일 때 (`MpWontolic.scala:124-135`) |
| 누적 | lane 안: `FpBuffadderlight` 가 pass 0/1 합산 (`Bufferadder.scala:64-163`); 타일 간: accumulator 공유 fp32 adder (4.7) |
| SW API | `tiled_matmul_auto_fp(I,J,K, fp16 A, fp16 B, fp32 D, fp32 C, …, transpose_B, irq)` (`gemmini_merged.h:97-155`), 전역 `gemmini_is_fp` (`gemmini.h:1313`), `gemmini_extended5_config_ld` (`:1553`) |

```mermaid
flowchart LR
  subgraph DRAM
    R["A 행 1개 = fp16 ×16 (32 B)"]
  end
  R -- "mvin is_fp" --> S0["spad 행 2r: k=0..7 (lo)"]
  R -- "mvin is_fp" --> S1["spad 행 2r+1: k=8..15 (hi)"]
  S0 --> P0["Pass 0: A[lo] × W[lo]<br/>8 PE × 16 lane"]
  S1 --> P1["Pass 1: A[hi] × W[hi]<br/>같은 PE, 두 번째 가중치 slot"]
  P0 --> T["FpAdderTree 8→1<br/>fp16 곱 → fp32"]
  P1 --> T
  T --> B["FpBuffadderlight<br/>pass0: D + partial0<br/>pass1: acc + partial1 → 출력"]
  B --> ACC["accumulator (fp32 비트)"]
```

**동작.**

1. **mvin 분할.** `LoadController` 는 `is_fp` 로드에서 읽을 행 수를 2배로 하고, spad 행 r 의 DRAM 주소를 `vaddr + (r>>1)*stride + (r&1)*16B` 로 계산합니다. DRAM 한 행이 spad 두 행(lo/hi)이 됩니다 (`LoadController.scala:105-145`). `LoopMatmul` 은 DIM 블록당 spad 행 32개, 원소 2 B 로 주소를 잡습니다.
2. **가중치 적재.** `FpPE` 는 가중치 slot 을 lo/hi 두 쌍(`c1_lo/c1_hi/c2_lo/c2_hi`) 가집니다. 8 PE × 2 slot = K 16 (`FpUnit.scala:154-166`). preload 때 연속한 두 128 bit B 읽기를 `Cat(b_buf, fp_b_lo)` 로 합쳐 열 하나를 만듭니다 (`MpWontolic.scala:281-286`).
3. **곱셈·누적.** `Fp16MulUnit` 은 fp16 곱 결과를 fp32 로 넓히고, `FpAdderTree` 가 3단 레지스터로 8개를 더합니다. pass 0 은 bias D 를, pass 1 은 pass 0 결과를 더해 `isLastPass` 에서만 `out_valid` 를 올립니다. 출력은 **2 사이클당 행 하나**입니다.
   ```scala
   // Bufferadder.scala:144-160
   val passCount  = RegInit(0.U(log2Up(num_passes).W))
   val isLastPass = passCount === (num_passes - 1).U
   when(in_valid_r) { passCount := Mux(in_last_r || isLastPass, 0.U, passCount + 1.U) }
   val addend_a = Mux(passCount === 0.U, in_d_r.withWidthOf(outputType).asUInt, acc)
   add.io.a := recFNFromFN(f.expWidth, f.sigWidth, addend_a)
   add.io.b := recFNFromFN(f.expWidth, f.sigWidth, in_result_r.asUInt)
   val sum = fNFromRecFN(f.expWidth, f.sigWidth, add.io.out)
   when(in_valid_r) { acc := sum }
   io.out_valid := in_valid_r && isLastPass
   ```
4. **int/fp 동기.** int 유닛과 fp 유닛은 같은 a_buf/b_buf 를 매 사이클 받고, 응답은 tag 큐의 `is_fp` 로 선택합니다. 느린 fp lane 과 위상을 맞추기 위해 int 출력은 `log2(8)=3` 사이클 지연시킵니다 (`MpWontolic.scala:195-211`).
5. **accumulator.** 결과는 fp32 비트 패턴으로 32 bit 셀에 들어가고, `is_fp` 쓰기는 공유 fp32 adder 로 누적됩니다. mvout 은 `is_fp=1, output_as_float=1` 로 fp32 를 그대로 내보냅니다 (4.3).

> 유지보수 메모: fp16 matmul 에서 두 모델이 동시에 돌 때 멈춤(hang)이 났던 근본 원인은 `FpBuffadderlight` 의 `passCount` 가 `in_last` 와 어긋나는 것이었고, 위 `passCount` 리셋 조건(`in_last_r || isLastPass`)이 그 수정입니다.

### 4.3 fp32 출력 (`output_as_float`)

**무엇인가.** 기존 Gemmini 는 accumulator 의 int32 값에 scale 을 곱하고 반올림·포화(saturation) 해서 int8 로만 DRAM 에 내보냈습니다. 수정판은 mvout 시점에 **반올림과 int8 clip 을 건너뛰고 fp32 그대로** 내보낼 수 있습니다. 양자화하면 정밀도가 깨지는 레이어(residual 직전, attention score, 마지막 레이어 등)를 CPU 로 보내지 않고 NPU 에 남겨두기 위한 기능입니다.

| 항목 | 내용 |
|---|---|
| ISA | `CONFIG_ST` rs1 bit12 `output_as_float`, bit13 `is_fp` (acc 내용이 이미 fp32 임을 표시) |
| 루프 명령 | `LOOP_WS` rs1 bit1 `full_c`, `LOOP_CONV_WS` rs1 bit7 `full_c` (4 B/elem 주소 계산) |
| HW 파일 | `AccumulatorScale.scala:322-429`, `Scratchpad.scala:334-362`, `StoreController.scala:67-68,204-205` |
| SW API | `gemmini_extended_config_st_float()` (`gemmini.h:1590`), `gemmini_with_output_as_float(conv_call)` (`:1349`), `tiled_matmul_auto(..., output_as_float)` |

**동작.** `AccumulatorScale` 의 store 파이프라인은 3단으로 나뉩니다.

```mermaid
flowchart LR
  A["acc 읽기<br/>int32 또는 fp32"] --> B["Stage 0<br/>ReLU → fp 변환 → × scale"]
  B --> C["Stage 1<br/>PWL activation (선택)"]
  C --> D{"output_as_float?"}
  D -- "0" --> E["Stage 2<br/>fp→int 반올림·포화<br/>int8 clip"]
  D -- "1" --> F["fp32 비트 그대로"]
  E --> G["DRAM (1 B/elem)"]
  F --> H["DRAM (4 B/elem)<br/>full-width write"]
```

Stage 0 에서 acc 값은 `is_fp` 에 따라 "int32 → fp32 변환" 또는 "fp32 비트 재해석" 으로 들어가고, scale 곱은 어느 경우에나 적용됩니다. Stage 2 에서만 분기가 생깁니다.

```scala
// AccumulatorScale.scala:418-427
val scaled_int = Wire(e.cloneType)
scaled_int := Mux(overflow, sat.asTypeOf(e), rec_fn_to_in.io.out.asTypeOf(e))
val scaled_float_bits = Wire(e.cloneType)
scaled_float_bits := y_fn.asSInt.asTypeOf(e)
o.full_data(i)(j) := Mux(b.output_as_float, scaled_float_bits, scaled_int)
o.resp.data(i)(j) := scaled_int.clippedToWidthOf(rDataType.head.head)
```

32 bit 결과는 accumulator 의 full-width 쓰기 경로(`read_full_acc_row`)로만 DRAM 에 나갑니다. 그래서 소프트웨어는 `output_as_float` 와 `full_c` 를 항상 함께 켭니다. `LoopConv` 는 출력 원소 크기를 `Mux(full_c, 4, 1)` 로 바꿔 DRAM 주소와 stride 를 계산합니다 (`LoopConv.scala:913-921`).

### 4.4 fp32 → int8 양자화 mvin (`is_fp_mvin`)

**무엇인가.** 앞 레이어가 fp32 를 내놓았을 때, 다음 int8 레이어가 그것을 읽으려면 원래는 CPU 가 양자화해 줘야 했습니다. 수정판은 **DRAM 의 fp32 를 읽으면서 `round(x × scale)` 로 int8 로 바꿔 scratchpad 에 넣는** mvin 을 추가했습니다.

| 항목 | 내용 |
|---|---|
| ISA | `CONFIG_LD` rs1 bit6 `is_fp_mvin`, rs1[63:32] scale (fp32 bits) |
| 루프 명령 | `LOOP_CONV_WS` rs1 bit20 `input_fp32`, 입력 scale 은 funct 33 rs2[63:32] |
| HW 파일 | `FpMvinScaler.scala` (신규, 86줄), `LoadController.scala:153`, `Scratchpad.scala:447-525` |
| SW API | `gemmini_config_ld_fp_mvin(stride, scale, id)` (`gemmini.h:1575`), `tiled_matmul_*(..., a_fp32, ...)`, 전역 `gemmini_conv_input_fp32` / `gemmini_conv_input_scale` (`:1470-1472`) |

**동작.** `LoadController` 는 이 플래그가 켜진 load 에 대해 "목적지는 scratchpad 인데 DRAM 에서는 4 B/elem 으로 읽어라" 는 조합(`has_acc_bitwidth=1, is_acc=0`)을 만듭니다. 기존 코드에는 없던 조합이라 Scratchpad 가 이를 보고 응답을 `FpMvinScaler` 로 돌립니다. 변환은 가장 가까운 정수로 반올림(round-to-nearest-even)한 뒤 **[-127, 127]** 범위로 자르는(clamp) 것입니다 (-128 은 만들지 않음).

```scala
// FpMvinScaler.scala:51-60
val toInt = Module(new RecFNToIN(expW, sigW, 32))
toInt.io.in           := mul.io.out          // x * scale
toInt.io.roundingMode := consts.round_near_even
toInt.io.signedOut    := true.B
val i32 = toInt.io.out.asSInt
MuxCase(i32(7, 0).asSInt, Seq(
  (i32 > 127.S)    -> 127.S(8.W),
  (i32 < (-127).S) -> (-127).S(8.W)))
```

변환된 16개 int8 은 기존 int8 mvin 과 같은 `PixelRepeater` → scratchpad 쓰기 경로로 합류하므로 그 뒤 단계는 바뀌지 않습니다. conv 의 입력 로더만 이 플래그를 쓰고, bias/weight 로더는 항상 0 으로 고정합니다 (`LoopConv.scala:148,514`).

### 4.5 per-channel / per-row 출력 scale

**무엇인가.** 기존 Gemmini 는 mvout 할 때 모든 원소에 **같은** scale 하나(`acc_scale`)만 곱할 수 있었습니다. 채널마다 scale 이 다른 양자화 모델(per-channel quantization)은 CPU 후처리가 필요했습니다. 수정판은 **열(channel)마다 또는 행(row)마다 다른 scale** 을 HW 에서 곱합니다.

| 항목 | 내용 |
|---|---|
| ISA | `CONFIG_ST` rs1 bit14 `per_channel_scale`, bit15 `per_row_scale` (둘은 동시 사용 불가) |
| | funct 32 `LOOP_WS_CONFIG_ADDR_SCALE`, funct 33 `LOOP_CONV_WS_CONFIG_ADDR_SCALE` : scale 벡터의 DRAM 주소 + 슬롯 번호 |
| | `MVOUT` rs2[57:53] `scale_buf_id` : 이번 mvout 이 쓸 슬롯 |
| 저장소 | `scale_buf` = 32 slot × 16 ch × 32 bit 레지스터 파일, 최대 512 채널 (`Scratchpad.scala:281`) |
| 적재 엔진 | `LoopMatmulLdScale` (`LoopMatmul.scala:420-476`) : LoopMatmul 과 LoopConv 가 공유 |
| SW API | 전역 `gemmini_per_channel_scale`, `gemmini_scale_addr`, `gemmini_per_row_scale`, `gemmini_row_scale_addr` (`gemmini.h:1365-1393`), `gemmini_loop_ws` / `gemmini_loop_conv_ws` 가 funct 32/33 자동 발행 |

**동작.** 세 단계로 나뉩니다.

```mermaid
sequenceDiagram
  participant SW as 소프트웨어
  participant LP as LoopMatmul / LoopConv
  participant LD as LdScale → DMA
  participant SB as scale_buf (32×16×fp32)
  participant ST as StoreController → AccumulatorScale
  SW->>LP: funct 32/33 (scale DRAM 주소, slot base)
  LP->>LD: 채널 16개 단위로 mvin (is_scale=1, slot=base+j)
  LD->>SB: slot j 에 fp32 16개 기록
  Note over LP: ldscale 완료 후에만 StC 시작
  LP->>ST: MVOUT (rs2.scale_buf_id = base+j)
  ST->>SB: slot 읽기 (per_channel: 벡터, per_row: 스칼라 1개)
  ST->>ST: lane 별 × scale_vec[col] 또는 × (acc_scale × row_scale)
```

1. **적재.** scale 벡터는 일반 `LOAD3` mvin 으로 읽어오되 주소에 `is_scale=1` 과 슬롯 번호를 실어 보냅니다. 이 비트는 DMA 요청·응답·`XactTracker`·`BeatMerger` 를 그대로 타고 가서, Scratchpad 가 응답을 받을 때 메모리 뱅크 대신 `scale_buf` 에 씁니다 (`Scratchpad.scala:458-475`).
2. **선택.** 각 mvout 요청은 `scale_buf_id` 를 들고 오며, Scratchpad 는 요청을 큐에 넣는 순간 해당 슬롯을 **스냅샷**합니다. per_channel 이면 16개 벡터 전체, per_row 이면 그중 `row_counter` 하위 비트로 고른 스칼라 하나입니다.
   ```scala
   // Scratchpad.scala:296-303
   when (write_dispatch_q.bits.per_channel_scale) {
     write_norm_q.io.enq.bits.scale_vec := scale_buf(write_dispatch_q.bits.scale_buf_id)
   }
   when (write_dispatch_q.bits.per_row_scale) {
     write_norm_q.io.enq.bits.row_scale :=
       scale_buf(write_dispatch_q.bits.scale_buf_id)(write_dispatch_q.bits.row_scale_sub)
   }
   ```
3. **곱셈.** `AccumulatorScale` 의 lane 별 곱셈기 입력이 `Mux(per_channel_scale, scale_vec(col), scalar_eff_scale)` 로 바뀝니다. per_row 는 공유 곱셈기 하나로 `acc_scale × row_scale` 을 만들어 기존 스칼라 자리에 넣으므로 lane 별 곱셈기는 늘지 않습니다 (`AccumulatorScale.scala:252-261, 358-364`).

슬롯 재사용 순서는 `ReservationStation` 이 보장합니다. scale 적재는 별도 의존성 공간을 가지며, 같은 슬롯을 읽는 store 가 끝나기 전에 그 슬롯을 덮어쓰는 load 는 발행되지 않습니다 (`ReservationStation.scala:89-101, 306-328, 469-498`).

### 4.6 fp32 max pooling

**무엇인가.** 기존 pooling 은 int8 비교만 했습니다. fp32 출력(4.3)과 pooling 을 함께 쓰면 비교 단위가 32 bit 가 되어야 하므로 store DMA 에 fp32 비교 lane 을 추가했습니다.

| 항목 | 내용 |
|---|---|
| ISA | 새 비트 없음. 기존 pooling 설정 + `output_as_float`/`is_fp` 가 함께 켜지면 자동 선택 |
| HW 파일 | `DMA.scala:662-685` (`fpMax`, `pooled_fp32`), `Scratchpad.scala:338-369` (-inf 패딩) |
| SW API | `gemmini_extended3_config_st` 의 pooling 인자 + `gemmini_with_output_as_float(...)`; 테스트 `bareMetalC/conv_with_pool_fp32.c`, `mvout_pool_fp32.c` |

**동작.** `StreamWriter` 가 데이터를 32 bit lane 으로 재해석해 `fpMax` 로 줄입니다. 부동소수점 유닛 없이 **부호 비트와 크기 비교만으로** 최댓값을 고르는 정수 비교기입니다 (NaN 은 들어오지 않는다고 가정).

```scala
// DMA.scala:670-675
def fpMax(a: UInt, b: UInt): UInt = {
  val a_gt = Mux(a(31) =/= b(31), b(31),            // 부호가 다르면 양수 쪽
             Mux(a(31), a(30,0) < b(30,0),           // 둘 다 음수면 크기 작은 쪽
                        a(30,0) > b(30,0)))          // 둘 다 양수면 크기 큰 쪽
  Mux(a_gt, a, b)
}
```

pooling 창이 feature map 바깥을 덮는 패딩 행은 int8 에서는 0 으로 채우지만, fp32 는 activation 이전 값이 음수일 수 있어 **-inf (`0xFF800000`)** 로 채웁니다 (`Scratchpad.scala:341-347`).

### 4.7 fp32 residual add (`resadd_fp`)

**무엇인가.** residual add(두 텐서의 원소별 합)는 원래 int8 입력 두 개를 accumulator 에서 더해 int8 로 내놓았습니다. 수정판은 **fp32 두 텐서를 더해 fp32 로** 내놓습니다. 연산 어레이는 쓰지 않고 accumulator 의 덧셈기만 사용합니다.

| 항목 | 내용 |
|---|---|
| ISA | `LOOP_WS` rs2 bit2 `is_resadd` (기존), **bit3 `resadd_fp`** (신규) |
| HW 파일 | `LoopMatmul.scala:67-73, 214-218, 248, 1300`, `AccumulatorMem.scala:70-111, 169`, `Scratchpad.scala:809-853` |
| SW API | 전역 `gemmini_resadd_fp` (`gemmini.h:1357`), `tiled_resadd_auto()` (`:6221`), `tiled_resadd_auto_irq()` (`:6294`) |

**동작.** resadd 는 LdA 가 A 를 accumulator 에 `accumulate=0` 으로 쓰고, LdB 가 B 를 같은 주소에 `accumulate=1` 로 써서 합을 만든 뒤 StC 가 내보내는 구조입니다 (`ex.io.req.bits.skip := is_resadd`). fp 버전은 (1) 원소 크기를 4 B 로, (2) LdB 의 쓰기 주소에 `is_fp=1` 을 실어, (3) accumulator 덧셈기가 int32 가 아닌 fp32 덧셈을 하도록 합니다.

```mermaid
flowchart LR
  A["DRAM A (fp32)"] -- "LdA, accumulate=0" --> ACC["Accumulator<br/>(32 bit cell)"]
  B["DRAM B (fp32)"] -- "LdB, accumulate=1, is_fp=1" --> ADD{"is_fp?"}
  ADD -- 0 --> I["뱅크별 int32 adder"]
  ADD -- 1 --> F["공유 fp32 adder<br/>(AddRecFN × DIM, 1개)"]
  I --> ACC
  F --> ACC
  ACC -- "StC, output_as_float=1, is_fp=1" --> C["DRAM C (fp32)"]
```

fp32 덧셈기는 뱅크마다 두지 않고 **하나만** 만들어 4개 뱅크가 선택기(mux)로 공유합니다. 32 bit accumulator 셀을 `Float(8,24)` 로 재해석해 hardfloat 라이브러리의 `AddRecFN` 으로 더합니다.

```scala
// Scratchpad.scala:839-850
acc_adders(i).io.in_sel(0) := bio.adder.valid && !bio.adder.is_fp   // 기존 int32 경로
...
fp_acc_adder match {
  case Some(fpa) =>
    fpa.io.in_sel(i) := bio.adder.valid && bio.adder.is_fp          // 공유 fp32 경로
    fpa.io.ina(i)    := bio.adder.op1
    fpa.io.inb(i)    := bio.adder.op2
    bio.adder.fp_sum := fpa.io.out
```

이 공유 fp32 덧셈기는 fp16 matmul(4.2)의 결과 누적에도 함께 쓰입니다 (`ExecuteController.scala:980`).
### 4.8 PWL(piecewise-linear) activation

**무엇인가.** 기존 activation 은 ReLU 와 (normalization 빌드에서만) GELU 근사 정도였습니다. BitNet 의 SiLU 와 YOLO 의 leaky-ReLU 를 CPU 로 빼면 각각 수십 ms 가 듭니다. 수정판은 **임의 함수를 12개 구간의 1차식 `y = m·x + c` 로 근사**하는 유닛을 mvout 경로에 넣었습니다. 계수 set 을 4개 상주시켜 레이어가 바뀔 때 재설정이 필요 없습니다.

| 항목 | 내용 |
|---|---|
| ISA | `ACT_PWL = 3` (IGELU(정수 GELU 근사) 코드 재사용. activation 필드가 2 bit 라 새 번호를 넣을 수 없음, `Activation.scala:12-24`) |
| | funct 34 `CONFIG_PWL`: rs1 = `breakpoint fp32[63:32] \| set[7:6] \| seg[5:2]`, rs2 = `slope fp32[63:32] \| intercept fp32[31:0]` — segment 하나당 1회 |
| | `CONFIG_ST` rs1[17:16] `pwl_set_id` |
| 파라미터 | `has_pwl=true, pwl_segments=12, pwl_sets=4` (`ConfigsMixed.scala:116-118`). segment 수는 정확도 노브 (SiLU 최대 근사 오차: 8 seg 0.014 → 12 seg 0.0089) |
| HW 파일 | `StoreController.scala:130-138, 300-305` (디코드), `Scratchpad.scala:95, 774` (전용 포트), `AccumulatorScale.scala` (`stagePwl`) |
| SW API | `gemmini_config_pwl(set, seg, bp, m, c)` (`gemmini.h:1441`), `gemmini_pwl_reissue()` (`:1459`, slice 재개 시 복원), `GEMMINI_PWL_SETS/SEGMENTS` (`:1432`) |

**동작.** 계수는 mvout 요청 큐에 싣기엔 너무 넓어(12 seg × 3 × 32 bit) `ScratchpadWriteMemIO.pwl_cfg` 라는 전용 포트로 `AccumulatorScale` 옆 레지스터 파일 `pwl_bp/pwl_m/pwl_c` 에 직접 씁니다. 평가는 scale 곱 이후, fp→int 변환 이전의 **실수 값 x** 에 대해 이뤄집니다.

```scala
// AccumulatorScale.scala (stagePwl)
def fpKey(b: UInt): SInt = (b ^ Mux(b(31), "h7fffffff".U(32.W), 0.U(32.W))).asSInt  // fp32 비트열을 정수 순서로
val en  = b.resp.act === Activation.PWL
val x_fn = b.full_data(i)(j).asTypeOf(UInt(32.W))
val seg = PopCount((1 until pwl_segments).map(s => fpKey(x_fn) > fpKey(bp(s))))     // 넘은 breakpoint 개수 = 구간 번호
val fma = Module(new MulAddRecFN(scaleExpW, scaleSigW))
fma.io.a := recFNFromFN(scaleExpW, scaleSigW, mm(seg))
fma.io.b := recFNFromFN(scaleExpW, scaleSigW, x_fn)
fma.io.c := recFNFromFN(scaleExpW, scaleSigW, cc(seg))
o.full_data(i)(j) := Mux(en, fNFromRecFN(..., fma.io.out).asSInt, x_fn.asSInt)
```

구간 선택은 FPU 비교기 대신 "fp32 비트열에 XOR 를 걸어 정수 비교가 가능하게" 만든 뒤 넘은 breakpoint 개수를 세는 방식입니다(segment 0 의 breakpoint 는 -∞). lane 마다 곱셈-덧셈기(FMA, `m·x + c` 를 한 번에 계산) 하나만 있으므로 segment 를 늘려도 비교기와 mux 만 늘어납니다. 계수 레지스터는 mvout 요청에 복사되지 않고 실행 시점의 값이 그대로 읽히므로, slice 가 바뀐 뒤에는 `gemmini_pwl_reissue()` 로 복원해야 합니다 (`gemmini.h:1420-1428`).

### 4.9 A-transpose

**무엇인가.** Aᵀ·B 를 계산할 때 기존에는 `MeshWithDelays` 안의 `AlwaysOutTransposer` 가 A 를 전치했습니다. mesh 가 사라지면서 이 경로도 사라졌고, 대신 `ExecuteController` 안에 **DIM×DIM 레지스터 파일 `xt_mem`** 을 두었습니다.

| 항목 | 내용 |
|---|---|
| ISA | 변경 없음 (`CONFIG_EX` rs1 bit8 `a_transpose`, bit9 `b_transpose`) |
| HW 파일 | `ExecuteController.scala:843-849, 901-911`; `Transposer.scala` 는 미사용 코드로 남음 |
| SW API | `gemmini_extended3_config_ex(..., A_transpose, B_transpose, ...)` (`gemmini.h:1539`), `tiled_matmul(..., transpose_A, transpose_B, ...)` |

**동작.** `a_transpose` 가 켜지면 가중치 preload 단계에서 A 도 함께 읽어 `xt_mem(xt_cnt) := dataA` 로 행 단위로 채웁니다(이때 어레이에는 A=0 을 보냅니다). compute 단계에서는 `xt_mem` 의 **열** `xt_cnt` 를 꺼내 어레이에 넣습니다. 열 = Aᵀ 의 행이므로 전치가 됩니다. 채우는 시간은 preload 창에 숨겨집니다.

```scala
// ExecuteController.scala:843-849, 910
val xt_mem = Reg(Vec(block_size, Vec(block_size, inputType)))
val xt_cnt = RegInit(0.U(log2Up(block_size).W))
val xt_fire = cntl.a_transpose && wontolic.io.a.fire
when (xt_fire) {
  when (cntl.perform_single_preload) { xt_mem(xt_cnt) := dataA }   // preload 중 채움
  xt_cnt := wrappingAdd(xt_cnt, 1.U, block_size.U)
}
val xt_row = VecInit(xt_mem.map(_(xt_cnt)))                        // 열 xt_cnt = Aᵀ 의 행
wontolic.io.a.bits := Mux(cntl.a_transpose, xt_row.asTypeOf(Vec(meshColumns, inputType)), dataA ...)
```

B-transpose 는 lane 구조 덕분에 버퍼가 필요 없습니다 (4.1). preload 와 compute 를 겹치는 최적화는 a_transpose 일 때 꺼지고, 타일은 DIM 꽉 찬 크기여야 합니다.

### 4.10 fusion 노브 (stride override)

**무엇인가.** conv 의 입력/출력 **pixel stride 를 채널 수보다 크게** 주면, 채널이 가장 안쪽 축인(NHWC) 더 넓은 텐서에서 채널 일부만 제자리에서 읽거나(crop 복사 생략), 여러 레이어 출력을 이어 붙인(concat) 버퍼의 자기 자리에 conv 결과를 바로 쓸 수(concat 복사 생략) 있습니다. HW 는 upstream 의 `LOOP_CONV_WS_CONFIG_4` in/out stride 필드를 그대로 쓰고, 원소 크기(1 B / 4 B)만 곱해 줍니다. 노브는 소프트웨어 전역 변수 두 개입니다.

| 항목 | 내용 |
|---|---|
| ISA | 새 비트 없음 (`LOOP_CONV_WS_CONFIG_4` rs2: in_stride[63:48], weight_stride[47:32], out_stride[31:16]) |
| HW 파일 | `LoopConv.scala:291-295` (입력 주소), `:916-921` (출력 주소) |
| SW API | `gemmini_conv_in_stride_override`, `gemmini_conv_out_stride_override` (`gemmini.h:1474-1481`); `tiled_conv_auto` / `tiled_conv_auto_irq` 가 소비 (`:5200-5201, 5669-5670`) |

```c
// gemmini.h:5200-5201
int in_stride  = gemmini_conv_in_stride_override  ? (int)gemmini_conv_in_stride_override  : in_channels;
int out_stride = gemmini_conv_out_stride_override ? (int)gemmini_conv_out_stride_override : out_channels;
```
```scala
// LoopConv.scala:916  (출력 주소)
((b*out_row_dim*out_col_dim +& orow*out_col_dim +& ocol) * out_stride +& och) * out_elem_bytes
```

ncnn 통합 코드(`npu_gemmini.cpp`, `convolution_riscv.cpp`)가 Concat/Crop 레이어를 만나면 이 두 변수를 설정합니다.

### 4.11 GEMV(행렬 × 벡터) loop (funct 23~28) — 폐기 (소스에만 존재)

`GemvLoopMatmul.scala`(1207줄)는 `LoopMatmul` 을 복제해 (1) 결과 C 를 accumulator 가 아니라 **scratchpad 뱅크에 직접 쓰고** 다음 matmul 의 A 로 쓰는 `c_ex_spad_id` 모드, (2) B 를 `i==0` 에서만 preload 하는 M=1 특화를 넣은 것입니다. ISA 번호(23~28)와 SW 래퍼 `gemv_auto()` (`gemmini.h:2718`) 도 있습니다. 그러나 이 시도는 **폐기**되었습니다. `Controller.scala:789-794` 의 인스턴스화가 주석 처리되어 현재 빌드에는 들어 있지 않고, 워크로드도 호출하지 않습니다. 이 funct 가 ReservationStation 에 도달하면 `assert(is_load || is_store || is_ex)` 에 걸립니다.
## 5. 스케줄링 기능 (여러 모델이 NPU 를 나눠 쓰기 위한 수정)

기존 Gemmini 는 명령을 들어온 순서대로 처리하는 **단일 FIFO** 이고, 완료를 알려주는 수단은 CPU 가 `fence` 로 멈춰서 기다리는 것뿐이었습니다. 여러 프로세스(모델)가 동시에 NPU 를 쓰려면 다음이 필요합니다.

1. 작업이 끝났을 때 CPU 를 깨워 주는 **인터럽트**
2. 프로세스별로 명령을 따로 쌓아 두고, **우선순위(마감)** 에 따라 꺼내 쓰는 큐
3. 한 모델의 긴 작업을 잘라서 다른 모델이 끼어들 수 있게 하는 **slice**
4. 죽은 프로세스의 명령을 버리고 자원을 회수하는 **ABORT**

### 5.0 전체 명령 흐름

```mermaid
flowchart TB
  subgraph CPU["RISC-V core (Rocket)"]
    CMD["RoCC 명령<br/>(satp.ppn = 프로세스 식별자)"]
  end
  CMD --> DEC{"port bypass?<br/>CLEAR·IRQ_STATUS·RANK_SET·RANK_CTL"}
  DEC -- "예: 포트에서 즉시 처리" --> REG["bank 상태 레지스터 8개<br/>IRQ 카운터"]
  DEC -- "아니오" --> ROUTE["라우팅: satp.ppn 과<br/>일치하는 bank 찾기"]
  ROUTE --> POOL["공유 명령 pool (2048 entry)<br/>bank 0~7 chain + default chain"]
  POOL --> SEL["slice 경계 selector<br/>class → rank → 순서로 최솟값 선택<br/>COMPLETE 를 만날 때까지 한 chain 고정"]
  SEL --> LC["LoopConv 언롤러"] --> LM["LoopMatmul 언롤러"] --> RS["ReservationStation<br/>(ld / ex / st 큐)"]
  RS --> LDC["Load ctrl"] & EXC["Execute ctrl"] & STC["Store ctrl"]
  RS -- "COMPLETE 은퇴" --> IRQ["bank 별 IRQ pending 카운터"] --> INT["io.interrupt"]
  style POOL fill:#fff3cd,stroke:#b8860b
  style SEL fill:#fff3cd,stroke:#b8860b
  style IRQ fill:#fff3cd,stroke:#b8860b
  style REG fill:#fff3cd,stroke:#b8860b
```

노란 블록이 새로 추가된 부분입니다 (`Controller.scala:133-1105`). 기존의 2-entry `raw_cmd_q` 가 2048-entry 공유 pool 로 바뀌었고, pool 에서 어느 chain 을 꺼낼지 고르는 selector 가 생겼습니다. `RANK_SET` 을 한 번도 안 쓰면 모든 명령이 default chain 으로 가므로 **기존 바이너리는 그대로 동작**합니다 (`Controller.scala:160-162`).

### 5.1 완료 인터럽트 (COMPLETE / CLEAR / IRQ_STATUS)

**무엇인가.** 소프트웨어가 명령 열 끝에 `COMPLETE` 를 붙이면, 그 앞의 모든 store 가 DRAM 까지 도달한 시점에 HW 가 **RoCC 인터럽트**를 올립니다. CPU 는 `fence` 로 바쁘게 기다리는 대신 잠들 수 있고, 커널은 어느 프로세스의 작업이 끝났는지 bank 번호로 알 수 있습니다.

| 항목 | 내용 |
|---|---|
| ISA | funct 29 `COMPLETE` (rs1[0] = hold 해제), funct 30 `CLEAR` (legacy 카운터 1 감소), funct 36 `IRQ_STATUS` (결과를 rd 로 반환, 읽으면서 카운터 초기화) |
| rd 레이아웃 | `rank_err[63] \| err_bank[62:60] \| err_reason[59:58] \| bank_sat[57] \| pool_leak[56] \| bank_cnt 4b×8 [55:24] \| legacy_cnt[23:16] \| svc_cyc/64 [15:0]` (`Controller.scala:1084-1098`) |
| HW 파일 | `ReservationStation.scala:411-435, 585-640`, `Controller.scala:978-1105` |
| SW API | `gemmini_complete_irq()` (`gemmini.h:1210`), `gemmini_irq_status()` (`:1257`) + 디코드 매크로 `GEMMINI_IRQ_*` (`:1249-1256`), `*_auto_irq()` 연산 래퍼 9종 (아래) |

**동작.**

```mermaid
sequenceDiagram
  participant App as 앱 (user)
  participant RS as ReservationStation
  participant Ctl as Controller IRQ 블록
  participant K as 커널 IRQ 핸들러
  App->>RS: mvin… matmul… mvout…, COMPLETE
  Note over RS: COMPLETE 은 store 큐에 들어가고<br/>앞선 모든 store 의 완료(DMA 응답)에 의존
  RS->>RS: 의존성 해소 && writer_busy==0 → 은퇴
  RS->>Ctl: complete_cmd + complete_cmd_bank
  Ctl->>Ctl: bank_irq_pending[bank]++
  Ctl-->>K: io.interrupt (카운터가 0 이 될 때까지 유지)
  K->>Ctl: IRQ_STATUS (읽는 동시에 0 으로)
  Ctl-->>K: rd = 어느 bank 가 몇 번 끝났는지
```

`COMPLETE` 는 컨트롤러로 발행되지 않고 ReservationStation 안에서 "은퇴(retire)" 합니다. 즉 할 일 없이 큐에서 빠지는 것이 처리의 전부입니다. 다른 명령과 달리 같은 큐 의존성이 **실제 완료(`io.completed`)** 로만 풀리고, `writer_busy`(Scratchpad 쓰기 큐에 남은 것 + DRAM 쓰기 완료 응답 대기)가 0 이어야 은퇴하므로, 인터럽트 시점에는 결과가 DRAM 에 있음이 보장됩니다.

```scala
// Controller.scala:1056-1066, 1105
for (i <- 0 until rank_bank_entries) {
  val inc = complete_cmd_fire && complete_cmd_bank === i.U
  val saturated = bank_irq_pending(i) === 15.U
  when (irqstat_fire) { bank_irq_pending(i) := Mux(inc, 1.U, 0.U) }   // 읽으면서 초기화, 같은 사이클 COMPLETE 는 1 로 남김
  .elsewhen (inc && !saturated) { bank_irq_pending(i) := bank_irq_pending(i) + 1.U }
  when (inc && saturated) { bank_sat_sticky := true.B }
}
io.interrupt := legacy_irq_pending =/= 0.U || bank_irq_pending.map(_ =/= 0.U).reduce(_ || _)
```

**`_irq` 연산 래퍼.** 기존 `tiled_*_auto()` 와 같은 인자를 받고, 연산 끝(그리고 slice 경계마다) `COMPLETE` 를 발행하는 버전입니다.

| 래퍼 | 줄 | 대응 원본 |
|---|---|---|
| `tiled_matmul_auto_irq` | `gemmini.h:3057` | `tiled_matmul_auto` |
| `ternary_gemm_auto_irq` | `:2931` | ternary(int2 weight) matmul |
| `tiled_conv_auto_irq` / `tiled_conv_stride_auto_irq` | `:5651` / `:5455` | `tiled_conv_auto` |
| `tiled_conv_downsample_irq` | `:5696` | `tiled_conv_downsample` |
| `tiled_conv_dw_auto_irq` | `:5757` | depthwise conv |
| `tiled_resadd_auto_irq` / `tiled_resadd_stride_auto_irq` | `:6294` / `:6238` | `tiled_resadd_auto` |
| `tiled_global_average_auto_irq` | `:6422` | global average pool |
| `tiled_matmul_nn_auto_irq`, `tiled_matmul_nn_stride_auto_irq` | `gemmini_nn.h` | `tiled_matmul_nn_*` |

### 5.2 명령 간 배리어 (FENCE)

**무엇인가.** 기존 ReservationStation 은 scratchpad/accumulator **주소가 겹치는** 명령 사이의 순서만 지켰습니다. "앞의 모든 명령이 끝난 뒤 시작" 을 강제하는 명령은 없었습니다. `FENCE` 가 그 역할입니다.

| 항목 | 내용 |
|---|---|
| ISA | funct 31 `FENCE`, rs1=rs2=0 |
| HW 파일 | `ReservationStation.scala:436-451, 462-466, 485-491, 601` |
| SW API | `gemmini_fence_hw()` (`gemmini.h:1201`). 기존 `gemmini_fence()` 는 CPU 측 `fence` 그대로 |

**동작.** 할당 시점에 ld/ex/st 세 큐의 **모든 유효 entry** 를 의존성으로 등록하고, 이후 들어오는 load/ex 는 주소와 무관하게 유효한 FENCE 에 의존하도록 했습니다. COMPLETE 와 같이 컨트롤러로 나가지 않고 `writer_busy==0` 일 때 은퇴합니다. rank selector 에서는 "경계 중립" 명령으로 취급되어 `COMPLETE, FENCE` 순서로 와도 slice 경계가 유지됩니다 (`Controller.scala:758-773`).

```scala
// ReservationStation.scala:436-451 (요약)
}.elsewhen (is_fence_cmd) {
  new_entry.deps_ld := VecInit(entries_ld.zipWithIndex.map { case (e, i) =>
    e.valid && !ldq_invalidating_on_issue(i) })
  new_entry.deps_ex := VecInit(entries_ex.map(_.valid))
  new_entry.deps_st := VecInit(entries_st.zipWithIndex.map { case (e, i) =>
    e.valid && !stq_invalidating_on_issue(i) })
}
```

### 5.3 Rank queue + 시작 시각 (RANK_SET / RANK_CTL)

**무엇인가.** 프로세스마다 명령을 따로 쌓는 **bank** 를 8개 두고, 각 bank 에 **rank(절대 마감 시각)** 와 **eligibility(이 시각 전에는 꺼내지 말 것)** 를 붙입니다. HW 는 매 slice 경계마다 가장 급한 bank 를 골라 그 chain 의 명령을 꺼냅니다. 커널의 스케줄러가 `RANK_SET` 으로 bank 를 배정합니다.

| 항목 | 내용 |
|---|---|
| ISA | funct 37 `RANK_SET`: rs1 = satp 키(0 이면 발행자 자신), rs2 = `strict[63] \| hold[62] \| elig_delta[61:36] \| bank_id[35:32] \| rank[31:0]` |
| | funct 38 `RANK_CTL` (S-mode, 즉 커널 권한 전용): rs2 = `quota[27:16] \| bank_id[7:4] \| op[1:0]`, op1 ABORT · op2 SET_QUOTA · op3 SET_ELIG |
| rank 단위 | 절대 마감 시각을 ns ≫ 10 (약 1.024 µs 단위) 으로 표현. 카운터가 한 바퀴 돌아도 맞게 비교(wrap-around 안전). `0xFFFF_FFFF` = 마감 없음(best-effort) |
| 저장 구조 | `pool_data` Mem(2048) + `pool_next` 연결 리스트(chain), chain 9개(bank 8 + default), bank 상태 레지스터 `bank_valid/open/ppn/rank/inf/seq/elig/strict/hold` (`Controller.scala:172-335, 499-520`) |
| SW API | `gemmini_rank_set(satp_key, bank, rank)` (`gemmini.h:1229`), `gemmini_rank_ctl_abort(bank)` (`:1236`). strict/elig/hold 비트는 커널(`nv_scheduler`)이 직접 발행 |

**동작.**

```mermaid
flowchart LR
  subgraph IN["명령 도착"]
    A["satp.ppn == bank[i].ppn ?"]
  end
  A -- hit --> B0["bank i chain"]
  A -- miss --> BD["default chain (class 2)"]
  subgraph SEL["selector (slice 경계마다 선택)"]
    direction TB
    C0["class 0: 마감 있음<br/>→ rank 작은 순"]
    C1["class 1: best-effort<br/>→ 도착 순(seq)"]
    C2["class 2: default chain"]
    C3["class 3: 아직 eligible 아님(soft)"]
    C0 --> C1 --> C2 --> C3
  end
  B0 --> SEL
  BD --> SEL
  SEL --> OUT["선택된 chain 을<br/>COMPLETE 까지 고정 fetch"]
```

1. **라우팅.** 명령은 RoCC 포트의 `satp.ppn`(페이지 테이블 루트 = 프로세스 식별자)으로 bank 를 찾습니다. 프로세스가 중간에 선점돼도 다른 프로세스의 bank 로 명령이 섞여 들어갈 수 없습니다. 일치하는 bank 가 없으면 default chain 입니다 (`Controller.scala:536-540`).
2. **slice.** `RANK_SET` 으로 bank 가 열리고(`bank_open=1`), 그 bank 로 `COMPLETE` 가 들어오면 닫힙니다. 열린 bank 에 다시 `RANK_SET` 하면 거절되고 `rank_err` 가 켜집니다.
3. **선택.** 후보 bank 를 (class, rank, 도착 순서) 의 사전식 최솟값으로 고릅니다. 한 번 고르면 그 chain 에서 `COMPLETE` 가 fetch 될 때까지 다른 chain 으로 바꾸지 않습니다. 즉 **선점 단위는 slice** 입니다.
   ```scala
   // Controller.scala:616-622
   def candMin(a: RankCand, b: RankCand): RankCand = {
     val a_wins = a.valid && (!b.valid ||
       (a.cls < b.cls) ||
       (a.cls === b.cls && a.cls === 0.U && a.rank =/= b.rank && rankLt(a.rank, b.rank)) ||
       (a.cls === b.cls && (a.cls =/= 0.U || a.rank === b.rank) && seqOlder(a.seq, b.seq)))
     Mux(a_wins, a, b)
   }
   ```
4. **시작 시각(eligibility).** HW 에 자유 실행 카운터 `now_ctr`(42 bit) 가 있고 상위 32 bit 가 µs 단위 시간입니다. `RANK_SET` 의 `elig_delta` 는 "지금부터 몇 µs 뒤부터 꺼내도 됨" 이고 도착 즉시 절대 시각으로 찍힙니다. 그 전에는 `strict=1` 이면 후보에서 **제외**(일정 시각 전 실행을 막아 대역폭을 제한), `strict=0` 이면 class 3 으로 **강등**되어 다른 일이 없을 때만 실행됩니다 (`Controller.scala:325-330, 641-644`).
   ```scala
   // Controller.scala:641-644
   val soft_held = !elig_ok(i) && !bank_strict(i) && hold_any
   c.valid := ch_count(i) =/= 0.U && !bank_aborting(i) && (elig_ok(i) || !bank_strict(i)) && !soft_held
   c.cls   := Mux(!elig_ok(i), 3.U, Mux(bank_inf(i), 1.U, 0.U))
   ```
5. **quota.** chain 하나에 쌓일 수 있는 명령 수 상한입니다. 넘으면 `io.cmd.ready` 를 내려 발행자를 막습니다. 리셋값은 pool 깊이(2048) 이고 `SET_QUOTA` 로 바꿀 수 있습니다 (`Controller.scala:173-190, 541-548`).

### 5.4 slice 선점 (소프트웨어 측 자르기와 재개)

**무엇인가.** HW 는 실행 중인 slice 를 중간에 끊지 않습니다. 대신 **소프트웨어가 긴 연산을 적당한 크기로 잘라 `COMPLETE` 를 끼워 넣고**, 그때마다 커널에 양보(yield)합니다. 다음 slice 를 시작할 때는 HW 의 CONFIG 상태가 다른 모델에 의해 바뀌었을 수 있으므로 전부 다시 설정합니다.

| 항목 | 내용 |
|---|---|
| ISA | 새 명령 없음. `COMPLETE` 로 slice 끝을 표시 |
| 자르기 기준 | 명령 수(`GEMMINI_SLICE_LIMIT` 400 − tail) 또는 예측 시간(커널이 준 budget) 초과 시, 출력 타일이 완성되는 지점에서 |
| 커널 연동 | `syscall(456, model_id, DEV_NPU, …)` → 반환값에 다음 slice 의 credit(허용 명령 수)·budget(허용 시간) |
| SW 파일 | `gemmini.h:2177-2305` (matmul), `:4453-4653` (conv), `:6082-6098` (resadd), `gemmini_ws_slice_yield_npu()` (`:410-443`) |

```mermaid
sequenceDiagram
  participant T as tiled_matmul (앱)
  participant HW as Gemmini
  participant K as 커널 스케줄러
  loop 출력 타일마다
    T->>HW: mvin / compute / mvout …
    T->>T: 명령 수·예측 시간이 한도 초과?
  end
  T->>HW: COMPLETE (slice 끝)
  T->>K: syscall 456 (sleep & wait)
  HW-->>K: 인터럽트 (bank 완료)
  K->>HW: RANK_SET (다음에 돌 모델의 bank)
  K-->>T: 재개 (credit, budget 반환)
  T->>HW: config_ex / config_st / config_ld ×3 / PWL 재발행
  Note over T: 2 iteration 동안 scratchpad 재사용 금지<br/>(다른 모델이 덮어썼을 수 있음)
```

```c
// gemmini.h:2191-2200
const bool __cut_rocc =
    (gemmini_ws_rocc_get() - gemmini_ws_slice_rocc_base) + __rocc_ahead >= __rocc_lim;
const bool __cut_time = gemmini_ws_slice_cost_fs + gemmini_op_qcall_fs
        + gemmini_op_qnext_fs >= gemmini_slice_budget_fs;
const bool slice_end =
    dataflow == WEIGHT_STATIONARY && output_complete &&
    (__cut_rocc || __cut_cred || __cut_time) && !last;
```

명령 수는 `ROCC_INSTRUCTION_RS1_RS2` 매크로 안에서 전수 집계되고(`gemmini.h:1172-1190`), 예측 시간은 `loop_ws`/`loop_conv_ws` 인자로부터 계산하는 비용 모델(`gemmini_cost_*_fs`, `:859` 이하)이 제공합니다. 재개 시 복원 목록은 `gemmini.h:2258-2305` 에 있습니다: `config_ex`, `config_st`, `config_ld`(A/B/D), PWL 계수(`gemmini_pwl_reissue`), SOFTMAX 용 norm config.

### 5.5 HOLD / ABORT

**HOLD.** `RANK_SET rs2[62]`. 어느 bank 에 hold 가 걸려 있으면, **아직 eligible 하지 않고 strict 도 아닌 bank** 는 후보에서 빠집니다. 즉 "급한 작업이 곧 올 예정이니 느긋한 작업으로 빈 시간을 채우지 말라" 는 신호입니다. 같은 프로세스의 `COMPLETE rs1[0]=1`, 해당 bank `ABORT`, 또는 hold 비트 없는 새 `RANK_SET` 으로 풀립니다 (`Controller.scala:230-253, 399-409, 553-569`). 현재 `gemmini.h` 는 hold 를 설정하지 않으며 커널만 사용합니다.

**ABORT.** `RANK_CTL op1`. 프로세스가 slice 중간에 죽으면 그 bank 의 chain 에 남은 명령은 영원히 fetch 되지 않고 pool 을 점유합니다. ABORT 는 (1) bank 를 `aborting` 으로 표시해 새 명령이 들어오지 못하게 하고, (2) fetch 가 없는 사이클마다 chain 의 entry 를 하나씩 꺼내 **실행하지 않고** free list(빈 칸 목록)로 돌려보내고, (3) 비어지면 bank 를 무효화합니다. selector 가 그 bank 에 고정돼 있었다면 즉시 다시 고릅니다 (`Controller.scala:446-457, 661-676, 693-703`).

```scala
// Controller.scala:696-703
val walk_pending = bank_aborting.asUInt.orR
val walk_ch = PriorityEncoder(bank_aborting)
val walk_pop = walk_pending && !deq_fire && ch_count(walk_ch) =/= 0.U
when (walk_pop) { ch_head(walk_ch) := pool_next(ch_head(walk_ch)) }     // 실행 없이 버림
when (walk_pending && !deq_fire && ch_count(walk_ch) === 0.U) {
  bank_aborting(walk_ch) := false.B
  bank_valid(walk_ch) := false.B                                          // 디스크립터 재사용 가능
}
```

버린 slice 에 대한 완료 인터럽트는 발생하지 않습니다. 반쯤 fetch 된 slice 가 CONFIG 상태를 망쳤을 가능성은 5.4 의 "재개 시 전부 재설정" 규약이 흡수합니다.

> **코드와 주석이 다른 곳 (문서화 시 주의).**
> - `GemminiISA.scala:81-87` 의 `IRQ_STATUS` rd 레이아웃 주석은 옛 2 bit 카운터 기준이고, 실제 구현은 bank 당 4 bit (`Controller.scala:1084-1098`)입니다.
> - `GemminiISA.scala:96` 은 `elig_delta[62:36]` 이라 적혀 있지만 bit 62 가 HOLD 로 바뀌어 실제는 `[61:36]` 입니다. `RANK_CTL op3`(SET_ELIG) 도 ISA 주석에 없습니다.
> - quota 리셋값 주석 272 는 옛 값이고 현재 리셋값은 2048 입니다.
> - `bareMetalC/rank_*.c` 테스트가 쓰는 `gemmini_rank_set_elig()`/`gemmini_rank_ctl_set_quota()` 는 현재 `gemmini.h` 에 없습니다 (백업 헤더에만 존재).
---

## 6. ISA 요약표

### 신규 funct (RoCC `custom3`)

| funct | 이름 | rs1 | rs2 | 처리 위치 | 절 |
|---|---|---|---|---|---|
| 23~28 | `GEMV_LOOP_WS*` | LOOP_WS 와 동일 구조 | | (폐기, 미연결) | 4.11 |
| 29 | `COMPLETE` | [0] hold 해제 | 0 | ReservationStation store 큐에서 은퇴 → IRQ | 5.1 |
| 30 | `CLEAR` | [0]=0: legacy 카운터 −1 | | RoCC 포트 | 5.1 |
| 31 | `FENCE` | 0 | 0 | ReservationStation (전체 대기) | 5.2 |
| 32 | `LOOP_WS_CONFIG_ADDR_SCALE` | per-channel scale DRAM 주소 | row scale 주소 \| slot base[63:59] | LoopMatmul | 4.5 |
| 33 | `LOOP_CONV_WS_CONFIG_ADDR_SCALE` | scale DRAM 주소 | slot base[4:0] \| oaf[8] \| is_fp[9] \| pwl_set[11:10] \| input_scale[63:32] | LoopConv | 4.4, 4.5, 4.8 |
| 34 | `CONFIG_PWL` | bp fp32[63:32] \| set[7:6] \| seg[5:2] | slope[63:32] \| intercept[31:0] | StoreController → AccumulatorScale | 4.8 |
| 35 | `SLICE_TIER` | | | RoCC 포트, **no-op** (호환용) | — |
| 36 | `IRQ_STATUS` | | | RoCC 포트, rd 반환 + 카운터 초기화 | 5.1 |
| 37 | `RANK_SET` | satp 키 (0 = 자신) | strict[63] \| hold[62] \| elig[61:36] \| bank[35:32] \| rank[31:0] | RoCC 포트 | 5.3, 5.5 |
| 38 | `RANK_CTL` (커널 전용) | | quota[27:16] \| bank[7:4] \| op[1:0] (1 ABORT, 2 SET_QUOTA, 3 SET_ELIG) | RoCC 포트 | 5.3, 5.5 |

### 기존 명령에 추가된 비트

| 명령 | 비트 | 이름 | 절 |
|---|---|---|---|
| `CONFIG_LD` rs1 | 5 | `is_fp` (fp16, DRAM 1행 → spad 2행) | 4.2 |
| `CONFIG_LD` rs1 | 6 | `is_fp_mvin` (fp32 → int8 양자화) | 4.4 |
| `CONFIG_EX` rs1 | 10 | `is_fp` (fp 연산 유닛 사용) | 4.2 |
| `CONFIG_ST` rs1 | 12 | `output_as_float` | 4.3 |
| `CONFIG_ST` rs1 | 13 | `is_fp` (acc 내용이 fp32) | 4.3, 4.7 |
| `CONFIG_ST` rs1 | 14 / 15 | `per_channel_scale` / `per_row_scale` | 4.5 |
| `CONFIG_ST` rs1 | 17:16 | `pwl_set_id` | 4.8 |
| `MVOUT` rs2 | 57:53 | `scale_buf_id` | 4.5 |
| `PRELOAD`/`COMPUTE` rs2 | 63 | `is_mpgemm` | 4.1 |
| `LOOP_WS` rs1 | 20 / 21 | `is_mpgemm` / `is_fp` | 4.1, 4.2 |
| `LOOP_WS` rs2 | 3 | `resadd_fp` | 4.7 |
| `LOOP_CONV_WS` rs1 | 7 / 20 | `full_c` / `input_fp32` | 4.3, 4.4 |
| activation 필드 | 값 3 | `ACT_PWL` (IGELU 코드 재사용) | 4.8 |

---

## 7. 소프트웨어 (gemmini-rocc-tests) 변경

### 7.1 `include/gemmini.h` 의 계층

```mermaid
flowchart TB
  APP["워크로드 (ncnn / bitnet.cpp 통합 코드)"] --> L3
  L3["연산 래퍼<br/>tiled_matmul_auto(_irq), tiled_conv_auto(_irq), ternary_gemm_auto, tiled_matmul_auto_fp,<br/>tiled_resadd_auto(_irq), tiled_global_average_auto(_irq)"] --> L2
  L2["타일 FSM + slice 자르기<br/>tiled_matmul_outer / tiled_conv / tiled_resadd<br/>(명령 수·예측 시간으로 COMPLETE 삽입, syscall 456 yield, 재개 시 재설정)"] --> L1
  L1["명령 매크로<br/>gemmini_loop_ws / gemmini_loop_conv_ws / gemmini_extended*_config_{ld,ex,st}<br/>gemmini_config_pwl / gemmini_complete_irq / gemmini_fence_hw / gemmini_rank_set"] --> L0
  L0["ROCC_INSTRUCTION_RS1_RS2 (명령 수 전수 집계 포함)"]
```

| 영역 | 주요 심볼 (줄) | 설명 |
|---|---|---|
| 데이터 형식 전역 노브 | `gemmini_is_fp` (1313), `gemmini_conv_full_c` (1320), `gemmini_force_output_as_float` (1343), `gemmini_resadd_fp` (1357), `gemmini_per_channel_scale`/`gemmini_scale_addr` (1365-1368), `gemmini_per_row_scale` (1390), `gemmini_pwl_set` (1398), `gemmini_conv_input_fp32`/`_scale` (1470-1472), `gemmini_conv_in/out_stride_override` (1474-1481) | 연산 래퍼 호출 전에 설정하면 config 명령 비트로 pack 됨 |
| config 명령 | `gemmini_extended3_config_ex` (1539), `gemmini_extended5_config_ld` (1553), `gemmini_config_ld_fp_mvin` (1575), `gemmini_extended3_config_st` (1578), `gemmini_extended_config_st_float` (1590), `gemmini_config_pwl` (1441), `gemmini_pwl_reissue` (1459) | §4 의 신규 비트를 채움 |
| 루프 명령 | `gemmini_loop_ws` (1658), `gemmini_loop_conv_ws` (1682), `gemmini_gemv_loop_ws` (1670) | funct 32/33 (scale 주소) 자동 발행 |
| 스케줄링 | `gemmini_complete_irq` (1210), `gemmini_clear` (1192), `gemmini_fence_hw` (1201), `gemmini_irq_status` (1257) + `GEMMINI_IRQ_*` 매크로, `gemmini_rank_set` (1229), `gemmini_rank_ctl_abort` (1236), `gemmini_slice_tier` (1220, no-op) | §5 |
| slice 계약 | `GEMMINI_SLICE_LIMIT` 400 (340), `GEMMINI_SLICE_TAIL` (310), `gemmini_ws_slice_yield_npu` (410), `gemmini_ws_sched_yield_app` (657), `gemmini_ws_rocc_get/reset` (365-371) | 커널과의 slice 길이·yield 규약 |
| 비용 모델·계측 | `gemmini_cost_{matmul,conv,dwconv,resadd}_fs`, `gemmini_ws_dma_req_fs` (859~), `gemmini_ws_slice_cost_snapshot` (1112), `gemmini_klog_*`, `gemmini_cvf_*` | `loop_ws` 인자로 slice 실행 시간을 예측해 자르기 기준으로 사용. 연구용 계측 포함 |
| 연산 래퍼 | `tiled_matmul` (2583), `tiled_matmul_auto` (3185), `tiled_matmul_auto_irq` (3057), `ternary_gemm_auto` (2817), `gemv_auto` (2718), `tiled_conv_auto` (5182), `tiled_conv_auto_irq` (5651), `tiled_resadd_auto` (6221), `tiled_global_average_auto_irq` (6422) | 새 인자: `is_mpgemm`, `irq_enable`, `output_as_float`, `a_fp32`, `transpose_*` |

fp16 전용 래퍼 `tiled_matmul_auto_fp`, `tiled_resadd_auto_fp` 는 `include/gemmini_merged.h` (97-157) 에 있습니다.

### 7.2 기타 파일

| 파일 | 변경 |
|---|---|
| `include/gemmini_params.h` | `BANK_ROWS 4096→8192`, `ACC_ROWS 1024→4096` (512/256 KB), `ACC_READ_FULL_WIDTH` 정의 |
| `include/gemmini_nn.h` | `tiled_matmul_nn_auto_irq`, `tiled_matmul_nn_stride_auto_irq` 추가 |
| `bareMetalC/Makefile` | `-march=rv64gc → rv64gcv` (RISC-V 벡터 확장 RVV 사용), 테스트 약 80개 추가 |
| `bareMetalC/*.c` (신규) | 데이터 형식: `gemm_fp_*`, `gemm_ternary_fp_mix`, `gemm_per_channel`, `gemm_per_row`, `gemm_pwl*`, `conv_fp32_*`, `conv_full_c`, `conv_with_pool_fp32`, `resadd_fp*`, `mpgemm*` … / 스케줄링: `rank_be`, `rank_elig`, `rank_elig_soft`, `rank_quota`, `conv_irq_repro*`, `dualq_*` |

> Makefile 에 적힌 `rank_order`, `rank_wedge`, `rank_chain` 소스는 디렉터리에 없고, `rank_*.c` 가 호출하는 `gemmini_rank_set_elig()`/`gemmini_rank_ctl_set_quota()` 는 현재 `gemmini.h` 에 없습니다 (백업 헤더 `gemmini.h.bak_pretail_0808` 에만 존재). 이 테스트들은 그대로는 빌드되지 않습니다.

---

## 8. 용어 정리

| 용어 | 뜻 |
|---|---|
| **RoCC** | Rocket core 의 커스텀 가속기 인터페이스. 명령 하나 = `funct`(7 bit) + `rs1`, `rs2`(64 bit) |
| **Chisel** | Scala 위에서 하드웨어를 기술하는 언어. `src/main/scala` 의 모든 파일이 Chisel 이며, 파라미터를 넣어 회로를 생성(elaborate)함 |
| **funct** | RoCC 명령 종류 번호. upstream 은 0~22, 수정판은 23~38 추가 |
| **mvin / mvout** | DRAM → scratchpad/accumulator 로드 / accumulator → DRAM 저장 명령 |
| **spad (scratchpad)** | 입력·가중치를 담는 on-chip SRAM. 한 행 = 128 bit = int8 16개 = int2 64개 = fp16 8개 |
| **accumulator (acc)** | 부분합을 담는 32 bit 셀 SRAM. 여기서 int32 또는 fp32 비트 패턴으로 누적 |
| **DIM** | 어레이 한 변 크기 = 16 |
| **PE (processing element)** | 곱셈 하나를 담당하는 최소 연산 단위. 수정판에서는 가중치 레지스터 + 곱셈기 |
| **systolic array / mesh** | PE 를 격자로 놓고 데이터가 이웃 PE 로 한 칸씩 흘러가게 하는 upstream 구조. 수정판에서 삭제 |
| **adder tree** | 여러 곱 결과를 둘씩 짝지어 단계적으로 더하는 덧셈기 트리 |
| **double-buffer** | 레지스터를 2개 두어 하나를 쓰는 동안 다른 하나를 채우는 방식. preload 와 compute 를 겹치기 위해 사용 |
| **FSM (상태 기계)** | 정해진 상태를 순서대로 옮겨 가며 명령을 내는 제어 회로. 언롤러와 세 컨트롤러가 모두 FSM |
| **hardfloat / RecFN** | Berkeley 의 부동소수점 회로 라이브러리. `AddRecFN`, `MulAddRecFN`, `RecFNToIN` 등은 그 모듈 이름이고 RecFN 은 내부 표현 형식 |
| **clip / clamp / saturation** | 값이 표현 범위를 넘으면 최댓값·최솟값으로 고정하는 것 |
| **WS (weight-stationary)** | 가중치를 PE 에 고정하고 입력을 흘리는 데이터 흐름 방식(dataflow). 반대는 OS(output-stationary). 수정판은 WS 만 지원 |
| **lane** | 입력 행 하나를 받아 내적 하나를 내는 연산 단위 (PE 16개 + adder tree). 기존 systolic array 의 열에 대응 |
| **ternary / int2 / mpgemm** | 가중치가 {−1, 0, +1} 인 BitNet 형식. 2 bit 로 저장, `is_mpgemm` 모드에서 64 lane 사용 |
| **2-pass** | fp16 K=16 내적을 8 + 8 로 나누어 두 번 곱하고 합치는 방식 (spad 행이 128 bit 라서) |
| **per-channel / per-row scale** | 출력 열(채널) 또는 행마다 다른 양자화 해제(dequantization) 배율 |
| **stride** | 메모리에서 다음 행(또는 다음 픽셀)까지의 간격. 채널 수보다 크게 주면 큰 텐서의 일부만 읽고 쓸 수 있음 |
| **PWL** | piecewise-linear. 활성 함수를 구간별 1차식으로 근사 |
| **bank (rank bank)** | 프로세스 하나의 명령 chain 과 그 상태(rank·eligibility 등)를 담는 단위. 8개. `satp.ppn` 으로 식별 |
| **chain / pool** | pool 은 모든 bank 가 공유하는 명령 저장소(2048칸), chain 은 그 안에서 bank 하나에 속한 명령을 이은 연결 리스트 |
| **satp.ppn** | RISC-V 페이지 테이블 루트 물리 페이지 번호. 프로세스 식별자로 사용 |
| **rank** | bank 의 절대 마감 시각 (ns ≫ 10). 작을수록 먼저 선택. `0xFFFFFFFF` = 마감 없음(best-effort, 여유 있을 때 실행) |
| **eligibility / elig_delta** | "이 시각 전에는 꺼내지 말 것" 조건. `strict` 면 제외, 아니면 최하 우선순위로 강등 |
| **slice** | `RANK_SET` 부터 `COMPLETE` 까지의 명령 묶음. HW 가 다른 bank 로 전환하는 단위 |
| **COMPLETE** | slice 의 끝을 표시하고, 앞선 store 가 DRAM 에 도달하면 인터럽트를 올리는 명령 |
| **은퇴 (retire)** | 명령이 컨트롤러로 나가지 않고 ReservationStation 큐에서 제거되는 것. COMPLETE·FENCE 의 처리 방식 |
| **FENCE (HW)** | 앞선 모든 명령 완료까지 뒤 명령을 막는 배리어. CPU `fence` 와 다름 |
| **HOLD / ABORT** | 급한 작업 예고로 느긋한 bank 를 잠시 제외 / 죽은 프로세스의 bank 를 비우고 회수 |
| **quota** | chain 하나에 쌓을 수 있는 명령 수 상한 (리셋 2048) |
| **legacy (default) chain** | `RANK_SET` 없이 들어온 명령이 가는 큐. 기존 바이너리 호환 경로 |
