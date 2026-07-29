# OrbitScale paper

이 디렉터리의 논문 정본은 하나뿐이다.

> **OrbitScale: Choosing a Sparse or Full-State GPU Path for Quantum Simulation**

- LaTeX 정본: `main.tex`
- 빌드 결과: `main.pdf`
- 형식: USENIX two-column
- 측정 범위: 단일 Jetson AGX Thor GPU
- 물리 멀티노드 범위: Perlmutter 후속 작업

`PreviousPapers/`는 SOSP·OSDI·SC 계열 논문의 구성과 시각 문법을 확인하기
위한 읽기 전용 참고 자료다. 그 안의 문서와 나머지 Markdown 메모는 별도
논문이 아니다.

## Reader-facing contract

본문의 평가 질문은 세 개뿐이다.

1. **Accuracy:** complete state와 nonzero block이 reference와 일치하는가?
2. **Runtime:** 전체 circuit은 몇 ms가 걸리는가?
3. **Throughput:** 같은 실행이 초당 몇 개의 gate를 처리하는가?

시스템 설명에 필요한 이름도 `nonzero block`, `sparse path`, `cuStateVec`,
`pre-run choice`로 제한한다. 내부 실험 용어와 과거 controller·distributed
prototype 용어는 독자용 그래프와 headline claim에 노출하지 않는다.

활성 시각 자료는 Figure 1--10과 workload Table 1이다.

- 두 direct path의 Runtime 교차와 Automatic 결과를 요약하는 teaser
- 한 번의 pre-run choice, 고정 선택 규칙, sparse path, timer 경계를
  각각 보여 주는 네 개의 구조 그림
- Accuracy, Runtime, Throughput, choice cost를 직접 단위로 표시한 네 개의
  결과 그림
- 네 workload의 gate 수, gate mix, 선택 경로, 반복 수를 고정한 표

과거 figure/table source는 citation, reference, label 호환성을 위해
비활성 블록에 보존하지만 PDF에는 렌더링하지 않는다.

## Evidence pipeline

최종 숫자는 손으로 입력하지 않는다.

```text
sealed v7 config + raw campaign
  -> verified confirmation summary
  -> Accuracy/Runtime/Throughput metrics
  -> generated TeX macros
  -> main.pdf
```

정본 입력은 다음 파일이다.

- `../configs/experiments/jetson-auto-policy-confirmation-final-v7.json`
- `../data/processed/jetson/auto_policy_confirmation_20260729_final_v7_r2.json`
- `../data/processed/jetson/auto_policy_paper_metrics_20260729_final_v7_r2.json`
- `generated/auto-policy-confirmation.tex`
- `generated/auto-policy-paper-metrics.tex`
- `generated/final-v7-figure-data.tex`

각 workload는 5개 circuit instance와 5개 time-separated batch를 교차한
25개 실행을 갖는다. Runtime은 pre-run choice, 선택 경로의 setup, 모든
gate, GPU completion을 포함한다. Throughput은 같은 gate count와 timer에서
계산하며, Accuracy replay는 성능 timer 밖에서 수행한다.

## Build and validation

저장소 root에서 다음 명령 하나로 생성물, LaTeX, 그림 범위, citation,
reference, font, page size를 함께 검사한다.

```bash
make -C paper check
```

완료 조건은 LaTeX exit code 0, undefined citation/reference 0, overfull box
0, embedded font, 정확히 12쪽 본문, 13쪽에서 시작하는 참고문헌,
Figure 1--10과 Table 1, sealed artifact와의 수치 일치, 그리고 모든 PDF
page의 rasterized visual inspection이다.

Jetson 결과로 multi-node speedup이나 scaling을 추정하지 않는다.
Perlmutter 실행 계획은 `perlmutter-handoff.md`에서 별도로 관리한다.
