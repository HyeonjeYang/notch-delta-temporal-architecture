# notch-delta-temporal-architecture
Computational models, analytical derivations, and reproducibility materials for “Temporal architecture of Notch–Delta signaling shapes collective patterning.”

Delta–Notch–활성 Notch–ASC 회로에서 정적 피드백 이득, 응답시간 분포, 비선형 필터링의 위치를 비교해 논문의 결과와 그림(Fig 1–4, S1 Fig)을 재현하는 코드입니다. 원고와 생성된 자료·그림은 저장소에 포함하지 않습니다.

## 설치

저장소 루트에서 Python 3.11 이상과 가상환경을 사용하세요.

```bash
python -m pip install -r requirements.txt
```

그림은 `requirements.txt`의 고정 버전(특히 matplotlib 3.10.9)에서 원고 그림과 픽셀 단위로 같게 재현됩니다.

## 빠른 확인

```bash
# 모형과 수치 구현 검사
python -m pytest -q

# Jensen gap, 정확한 mediator 실현, 이질 평형의 선형 동등성 검사 (CPU 1분 이내)
python scripts/audit_nonlinear_filtering.py
```

## 전체 재현

```bash
# 모든 분석을 의존 순서대로 실행한 뒤 그림 생성 (비선형 격자 앙상블 포함, 장시간 실행)
python scripts/reproduce_paper.py

# 실행 순서만 확인
python scripts/reproduce_paper.py --list

# 이미 계산된 자료로 그림만 다시 그리기
python scripts/reproduce_paper.py --figures
```

자료는 `figures/data/`와 `output/paper_2026_11/`에, 그림은 `output/paper_2026_11/figures/`에 저장됩니다. 비선형 단계는 `--reuse`로 체크섬이 검증된 기존 궤적을 재사용할 수 있습니다. 4,000점 기준 설계의 파라미터(`figures/data/global_sample_parameters.csv`)는 seed에서 재생성되며 테스트로 확인합니다.

## 구성

- `model/`, `geometry/`, `control/`, `simulation/`, `stability/`: 생화학 회로, 접촉 그래프, mode별 feedback 분석
- `scripts/`: 수치 실험, 통계, 검증, 그림 생성 (`reproduce_paper.py`가 전체 순서)
- `figures/`: 그림 스타일과 세포 배치 도우미
- `tests/`: 모형 및 수치 구현 검사

## License

MIT License. Copyright (c) 2026 Hyeonje Yang.
