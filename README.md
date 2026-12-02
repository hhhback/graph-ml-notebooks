# Graph ML & Recommendation Systems

그래프 머신러닝(GNN) 및 그래프 기반 추천 알고리즘을 모듈화한 라이브러리이자 학습 실습 아카이브입니다.
단일 노트북 형태의 실험 코드를 프로덕션 수준의 재사용 가능한 파이썬 패키지(`src/`)로 리팩토링했습니다.

---

## 📦 프로젝트 구조

```bash
graph-ml-notebooks/
├── src/                          # 모듈화된 핵심 추천 라이브러리
│   ├── models/                   # 추천 모델 아키텍처
│   │   ├── lightgcn.py           # LightGCN (SIGIR 2020)
│   │   ├── graphsage.py          # GraphSAGE Mean Pooling (NeurIPS 2017)
│   │   ├── pinsage.py           # 06_Pinsage / 04_Pixie 노트북의 mean GraphSAGE + Pixie 랜덤워크
│   │   └── deepwalk.py           # DeepWalk Random Walker (KDD 2014)
│   ├── data/                     # 데이터셋 및 그래프 샘플러
│   │   ├── dataset.py            # Bipartite Graph & 정규화 인접행렬 구축
│   │   └── sampler.py            # Uniform Negative Sampler
│   └── utils/                    # 랭킹 평가 지표 및 헬퍼
│       ├── metrics.py            # Recall@K, NDCG@K, HitRate@K
│       └── helpers.py            # 시드 고정 및 디바이스 설정
├── examples/                     # CLI 실행 파이프라인
│   └── train_lightgcn.py         # LightGCN 엔드투엔드 학습/평가 스크립트
├── tests/
│   └── test_pixie_parity.py      # Pixie 랜덤워크를 노트북 원본과 대조하는 회귀 테스트
├── docs/pinsage.md               # pinsage.py 사용법과 원본 노트북과의 차이
├── recsys-papers/                # 추천 그래프 논문 직접 구현 노트북 (DeepWalk, GCN, Pixie, GraphSAGE, PinSAGE, LightGCN)
├── gnn-basics/                   # PyG 기반 GCN, GraphSAGE 기초 실습
├── graph-powered-ml-workshop/    # Graph-Powered ML 워크숍 실습
├── references/                   # 공개 튜토리얼 실습
└── requirements.txt              # 의존성 패키지 목록
```

---

## 🚀 빠른 시작 (Quick Start)

### 1. 환경 설치
```bash
pip install -r requirements.txt
```

### 2. LightGCN 추천 모델 학습
```bash
python examples/train_lightgcn.py --epochs 10 --batch_size 512 --embedding_dim 64 --lr 0.001
```

---

## 📑 포함된 주요 논문 구현 및 모델

| 모델명 | 주요 특징 | 원 논문 |
|---|---|---|
| **`LightGCN`** | 불필요한 비선형 활성화 및 피처 변환 행렬($W$)을 제거한 초경량 GCF | SIGIR 2020 |
| **`GraphSAGE`** | 대규모 그래프를 위한 인덕티브 이웃 샘플링 및 Mean Pooling 집계 | NeurIPS 2017 |
| **`DeepWalk`** | 2분 그래프 상의 랜덤 워크와 Skip-gram을 활용한 노드 표현 학습 | KDD 2014 |
| **`PinSAGE`** | 핀-보드 이분 그래프 상의 Random-walk 기반 합성곱 추천 (노트북) | KDD 2018 |

> `src/models/pinsage.py`는 `recsys-papers/`의 실제 노트북(`06_Pinsage.ipynb`, `04_Pixie.ipynb`)을 옮긴 모듈입니다. 원본 `06_Pinsage`는 importance pooling이 아닌 **mean aggregation GraphSAGE + Cross-Entropy**이고, `04_Pixie`의 랜덤워크는 GNN과 연결되어 있지 않습니다. 따라서 이 모듈은 원본에 실제로 구현된 두 알고리즘을 보존한 것이며, 논문의 PinSAGE(importance pooling + max-margin ranking loss)와는 다릅니다. 자세한 내용은 `docs/pinsage.md`를 참고하세요.

---

## 🛠️ 실습 노트북 구성

1. **`gnn-basics/`**: PyTorch Geometric 기반 기초 GCN 및 Reddit NeighborSampler 실습
2. **`recsys-papers/`**: DeepWalk부터 LightGCN까지 그래프 추천 모델 진화 과정 노트북
3. **`graph-powered-ml-workshop/`**: NetworkX, DGL, Graph Analytics 워크숍
