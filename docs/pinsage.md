# graph-ml-notebooks 코드 모듈화

첨부한 `graph_ml_pinsage_actual_code.txt`의 실제 코드에 근거한 결과입니다.
요청한 파일 경로는 `src/models/pinsage.py`로 유지했습니다.

## 먼저 확인할 원본과 요청의 차이

| 항목 | 첨부 원본 | 제공 모듈 |
| --- | --- | --- |
| `06_Pinsage.ipynb` 모델 | `GraphSAGE`, `SAGEConv(aggr="mean")` 2개 | `GraphSAGE(nn.Module)` |
| 실제 손실 | `F.cross_entropy` | `GraphSAGE.loss` |
| `04_Pixie.ipynb` | 독립적인 pin → board → pin random walk | `PixieRandomWalker` |
| Importance Pooling Graph Convolution | 없음 | 새로 만들어 원본이라고 표시하지 않음 |
| Max-margin ranking loss | 없음. margin/positive/negative 설정도 없음 | 임의의 값을 추가하지 않음 |
| Pixie 방문 횟수와 GNN의 연결 | 없음 | 두 알고리즘을 독립적으로 유지 |

따라서 이 결과는 **제공된 GraphSAGE/Pixie 구현의 리팩터링**입니다.
요청한 세 요소가 모두 갖춰진 PinSAGE를 원본 그대로 보존한 결과는 아닙니다.
Importance Pooling과 ranking loss가 있는 실제 원본 셀이 추가로 필요합니다.

## 포함 파일

- `src/models/pinsage.py`: 모델, 손실, optimizer/scheduler 생성, Pixie scorer.
- `src/__init__.py`, `src/models/__init__.py`: 패키지 import.
- `requirements.txt`: 원본에 나타난 런타임 의존성. 원본이 버전을 명시하지
  않아 임의의 정확한 버전을 지정하지 않았습니다.
- `tests/test_pixie_parity.py`: 첨부 원본 파일을 인수로 받아 실행하는
  Pixie 동등성 검증. PyTorch를 흉내 내지 않고 실제 NumPy/sklearn 연산을
  검증하며, 모델 학습 테스트와는 구분합니다.
- `VALIDATION.txt`: 이번 작업 환경에서 실행한 검증 결과와 한계.

## 보존한 설정

### GraphSAGE

`SAGEConv(mean) → BatchNorm → ReLU → Dropout(0.5) →
SAGEConv(mean) → BatchNorm → ReLU` 순서를 유지했습니다.
최종 ReLU도 삭제하지 않았습니다. `conv1`, `conv2`, `bn1`, `bn2`의
이름과 생성 순서도 유지했습니다.

원본은 hidden dimension 128, 출력 dimension은 데이터셋 클래스 수,
AdamW `lr=0.01`, `weight_decay=5e-4`, StepLR `step_size=5`, `gamma=0.7`입니다.
손실은 cross entropy 기본 mean reduction입니다.

원본의 외부 학습 설정은 `sizes=[10, 10]`, batch size 128,
train shuffle=True, test shuffle=False, 10 epochs입니다.
데이터 로딩 및 학습 루프는 모델 파일 import 시 실행하지 않습니다.

### Pixie

- `a=100`, `N=1000`을 기본값으로 유지.
- Python `random.randrange(a + 1)`로 0~100의 walk 길이 선택.
- NumPy `np.random.choice`로 board/pin 선택.
- 각 walk 시작 시 query pin으로 복귀.
- 한 step은 pin → board → pin 이동이며 도착 pin의 방문 횟수를 1 증가.
- 시작 pin으로 돌아온 방문도 포함.
- 마지막 walk를 자르지 않아 방문 횟수 합이 N을 초과할 수 있음.
- `N=0`도 원본 `while True`처럼 walk를 한 번 추첨·실행.
- 빈 query 목록은 모든 pin의 점수가 0인 배열 반환.
- `s_q = d_q * (C - log2(d_q))`, `C = max(pin degree)`.
- `w_q = 1 / log2(i + 2)`.
- `N_q = (w_q * N * s_q) / sum(s_q)`이며 소수 예산을 유지.
- `score = (sum(sqrt(V_q))) ** 2`.
- 최신 10개 interaction을 역순 query로 사용하고 상위 10개 추천.
- 이미 본 영화 및 query pin을 제외하는 필터를 추가하지 않음.

개인화 분기의 `similarity.argsort()[::-1][:50][0]`도 그대로 유지했습니다.
이 식은 한 사용자 행 기준으로 **상위 50개 후보 선택이 아닙니다**.
모든 후보를 유사도 오름차순으로 정렬한 뒤 균등하게 선택합니다.
이 동작을 수정하면 동일 seed에서도 결과가 바뀌므로 이번에는 고치지
않았습니다. 원본 평가 셀은 `U=None`으로 이 분기를 사용하지 않습니다.

## 명시적으로 고친 부분과 범위

1. `drive.mount`, `%cd`, `!pip install`, Colab 경로, 사용하지 않는 import,
   notebook 전역 실행을 제거했습니다.
2. `GraphSAGE.forward`의 `adjs[i].t()` 호출을 PyG의 실제
   `(edge_index, e_id, size)` 규약에 맞췄습니다. 각 층의 source/target
   특징을 분리하므로 최종 출력 행 수는 seed node의 수가 됩니다.
   원본 forward는 이 규약에서 실행 오류가 있어 원본 전체와 수치적으로
   동일한 실행 결과라고 주장할 수 없습니다.
3. Pixie의 그래프와 C를 인스턴스에 넣어, 다른 G를 전달했는데 가중치는
   이전 전역 G로 계산되는 문제를 해소했습니다. 원본의 정상적인 동일
   그래프 경로의 계산은 유지됩니다.
4. `a=0`에 의한 무한 반복, 잘못된 query, 고립 query, 음수/비유한 예산을
   명시적인 예외로 처리했습니다. query로 쓰지 않는 고립 영화는 허용합니다.
5. `set_seed`는 추가한 선택적 편의 함수입니다. 원본은 seed를 고정하지
   않았고 이 함수는 import할 때 실행되지 않습니다.

원본 loader는 train/test mask를 정의하고도 사용하지 않습니다.
또한 전체 노드를 평가해 놓고 `test_mask.sum()`으로 나눕니다.
이 평가 방식은 모델 파일에 옮기지 않았습니다.
실제로 학습할 때는 아래처럼 목적에 맞는 `node_idx`를 명시해야 합니다.
seed mask를 구분해도 전체 그래프 이웃을 사용하면 엄격한 inductive
학습이라는 보장은 없습니다. 별도 train graph 분리가 필요한지는
실험 목적에 따라 결정해야 합니다.

## 사용 예시

### GraphSAGE 미니배치 1회

`data`와 `num_classes`는 호출자가 준비한 PyG 데이터 및 클래스 수입니다.
아래 예시는 CPU에 있는 `data`를 사용합니다. 원본의 누락을 고쳐
`node_idx=data.train_mask`를 명시했습니다.

```python
import torch
from torch_geometric.loader import NeighborSampler
from src.models.pinsage import GraphSAGE, set_seed

set_seed(42)  # 선택 사항; 원본에는 seed 고정 없음.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GraphSAGE(data.num_node_features, 128, num_classes).to(device)
optimizer, scheduler = model.configure_optimizers()

loader = NeighborSampler(
    data.edge_index,
    node_idx=data.train_mask,
    sizes=[10, 10],
    batch_size=128,
    shuffle=True,
    num_nodes=data.num_nodes,
)
batch_size, n_id, adjs = next(iter(loader))
model.train()
optimizer.zero_grad()
scores = model(data.x[n_id].to(device), adjs)
targets = data.y[n_id[:batch_size]].to(device)
loss = model.loss(scores, targets)
loss.backward()
optimizer.step()
```

BatchNorm의 원래 동작을 유지하므로 학습 모드의 target batch는 2개 이상의
노드가 필요합니다. 원본의 `NeighborSampler`는 현재 PyG에서 deprecated
상태이며 `torch-sparse`가 필요합니다. 이 모듈은 원본 입력 규약을
유지하며, 새 `NeighborLoader` 객체를 직접 받는 API로 바꾸지는 않았습니다.

스케줄러는 학습 루프에서 epoch마다 호출하세요. 원본은 epoch 시작에
`scheduler.step()`을 호출하지만 PyTorch는 optimizer update 뒤 호출을
안내합니다. 순서를 바꾸면 학습률이 감소하는 시점도 바뀌므로, 이 모듈은
스케줄러 객체만 만들고 호출 순서는 결정하지 않습니다.

### Pixie

`G`는 원본과 같은 `[num_pins, num_boards]` 이진 행렬입니다.
영화 장르 multi-hot와 사용자별 학습 영화의 장르 합도 호출자가 준비합니다.

```python
from src.models.pinsage import PixieRandomWalker, set_seed

set_seed(42)
walker = PixieRandomWalker(
    G,
    pin_features=pins_feature,
    board_features=boards_feature,
    max_walk_length=100,
    num_steps=1000,
)
visits = walker.random_walk(query=0)
scores = walker.random_walk_multiple(queries=[5, 2, 0])
recommendations = walker.recommend(train_interactions)
```

`train_interactions`는 원본처럼 시간순이어야 합니다.
두 예시의 graph 데이터는 서로 다른 실험의 입력이며 자동 연결되지 않습니다.

## 검증과 의존성

실행 결과는 `VALIDATION.txt`에 기록했습니다. 이 작업 환경에는 PyTorch와
PyG가 없어 모델 forward/backward, 실제 NeighborSampler 및 Reddit 학습은
실행하지 않았습니다. 이 검증은 학습 성능이나 정확도를 보증하지 않습니다.

사용 환경에 맞는 PyTorch/PyG와 legacy sampler용 확장 패키지를 준비하세요.
모듈이 패키지를 설치하거나 데이터셋을 다운로드하지는 않습니다.

공식 API 확인:

- https://pytorch-geometric.readthedocs.io/en/latest/_modules/torch_geometric/loader/neighbor_sampler.html
- https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.SAGEConv.html
- https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.StepLR.html
