# Graph ML Notebooks

그래프 머신러닝과 그래프 기반 추천 모델을 공부하며 작성한 노트북 모음입니다. 추천 논문 구현, GNN 기초, 그래프 분석 워크숍 실습으로 나눴습니다.

## 구성

| 폴더 | 내용 | 구분 |
|---|---|---|
| recsys-papers/ | 추천 그래프 논문 직접 구현 — DeepWalk, GCN(DGL), Pixie, GraphSAGE, PinSAGE, LightGCN (MovieLens 기반) | 직접 구현 |
| gnn-basics/ | PyTorch Geometric으로 작성한 GCN(Planetoid), GraphSAGE(Reddit, NeighborSampler) | 직접 구현 |
| graph-powered-ml-workshop/ | Graph-Powered ML 워크숍 실습 — NetworkX, 그래프 속성·쿼리, ArangoDB, SPARQL, Node2Vec, Spectral GCN, DGL, PyG | 공개 워크숍 실습 |
| references/ | 공개 튜토리얼 실습 — GraphSAGE(Maxime Labonne), LightGCN 영화 추천(Stanford 학생 튜토리얼), ECAI 2020 지식 그래프 임베딩 | 공개 튜토리얼 실습 |

직접 구현 부분은 [recsys-gnn-from-scratch](https://github.com/hhhback/recsys-gnn-from-scratch)에 단독 저장소로도 정리했습니다.

## 읽는 순서

1. gnn-basics/01_Vanilla_GCN → 02_GraphSAGE: 메시지 패싱과 이웃 샘플링
2. recsys-papers/01_DeepWalk → 07_LightGCN: 랜덤 워크 임베딩에서 그래프 협업 필터링까지
3. graph-powered-ml-workshop/: 그래프 데이터베이스와 분석 도구

이 구현을 대회에 적용한 코드는 [hhhback/dacon](https://github.com/hhhback/dacon)의 LGUPLUS/(PinSAGE)와 article-rec/(DeepWalk·GraphSAGE)에 있습니다.

## 실행 조건

Google Colab에서 작성했고 일부 노트북은 Google Drive 경로(`/content/drive/...`)의 데이터를 읽습니다. 데이터 파일은 포함하지 않았습니다(MovieLens ml-latest-small 등 공개 데이터셋을 받아 경로를 맞추면 됩니다). 저장된 출력은 당시 실행 기록이며 이번 정리에서 다시 실행하지 않았습니다.

graph-powered-ml-workshop/과 references/는 외부 공개 자료를 따라 실습한 노트북으로, 원 저작권은 각 원작자에게 있습니다.
