"""LightGCN 모델 학습 및 Top-K 추천 평가 예제 스크립트."""

import argparse
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.data.dataset import BipartiteGraphDataset, convert_sp_mat_to_sp_tensor
from src.data.sampler import UniformNegativeSampler
from src.models.lightgcn import LightGCN
from src.utils.helpers import seed_everything, get_device
from src.utils.metrics import get_hit_rate, get_recall, get_ndcg


def generate_synthetic_ratings(num_users: int = 100, num_items: int = 200, num_ratings: int = 2000) -> pd.DataFrame:
    """테스트를 위한 합성 상호작용 데이터 생성."""
    users = np.random.randint(1, num_users + 1, size=num_ratings)
    items = np.random.randint(1, num_items + 1, size=num_ratings)
    df = pd.DataFrame({"userId": users, "movieId": items}).drop_duplicates()
    return df


def parse_args():
    parser = argparse.ArgumentParser(description="LightGCN Training Pipeline")
    parser.add_argument("--embedding_dim", type=int, default=64, help="Embedding dimension")
    parser.add_argument("--num_layers", type=int, default=3, help="Number of GCN layers")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--reg_weight", type=float, default=1e-4, help="L2 regularization weight")
    parser.add_argument("--batch_size", type=int, default=512, help="Batch size")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--k", type=int, default=10, help="Top-K evaluation")
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = get_device()
    print(f"[Device] Using {device}")

    # 데이터셋 구성 (실제 ratings.csv가 없으면 합성 데이터로 데모 실행)
    print("[Data] Generating / Loading interaction dataset...")
    df = generate_synthetic_ratings()
    dataset = BipartiteGraphDataset(df, user_col="userId", item_col="movieId")
    print(f"[Data] Users: {dataset.num_users}, Items: {dataset.num_items}, Interactions: {len(df)}")

    norm_adj_mat = dataset.get_norm_adj_mat()
    adj_tensor = convert_sp_mat_to_sp_tensor(norm_adj_mat, device=device)

    # 모델 초기화
    model = LightGCN(
        num_users=dataset.num_users,
        num_items=dataset.num_items,
        embedding_dim=args.embedding_dim,
        num_layers=args.num_layers,
        reg_weight=args.reg_weight,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    sampler = UniformNegativeSampler(dataset.num_items, dataset.train_user_items)

    # 학습 루프
    print("[Train] Starting LightGCN training...")
    n_batches = len(df) // args.batch_size + 1

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        for _ in range(n_batches):
            u_batch, p_batch, n_batch = sampler.sample_batch(args.batch_size)
            u_t = torch.tensor(u_batch, dtype=torch.long, device=device)
            p_t = torch.tensor(p_batch, dtype=torch.long, device=device)
            n_t = torch.tensor(n_batch, dtype=torch.long, device=device)

            optimizer.zero_grad()
            loss = model.compute_bpr_loss(u_t, p_t, n_t, adj_tensor)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / n_batches
        print(f"Epoch [{epoch:02d}/{args.epochs:02d}] - BPR Loss: {avg_loss:.4f}")

    # 평가 데모
    print(f"\n[Eval] Top-{args.k} Recommendation Benchmark...")
    model.eval()
    recalls, ndcgs, hits = [], [], []

    eval_users = list(dataset.train_user_items.keys())[:20]
    for u in eval_users:
        gt = set(dataset.train_user_items[u])
        top_k = model.predict_top_k(u, adj_tensor, k=args.k).tolist()
        recalls.append(get_recall(top_k, gt, k=args.k))
        ndcgs.append(get_ndcg(top_k, gt, k=args.k))
        hits.append(get_hit_rate(top_k, gt, k=args.k))

    print(f"Recall@{args.k}: {np.mean(recalls):.4f}")
    print(f"NDCG@{args.k}:   {np.mean(ndcgs):.4f}")
    print(f"HitRate@{args.k}: {np.mean(hits):.4f}")
    print("[Done] Pipeline finished successfully.")


if __name__ == "__main__":
    main()
