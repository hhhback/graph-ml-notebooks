"""공통 유틸리티 함수."""

import os
import random
import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    """재현성을 위한 모든 난수 시드 고정."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """사용 가능한 최적의 연산 디바이스 반환."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
