from dataclasses import dataclass
import os

@dataclass
class Config:
    model_path: str = os.getenv("MODEL_PATH", "./model_head.pt")
    scaler_path: str = os.getenv("SCALER_PATH", "./label_scaler.joblib")
    backbone: str = os.getenv("BACKBONE", "kakaobank/kf-deberta-base")
    device: str = os.getenv("DEVICE", "cuda" if os.getenv("USE_CUDA","1")=="1" else "cpu")
    pooling: str = os.getenv("POOLING_METHOD", "cls")
    batch_size: int = int(os.getenv("BATCH_SIZE", "32"))
    num_workers: int = int(os.getenv("NUM_WORKERS", "0"))  # Airflow 워커 환경이면 0~2 추천
    drop_rate: float = float(os.getenv("DROP_RATE", "0.2"))