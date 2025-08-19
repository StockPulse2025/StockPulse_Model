import torch
from collections import OrderedDict
from typing import Optional, Dict

def _maybe_strip_module(sd):
    # DataParallel로 저장된 키 'module.' 제거
    if isinstance(sd, (dict, OrderedDict)) and any(k.startswith("module.") for k in sd.keys()):
        return {k.replace("module.", "", 1): v for k, v in sd.items()}
    return sd

def load_model(model_path: str, *, model_config: Optional[Dict]=None):
    """
    모델 객체 생성 및 가중치 로드
    Args:
        model_path (str): 모델 가중치 파일 경로
    """
    # 모델 파일 로드
    obj = torch.load(model_path, map_location="cpu")
    
    # 3) 모델 객체 자체 저장된 경우
    import torch.nn as nn
    if isinstance(obj, nn.Module):
        model = obj
        model.eval()
        return model

    # 2) config등 포함 딕셔너리로 저장된 경우
    if isinstance(obj, dict) and "state_dict" in obj:
        from .kf_deberta_stock_model import kf_deberta_stock
        cfg = obj.get("config", {}) or {}
        model = kf_deberta_stock(**cfg)
        sd = _maybe_strip_module(obj["state_dict"])
        missing, unexpected = model.load_state_dict(sd, strict=False)  # strict=True로 바꿔도 됨
        # 필요하면 여기서 missing/unexpected 로그 남기기
        model.eval()
        return model

    # 1) state_dict만 저장된 경우
    if isinstance(obj, (dict, OrderedDict)):
        if model_config is None:
            raise ValueError(
                "Bare state_dict was loaded, but model_config is None. "
                "Pass architecture kwargs to instantiate the model."
            )
        from .kf_deberta_stock_model import kf_deberta_stock
        model = kf_deberta_stock(**model_config)  # config 필요하면 외부에서 주입
        sd = _maybe_strip_module(obj)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        model.eval()
        return model

    raise ValueError(f"Unrecognized checkpoint format: {type(obj)}")
