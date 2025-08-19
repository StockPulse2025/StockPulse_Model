import torch
from transformers import AutoTokenizer
from .config import Config
import models
from . import data_processing

_cfg = Config()
_dev = _cfg.device
if _dev.startswith("cuda") and not torch.cuda.is_available():
    _dev = "cpu"
_device = torch.device(_dev)

model_kwargs = {
    "drop_rate": _cfg.drop_rate,
}

# 1회 로드
model = models.load_model(
    model_path=_cfg.model_path,
    model_config=model_kwargs
    ).to(_device).eval()
tokenizer = AutoTokenizer.from_pretrained(_cfg.backbone)

@torch.inference_mode()
def predict_prices(texts, pooling_method='cls'):
    """
    입력 텍스트에 대한 주가 예측을 수행
    Args:
        texts (list of str): 예측할 텍스트 리스트
        pooling_method (str, optional): pooling 방법. 기본값은 cls   
    Returns:
        outputs (list of float): 예측된 주가 리스트
    
    사용 예시:
        texts = ["삼성전자가 올해...", "한일 바이오 기술 협략..."]
        predictions = predict_texts(texts, pooling_method='cls)
    """
    pooling = pooling_method or _cfg.pooling
    cleaned_text = [data_processing.clean_content(t) for t in texts]
    input = tokenizer(
        cleaned_text, return_tensors='pt', padding=True, truncation=True
    )
    input_ids = input['input_ids'].to(_device)
    attn_mask = input['attention_mask'].to(_device)
    outputs = model(input_ids, attn_mask, pooling).detach().cpu().numpy()
    outputs = data_processing.inverse_scale(outputs, _cfg.scaler_path)
    return [float(x) for x in outputs.reshape(-1)]
