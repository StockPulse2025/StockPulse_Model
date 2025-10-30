import torch
from transformers import AutoTokenizer
from .config import Config
import models
from . import data_processing
import os
import api_keys
from openai import OpenAI
from typing import List, Dict, Any, Optional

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

# OpenAI API 키 설정
os.environ['OPENAI_API_KEY'] = api_keys.openai_api_key
client = OpenAI()

SECTOR_LIST = [
    "IT", "반도체", "바이오·헬스케어", "2차전지·전기차", "에너지·친환경",
    "금융", "소비재·유통", "자동차·모빌리티", "조선·철강", "엔터·미디어"
]

_SYSTEM_PROMPT = (
    "너의 역할은 금융 뉴스 기반 섹터 분류 + 변동률 근거 생성기다.\n"
    "입력: 기사본문, 종목명(선택), 예상변동률(%: +/-/0).\n"
    "해야 할 일:\n"
    "1) 섹터 분류: 아래 10개 중 정확히 한 개만 선택.\n"
    "[IT, 반도체, 바이오·헬스케어, 2차전지·전기차, 에너지·친환경, 금융, 소비재·유통, 자동차·모빌리티, 조선·철강, 엔터·미디어]\n"
    "2) 근거 (글자수 100에서 200자): 기사 핵심 트리거를 근거로, 예상변동률의 방향과 논지 일치하게, "
    "불필요한 수식어/회사명 없이 간결히. 숫자·기호(%, ↑↓ 등) 사용 가능. 과도한 확정 표현 금지.\n"
    "3) 말투: 금융 상담원이 친절하게 설명해주듯이 설명할것. 입니다 습니다 등으로 끝낼 것."
    "4) 출력 형식:\n"
    "<섹터명><근거설명><결론 (형식: 이로 인해 삼성전자의 주가는 +3.5% 상승이 예상됩니다.>\n"
    "5) 규칙: (100자 미만 200자 초과/섹터 누락/추가 문구/말투 변경) 금지, 내용에 종목 명과 변동률을 포함할것,"
)

def _fmt_pct_change(pred: Any) -> str:
    """
    +2.3, -1.1, 0.0 같은 문자열로 변환
    문자열이면 그대로 사용, 숫자면 소수점 아래 2자리 까지에 부호 포함
    """
    if isinstance(pred, (int, float)):
        return f"{pred:+.2f}"
    return str(pred).strip()

def build_input_payload(content, stock_name: Optional[str],pred):
    pred = _fmt_pct_change(pred)
    stock_name = (stock_name or "").strip()

    user_block = (
        f'기사본문: "{content}"\n'
        f'종목명: "{stock_name}"\n'
        f"예상변동률: {pred}"
    )

    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "input_text", "text": user_block}]}
    ]


@torch.inference_mode()
def predict_prices(contents, pooling_method='cls'):
    """
    입력 텍스트에 대한 주가 예측을 수행
    Args:
        contents (list of str): 예측할 텍스트 리스트
        pooling_method (str, optional): pooling 방법. 기본값은 cls   
    Returns:
        outputs (list of float): 예측된 주가 리스트
    
    사용 예시:
        contents = ["삼성전자가 올해...", "한일 바이오 기술 협략..."]
        predictions = predict_contents(contents, pooling_method='cls)
    """
    pooling = pooling_method or _cfg.pooling
    cleaned_text = [data_processing.clean_content(t) for t in contents]

    cleaned_text = data_processing.korean_tokenize(cleaned_text)
    cleaned_text = data_processing.remove_stopwords(cleaned_text)
    input = tokenizer(
        cleaned_text, return_tensors='pt', padding=True, truncation=True
    )
    
    input_ids = input['input_ids'].to(_device)
    attn_mask = input['attention_mask'].to(_device)
    outputs = model(input_ids, attn_mask, pooling).detach().cpu().numpy()
    outputs = data_processing.inverse_scale(outputs, _cfg.scaler_path)
    return [float(x) for x in outputs.reshape(-1)]

def generate_decriptions(contents, stock_names, preds):
    """
    입력 텍스트와 예측값에 대한 설명문 생성
    Args:
        contents (list of str): 예측할 기사 리스트
        preds (list of float): 예측된 주가 변동률 리스트
    """
    descriptions = []
    payload = []

    for i in range(len(contents)):
        payload = build_input_payload(
            content=contents[i],
            stock_name=stock_names[i],
            pred=preds[i]
        )
        response = client.responses.create(
            model = 'gpt-5-mini',
            input=payload
        )
        descriptions.append(response.output_text)
    
    return descriptions
    