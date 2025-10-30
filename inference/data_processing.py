import re
import joblib
import numpy as np
from konlpy.tag import Kkma

kkma = Kkma()
stopwords_path = 'inference/stopwords-ko.txt'
with open(stopwords_path, 'r', encoding='utf-8') as f:
        korean_stopwords = [line.strip() for line in f]

def clean_content(content):
    """
    텍스트 전처리
    """
    # 개행 문자 제거
    content = content.replace('\n', ' ')
    # 괄호, 괄호 안 내용 제거
    content = re.sub(r'\([^)]*\)', '', content)
    # 한자 제거
    content = re.sub(r'[\u4e00-\u9fff]+', '', content)
    # 다른 특수 문자 제거
    content = re.sub(r'[^\w\s]', '', content) # 문자만 남기기
    return content

def korean_tokenize(string_list):
    tokens = list(map(lambda x : kkma.morphs(x), string_list))
    return tokens
    
def remove_stopwords(tokens_list, stopwords = korean_stopwords):
    filtered_texts = []

    for tokens in tokens_list:
        filtered_tokens = [token for token in tokens if token not in stopwords]
        filtered_texts.append(' '.join(filtered_tokens))
    return filtered_texts

def inverse_scale(outputs, scaler_path):
    """
    스케일링 된 예측 결과 원래 값으로 변환
    """
    scaler = joblib.load(scaler_path)

    if isinstance(outputs, np.ndarray):
        outputs = outputs.reshape(-1, 1)
    elif isinstance(outputs, list):
        outputs = np.array(outputs).reshape(-1,1)

    outputs_unscaled = scaler.inverse_transform(outputs)
    outputs_org = np.sign(outputs_unscaled) * np.expm1(np.abs(outputs_unscaled))
    return outputs_org