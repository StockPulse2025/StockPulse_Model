import re
import joblib
import numpy as np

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
    



"""
stopword 제거 구현 예정
"""
# stopwords_file_path = 'stopwords 경로'
# with open(stopwords_file_path, 'r', encoding='utf-8') as f:
#     korean_stopwords = [line.strip() for line in f]

# korean_stopwords.extend(['기자', 'ㄴ', '다', '되' , '돼', '었', '있', '고', '기', '는'])

# def remove_stopwords(tokens, stopwords):
#     filtered_tokens = [token for token in tokens if token not in stopwords]
#     return ' '.join(filtered_tokens)

# df['title'] = df['title'].apply(lambda x: remove_stopwords(x, korean_stopwords))
# df['content'] = df['content'].apply(lambda x: remove_stopwords(x, korean_stopwords))