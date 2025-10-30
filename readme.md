# Inference Service (KF‑DeBERTa Stock)

한국어 금융 뉴스 본문을 입력으로 **단일 종속 변수(예: 주가 변동률, %)** 를 예측하고, 예측값을 근거로 **섹터 분류 + 설명문**을 생성하는 간단한 추론 파이프라인입니다. 뉴스 임베딩은 Hugging Face의 `kakaobank/kf-deberta-base` 백본을 사용하며, 설명문 생성에는 OpenAI API를 사용합니다. 

---

## 파이프라인

- **텍스트 전처리**: 개행/괄호/한자/특수문자 제거, 형태소 분석(Kkma), 한국어 불용어 제거. 
- **뉴스 임베딩**: Kakao Bank의 KF‑DeBERTa 모델을 백본으로 사용하여 뉴스 임베딩.
- **회귀 모델**: KF‑DeBERTa의 [CLS] 또는 mean pooling 벡터를 회귀 헤드에 통과시켜 주가 변동률 스칼라 값을 출력. 
- **설명문 생성(LLM)**: 예측값과 기사, 종목명을 바탕으로 **섹터 1개 선택 + 100–200자 근거 + 결론 문장**을 규격화된 프롬프트로 생성.
- **일괄 처리 CLI**: 로컬 파일 또는 S3(CSV)에서 입력을 읽어 일괄 추론 후 결과를 CSV/TSV/JSONL로 저장. 

---




## 빠른 시작 (파이썬 API)

```python
from inference_service.model_runner import predict_prices, generate_decriptions

texts = ["삼성전자 HBM 수요 확대...", "바이오 신약 임상 3상 결과 긍정적..."]
preds = predict_prices(texts, pooling_method='cls')

stocks = ["삼성전자", "셀트리온"]
descriptions = generate_decriptions(texts, stocks, preds)
```

- `predict_prices`: 전처리 → 임베딩 → 모델 추론 → 스케일 역변환으로 `float` 리스트 반환. 
- `generate_decriptions`: 규격화된 시스템 프롬프트를 사용해 **섹터/근거/결론**을 생성.

---

## 배치 실행 (CLI)

로컬 또는 Airflow 등 워크플로에서 사용 가능한 명령형 인터페이스를 제공합니다.

```bash
python -m inference_service.batch \
  --input ./samples/news.csv \
  --output ./outputs/preds.csv \
  --pooling cls \
  --content_col content \
  --stock_name_col stock_name
```

### 입력/출력 형식

- **입력**
  - 로컬: `.csv`, `.tsv`, `.txt` 지원
  - S3: `s3://bucket/key.csv` (CSV만 지원)
  - CSV/TSV 필수 컬럼: 본문(`content_col`), 종목명(`stock_name_col`) — 기본값은 각각 `content`, `stock_name`.
  - TXT: 한 줄이 하나의 샘플로 처리되며 종목명은 빈 문자열로 채워짐.

- **출력**
  - 확장자에 따라 CSV/TSV 또는 JSONL 생성. 기존 메타 컬럼 보존 + `prediction`, `description` 컬럼 추가.

---

## S3 입출력

- 입력이 `s3://...` 형태면 `boto3`로 객체를 가져와 CSV로 파싱합니다(현재 S3는 CSV만).  
- 출력은 로컬 파일 경로만 지원합니다(스크립트 내부 기준).

---


## 예시 데이터 포맷

**CSV (입력)**

```csv
stock_name,content,other_meta
삼성전자,HBM 증설 소식에 수요 확대 기대...,2025-10-28
셀트리온,신약 임상 3상 결과가 긍정적으로 발표...,2025-10-28
```

**CSV (출력)**

```csv
stock_name,content,other_meta,prediction,description
삼성전자,HBM 증설 소식...,2025-10-28,3.42,"IT... (100-200자 설명) ... 이로 인해 삼성전자의 주가는 +3.42% 상승이 예상됩니다."
셀트리온,신약 임상 3상...,2025-10-28,-1.05,"바이오·헬스케어... 이로 인해 셀트리온의 주가는 -1.05% 하락이 예상됩니다."
```


## 데이터셋 구성

뉴스(x)를 통해 발행일 종가 대비 다음날 종가의 변동률(y)를 예측   
네이버 증권 종목별 뉴스를 크롤링하여 `날짜`, `종목명`, `종목코드`, `제목`, `본문`, `URL` 저장   
`FinanceDataReader`로 부터 각 종목 종가를 받아와 하루 간격 변동률 % 계산   
`날짜`, `종목코드`로 뉴스와 변동률 조인하여 데이터셋 구성

- `content` *(str)*: 기사/리포트 본문
- `stock_name` *(str)*: 종목명
- `target` *(float, optional)*: 뉴스 발행일 기준 다음 거래일 종가 변동률 %

