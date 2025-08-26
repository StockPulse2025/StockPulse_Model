import argparse, json, sys, csv, io
from pathlib import Path
import boto3
from .model_runner import predict_prices, generate_decriptions
from .config import Config

"""
Airflow용 CLI 배치 실행 스크립트

airflow에서 사용 예시:
    input_path = "입력 파일 경로"
    output_path = "아웃풋 파일 경로"
    cmd = [
        "python", "-m", "inference_service.batch",
        "--input", input_path,
        "--output", output_path,
        "--pooling", "cls",
    ]
    # 환경변수로 모델/디바이스 설정
    # USE_CUDA=1 이면 GPU 사용, 0이면 CPU 사용
    env = {
        **dict(USE_CUDA="0", MODEL_PATH="모델 경로", BACKBONE="kakaobank/kf-deberta-base"),
        **dict(**os.environ),
    }
    subprocess.check_call(cmd, env=env)
"""
def _is_s3_path(p: str) -> bool:
    return isinstance(p, str) and p.startswith("s3://")

def _parse_s3_uri(uri: str):
    # s3://bucket/path/to/file.csv 를 ("bucket", "path/to/file.csv")로 파싱
    bucket_key = uri[5:]
    bucket, key = bucket_key.split("/", 1)
    return bucket, key

def _csv_delimiter_for_suffix(s: str) -> str:
    return "\t" if s == ".tsv" else ","

def read_inputs(input_path: str, content_col: str = "content", stock_name_col: str = "title"):
    """
    입력 파일을 읽어 텍스트와 메타데이터 추출
    Args:
        input_path (str): 입력 파일 경로 (csv, tsv, txt),
                        로컬 경로 또는 S3 경로 (s3://bucket/key.csv)
        content_col (str): 뉴스 본문 칼럼 이름 ("content")
        stock_name_col (str): 종목명 칼럼 이름 ("title")
    """
    # S3 파일 처리
    if _is_s3_path(input_path):
        if boto3 is None:
            raise RuntimeError("boto3 패키지가 필요합니다.")
        bucket, key = _parse_s3_uri(input_path)
        if not key.lower().endswith(".csv"):
            raise ValueError("S3 입력은 .csv만 지원합니다.")
        s3 = boto3.client("s3")
        obj = s3.get_object(Bucket=bucket, Key=key)
        obj_content = obj["Body"].read().decode("utf-8")
        reader = csv.DictReader(io.StringIO(obj_content))
        contents, stock_names, metas = [], [], []
        for row in reader:
            if content_col not in row:
                raise KeyError(f"CSV에 '{content_col}' 컬럼이 없습니다.")
            if stock_name_col not in row:
                raise KeyError(f"CSV에 '{stock_name_col}' 컬럼이 없습니다.")
            contents.append(row[content_col])
            stock_names.append(row[stock_name_col])
            metas.append(dict(row))
        return contents, stock_names, metas

    # 로컬 파일 처리
    p = Path(input_path)
    suffix = p.suffix.lower()

    # csv, tsv content 컬럼 로드
    if suffix in {".csv", ".tsv"}:
        delim = _csv_delimiter_for_suffix(suffix)
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter=delim)
            contents, stock_names, metas = [], [], []
            for row in reader:
                if content_col not in row:
                    raise KeyError(f"CSV에 '{content_col}' 컬럼이 없습니다.")
                if stock_name_col not in row:
                    raise KeyError(f"CSV에 '{stock_name_col}' 컬럼이 없습니다.")
                contents.append(row[content_col])
                stock_names.append(row[stock_name_col])
                metas.append(dict(row))
        return contents, stock_names, metas
    else:
        # txt: 한 줄 한 샘플
        lines = p.read_text(encoding="utf-8").splitlines()
        contents = lines
        metas = [{content_col: ln} for ln in lines]
        stock_names = [""] * len(lines)
        return contents, stock_names, metas

def write_outputs(output_path: str, metas, preds, descriptions):
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = out.suffix.lower()

    if suffix in {".csv", ".tsv"}:
        delim = _csv_delimiter_for_suffix(suffix)
        with out.open("w", encoding="utf-8", newline="") as f:
            fieldnames = sorted({k for m in metas for k in m.keys()})
            if "prediction" not in fieldnames:
                fieldnames.append("prediction")
            if "description" not in fieldnames:
                fieldnames.append("description")
            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
                delimiter=delim,
                quotechar='"',
                quoting=csv.QUOTE_MINIMAL,   # 콤마/개행 있으면 자동으로 감싸줌
            )
            writer.writeheader()
            for m, y, d in zip(metas, preds, descriptions):
                row = dict(m)
                row["prediction"] = y
                row['description'] = d
                writer.writerow(row)
    else:
        with out.open("w", encoding="utf-8") as f:
            for m, y, d in zip(metas, preds, descriptions):
                obj = dict(m)
                obj["prediction"] = y
                obj["description"] = d
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="입력 파일 경로 (txt/json/jsonl)")
    ap.add_argument("--output", required=True, help="출력 파일 경로 (jsonl)")
    ap.add_argument("--pooling", default=None, help="cls/mean 등 (옵션)")
    ap.add_argument("--content_col", default="content", help="CSV/JSON 에서 본문 텍스트 컬럼명 (기본: content)")
    ap.add_argument("--stock_name_col", default="stock_name", help="CSV/JSON 에서 본문 텍스트 컬럼명 (기본: stock_name)")
    args = ap.parse_args()

    cfg = Config()  # 모델 환경변수 세팅
    contents, stock_names, metas = read_inputs(args.input, content_col=args.content_col, stock_name_col=args.stock_name_col)

    # 한번에 예측할 개수 많으면 배치로 나눠서 예측
    B = cfg.batch_size
    preds = []
    descriptions = []
    for i in range(0, len(contents), B):
        batch = contents[i:i+B]
        preds.extend(predict_prices(batch, pooling_method=args.pooling))
        descriptions.extend(generate_decriptions(batch, stock_names, preds[-len(batch):]))

    write_outputs(args.output, metas, preds, descriptions)
    print(f"[OK] wrote {len(preds)} predictions and descriptions to {args.output}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        # Airflow에서 로그로 보게 stderr로 내보내기
        print(f"[ERROR] {e}", file=sys.stderr)
        raise
