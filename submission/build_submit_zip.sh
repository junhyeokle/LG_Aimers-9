#!/bin/bash
# 제출용 zip 패키징 스크립트
#
# 사용법: ./build_submit_zip.sh [모델 pkl 경로] [출력 zip 이름]
# 예시:   ./build_submit_zip.sh ../models/saved/lgbm.pkl submit_v3.zip
#
# 구조:
#   submit.zip
#   ├── model/
#   │   └── rf.pkl (또는 지정한 모델 파일, 이름은 model/ 안에 그대로 유지)
#   ├── script.py
#   └── requirements.txt

set -e

MODEL_PATH="${1:-../model/rf.pkl}"
OUT_ZIP="${2:-submit.zip}"

if [ ! -f "$MODEL_PATH" ]; then
    echo "에러: 모델 파일을 찾을 수 없음: $MODEL_PATH"
    exit 1
fi

WORKDIR=$(mktemp -d)
mkdir -p "$WORKDIR/model"

cp "$MODEL_PATH" "$WORKDIR/model/"
cp script.py "$WORKDIR/"
cp requirements.txt "$WORKDIR/"

cd "$WORKDIR"
zip -r "$OUT_ZIP" model/ script.py requirements.txt
cd - > /dev/null

mv "$WORKDIR/$OUT_ZIP" "./$OUT_ZIP"
rm -rf "$WORKDIR"

echo "생성 완료: $OUT_ZIP"
unzip -l "$OUT_ZIP"
