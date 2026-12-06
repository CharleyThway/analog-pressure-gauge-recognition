# 제출 이미지. 채점 서버는 이 폴더에서 Raspberry Pi 5 (linux/arm64) 로 `docker build` 를 하고 (빌드할 때만 네트워크 사용 가능),
#   docker run --network none --cpus 4 --memory 8g \
#     -v <사진>:/data/images:ro -v <출력>:/out -e INPUT_DIR=/data/images -e OUTPUT_CSV=/out/predictions.csv <이미지>
# 로 CMD 를 실행한다. 실행 중에는 인터넷이 없으므로 패키지 · 모델은 모두 빌드할 때 이미지 안에 넣는다.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --only-binary=:all: -r requirements.txt

COPY fetch_models.py .
RUN python fetch_models.py /app/models
COPY predict.py gauge_models.py gauge_reader.py gauge_scale.py ./

CMD ["python", "predict.py"]
