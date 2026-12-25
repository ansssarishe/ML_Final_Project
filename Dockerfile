# image for the API
FROM python:3.12-slim
# libgomp1 is needed by xgboost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1
WORKDIR /app
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" pandas numpy scikit-learn xgboost joblib requests
COPY src/ src/
COPY data/features/ data/features/
COPY data/external/ data/external/
COPY data/results/ data/results/
COPY train.py main.py ./
# the models are trained here, so they match the versions of the libraries
RUN python train.py
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
