FROM python:3.12-slim
RUN apt-get update && apt-get install -y libgomp1
RUN useradd -m -u 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user . .
USER user
EXPOSE 7860
CMD ["streamlit", "run", "Home.py", "--server.port=7860", "--server.address=0.0.0.0"]