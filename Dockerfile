FROM python:3.13-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user api ./api
COPY --chown=user scripts ./scripts
COPY --chown=user static ./static
COPY --chown=user data/clean ./data/clean
COPY --chown=user data/index ./data/index
COPY --chown=user data/index_books ./data/index_books
COPY --chown=user data/index_songs ./data/index_songs

EXPOSE 7860
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "7860"]
