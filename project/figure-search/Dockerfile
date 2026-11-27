FROM nvcr.io/nvidia/tritonserver:25.12-py3
RUN python3 -m pip install --no-cache-dir --target /opt/search-deps \
    faiss-cpu==1.13.2 numpy==1.26.4 packaging==25.0
ENV PYTHONPATH=/opt/search-deps
