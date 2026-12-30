# Template image: Ray plus the packages the pipeline, notebooks and application use.
# The Cosmos environment and the model weights are not in the image. scripts/setup_data.py --with-weights
# puts both on shared storage, where every node can read them.
FROM anyscale/ray:2.60.0-py313-cu130

RUN sudo apt-get update && sudo apt-get install -y --no-install-recommends ffmpeg git git-lfs

# Same pins as requirements.txt. They are repeated here because the Anyscale image builder does not allow COPY.
RUN pip install --no-cache-dir \
        numpy==2.2.6 \
        opencv-python-headless==4.12.0.88 \
        pandas==2.3.3 \
        pyarrow==23.0.1 \
        pydantic==2.12.3 \
        pyyaml==6.0.3 \
        pillow==11.3.0 \
        matplotlib==3.10.8 \
        requests==2.32.5 \
        boto3==1.29.7

ENV OFFROAD_IMAGE_DEPS=1
