FROM --platform=linux/amd64 pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime AS owl_algorithm
# from the organizers' starter kit. build context is the repo root (see do_build.sh)

ENV PYTHONUNBUFFERED=1

RUN groupadd -r user && useradd -m --no-log-init -r -g user user
USER user

WORKDIR /opt/app

RUN python -m venv --system-site-packages --without-pip /home/user/venv
ENV PATH="/home/user/venv/bin:$PATH"

COPY --chown=user:user algorithm/requirements.txt /opt/app/
RUN python -m pip install --no-cache-dir --no-color --requirement /opt/app/requirements.txt

COPY --chown=user:user owl/ /opt/app/owl/
COPY --chown=user:user algorithm/app.py /opt/app/
COPY --chown=user:user algorithm/inference.py /opt/app/

LABEL org.grand-challenge.api-method="invoke"

ENTRYPOINT ["python", "app.py"]
