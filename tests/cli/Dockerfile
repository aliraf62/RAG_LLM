# Build with only this Dockerfile on stdin. Application files never enter the image.
ARG PYTHON_IMAGE=python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f
FROM ${PYTHON_IMAGE}
RUN python -I -m pip --isolated install --disable-pip-version-check --no-cache-dir --only-binary=:all: \
    typer==0.15.3 click==8.1.8 rich==14.0.0 pydantic==2.11.4 python-dotenv==1.1.0 pyyaml==6.0.2 \
    && python -I -m pip check
ENV PYTHONDONTWRITEBYTECODE=1 HOME=/tmp
USER 65534:65534
WORKDIR /tmp
