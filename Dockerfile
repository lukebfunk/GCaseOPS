# The 'fastremap' package installed by 'cellpose' is not available on arm64.
# On an M1/M2 Mac, build the image for the amd64 architecture using:
#   docker buildx build --platform linux/amd64 --push -t '<some-tag>' .
FROM condaforge/mambaforge:23.1.0-4

RUN mamba install -y jupyterlab
RUN mamba install -y openjdk
RUN pip install cellpose

COPY requirements_conda.txt /app/
RUN mamba install -y -c conda-forge -c bioconda --file /app/requirements_conda.txt
