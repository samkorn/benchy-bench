# Sandbox for the Benchy-from-memory eval: CAD tools, no Benchy, no network
# at run time (the compose file switches networking off).
FROM python:3.12-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
        openscad \
        libgl1 libglib2.0-0 libxrender1 libxext6 libx11-6 libsm6 libice6 \
        libfontconfig1 fonts-dejavu-core fonts-liberation \
        procps \
    && rm -rf /var/lib/apt/lists/*

# Every Python package is pinned in requirements.txt (see requirements.in
# for why build123d and CadQuery move as a pair).
#
# build123d and CadQuery ask for two builds of the same OpenCascade
# wrapper, cadquery-ocp-novtk and cadquery-ocp. Both install as the module
# `OCP`, so whichever lands second overwrites the first. They are the same
# version here, and cadquery-ocp is the fuller build (CadQuery needs its
# VTK half), so it is reinstalled last to make it the one on disk.
COPY requirements.txt /opt/sandbox/requirements.txt
RUN pip install --no-cache-dir -r /opt/sandbox/requirements.txt \
    && pip install --no-cache-dir --no-deps --force-reinstall \
        "$(grep '^cadquery-ocp==' /opt/sandbox/requirements.txt)" \
    && pip freeze > /opt/python-packages.txt

# Every tool the task statement promises must work: fail the build if any
# of them cannot build a small part and write it as STL.
COPY check_tools.py /opt/sandbox/check_tools.py
RUN python /opt/sandbox/check_tools.py

# The answer must not be lying around: fail the build if any file in the
# image has "benchy" in its name.
RUN if find / -xdev -iname '*benchy*' 2>/dev/null | grep -q .; then \
        echo "a Benchy file is present in the image" && exit 1; \
    fi

RUN mkdir -p /home/agent/out
WORKDIR /home/agent
CMD ["sleep", "infinity"]
