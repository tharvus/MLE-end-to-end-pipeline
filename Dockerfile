FROM apache/airflow:2.10.3-python3.11

USER root

RUN apt-get update && \
    apt-get install -y --no-install-recommends openjdk-17-jdk-headless procps bash && \
    rm -rf /var/lib/apt/lists/* && \
    ln -sf /bin/bash /bin/sh && \
    ln -sf "$(dirname "$(dirname "$(readlink -f "$(which java)")")")" /usr/local/java

ENV JAVA_HOME=/usr/local/java
ENV PATH=$PATH:/usr/local/java/bin

ENV PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt ./

USER airflow

RUN pip install --no-cache-dir -r requirements.txt

VOLUME /app
