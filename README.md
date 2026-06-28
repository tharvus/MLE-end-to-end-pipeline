Github Repo: https://github.com/tharvus/MLE-end-to-end-pipeline

# Machine Learning Engineering Assignment 2:
Initial Bronze to Gold Inspiration taken from Sample Assignment 1

## Running the Image:

Prerequisites: Docker Desktop is installed and running

**Step 1 — Build the image**
docker compose build
This installs Java, Python dependencies, and sets up the Airflow environment. Takes a few minutes the first time.

**Step 2 — Start all services**
docker compose up
This starts Postgres, initialises the Airflow database, creates an admin user, and launches the webserver and scheduler.

**Step 3 — Open the Airflow UI**

Go to http://localhost:8080 in your browser.
- Username: admin
- Password: admin

**Step 4 — Run the pipeline**

In the Airflow UI:
1. Enable and trigger loan_data_pipeline — this runs Bronze → Silver → Gold for all 24 months
2. loan_ml_pipeline triggers automatically after the last data partition completes

**Step 5 — Shut down**
docker compose down

To also delete the Postgres database and logs (full reset):
docker compose down -v