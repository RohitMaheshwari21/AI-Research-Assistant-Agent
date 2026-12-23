# Running and deploying the project

## Run everything locally with Docker Compose

1. Install and start Docker Desktop.
2. In the project folder, copy `.env.example` to `.env` and add `GEMINI_API_KEY`.
3. Run `docker compose up --build` and wait for the MLflow and API health checks to pass. The API uses the MLflow service at `http://mlflow:5000`; its database and artifacts are stored in the `mlflow_data` volume. The MLflow server is limited to one HTTP worker for a small local machine.
4. Open the web app at `http://localhost:5173`, FastAPI docs at `http://localhost:8000/docs`, and MLflow at `http://localhost:5000`.

For a local shared demo, set a non-empty `APP_ACCESS_PASSWORD` in `.env`; leave it empty for a private local machine. Do not set `PUBLIC_DEMO=true` in local Compose.

Stop the services with `Ctrl+C`, or run `docker compose down` from the project folder.

## Deploy a Docker Space on Hugging Face

The repository `README.md` has Docker Space metadata, and the root `Dockerfile` builds the React app and FastAPI service into one container on port 7860. The backend installs CPU-only PyTorch for the local embedding model; GPU/CUDA packages are not needed. The UI and API use the same origin, so the browser never needs a hard-coded API address.

**Plan note:** Hugging Face currently lists CPU Basic hardware at $0 per hour, but creating a Space that runs Docker or Gradio requires a paid personal PRO plan (or an eligible Team/Enterprise plan). This deployment is therefore not guaranteed to be free to create, even if CPU Basic has no hourly charge. Check the current [Spaces plan requirements](https://huggingface.co/docs/hub/spaces-overview#hardware-resources) before creating it.

1. Create a new Space and select **Docker** as its SDK.
2. Upload the files from this project folder to the Space repository. Include the root `Dockerfile`, `.dockerignore`, and `README.md`.
3. In **Settings → Variables and secrets**, add these as **Secrets**:
   - `GEMINI_API_KEY` — your Gemini API key.
   - `APP_ACCESS_PASSWORD` — a separate random access code of at least 24 characters; share it only with intended demo users.
4. Add non-sensitive options as variables if desired, such as `GEMINI_MODEL` or `MAX_UPLOAD_MB`.
5. Wait for the Space to build, then open the Space URL. Check `/health` and `/docs` if troubleshooting.

The container refuses to start as a public demo until `APP_ACCESS_PASSWORD` is present. The app itself never returns that value. The access code is held only in the visitor's current browser tab. Hugging Face documents Docker SDK Spaces, `app_port`, and Space secrets [here](https://huggingface.co/docs/hub/spaces-sdks-docker) and [here](https://huggingface.co/docs/hub/spaces-overview#managing-secrets-and-environment-variables).

The app writes the paper index, uploaded PDFs, embedding cache, and MLflow database under `/data`. Without attached persistent storage, these files can be lost when the hosted container is rebuilt or restarted. When storage buckets are available for the Space, attach one at `/data`; Hugging Face describes this in its [Docker Spaces documentation](https://huggingface.co/docs/hub/spaces-sdks-docker#persisting-data).

The Space runs MLflow tracking inside the app's local SQLite database; the separate MLflow browser dashboard is available in the local Docker Compose setup at port 5000. The public Space exposes the research app, not the MLflow dashboard.

## What the project owner needs to do

- Create or choose the Hugging Face account/Space that should own the public demo.
- Confirm that the account can create a Docker Space under Hugging Face's current plan rules; CPU Basic having no hourly charge does not make Space creation free.
- Add the two private Space secrets above through the Settings page. Never put either value in source files or public chat.
- If the demo must retain uploaded papers between restarts, attach storage at `/data` in the Space settings.

Local Docker Compose was built and verified on the project owner's machine. The containers were shut down after the check; use `docker compose up --build` when you want to run them again.
