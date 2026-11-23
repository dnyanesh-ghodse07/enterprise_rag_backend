# Run Cognix Locally and Use the Deployed App

Use separate backend settings and frontend API URLs for local development and production.

| Environment | Backend settings | Frontend settings |
| --- | --- | --- |
| Local | `APP_ENV=local` with `backend/.env` or `backend/.env.local` | `frontend/.env.development.local` |
| Production | `APP_ENV=production` with hosting runtime variables or Docker `backend/.env.production` | Hosting build variables or `frontend/.env.production.local` |

Keep local credentials in the local files and deployed credentials in your hosting platform or deployment env file. Shell variables take precedence over env files, so start local development from a shell without deployed settings loaded.

## Start locally

Install uv and start Docker with Compose v2. From `backend/`, create the local env file if needed.

```bash
test -e .env || cp .env.example .env
```

Set `OPENAI_API_KEY` in `backend/.env` if you want to process documents or use chat. Then start the backend.

```bash
make dev
```

This starts PostgreSQL, Redis, and Qdrant, applies migrations, and starts the API. Swagger is at `http://127.0.0.1:8000/docs`.

For the web app, set this value in `frontend/.env.development.local`.

```dotenv
VITE_API_URL=http://127.0.0.1:8000/api/v1
```

With Node.js and npm installed, run these commands from `frontend/` and open `http://localhost:5173`.

```bash
npm ci
npm run dev
```

## Use the deployed app

Open your hosted frontend and sign in with an account on the deployed backend. If you build the frontend yourself, set `VITE_API_URL` in the hosting platform's build settings or in `frontend/.env.production.local` before running `npm run build`.

```dotenv
VITE_API_URL=https://api.example.com/api/v1
```

Replace `api.example.com` with your deployed API domain. If the frontend has a different origin from the API, set `ALLOWED_ORIGINS=["https://app.example.com"]` on the backend using the actual frontend origin. `VITE_API_URL` is public build configuration. Keep backend secrets in the backend settings. [Vite environment modes](https://vite.dev/guide/env-and-mode.html)

Check the deployed API from a terminal using its readiness endpoint.

```bash
curl -fsS https://api.example.com/api/v1/health/ready
```

## Update the deployed backend

Use [.env.deploy.example](.env.deploy.example) as the template for production runtime settings. Give production its own database, Redis, Qdrant, signing secret, and OpenAI credentials. For Docker, pass the production file with `--env-file .env.production`. Run `alembic upgrade head` with those same settings before starting the updated API. [Docker deployment commands](README.md#deploying)
