# Setup

## Install

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). One member forks this repo and adds the rest of the team as collaborators (*Settings → Collaborators*). Each of you clones the fork and runs `uv sync`.

Then:

```bash
uv run python app.py
```

You should see the template's placeholder app at <http://127.0.0.1:7860>, with its App and Monitoring tabs.

## API keys

You may use these services. If you need another one, ask first: the professor has to run your app with his own keys.

| Service | Variable | Free key |
|---|---|---|
| Gemini (LLMs, embeddings, vision) | `GEMINI_API_KEY` | <https://aistudio.google.com/apikey> |
| Roboflow (datasets and hosted models) | `ROBOFLOW_API_KEY` | <https://app.roboflow.com> → Settings → API Keys |
| Hugging Face (models; only if one needs a token) | `HF_TOKEN` | <https://huggingface.co/settings/tokens>, with *read* permission |

Local models (Hugging Face `transformers`, Ultralytics YOLO, scikit-learn, PyTorch) need no key, but only small ones like scikit-learn fit in the online app (see "Put it online").

```bash
cp .env.example .env    # paste your keys into .env
```

Never commit `.env`. Read keys only from the environment (`os.environ`). In `.env.example`, list **every** variable your app needs, with a comment saying what it is for. If a key is missing, the app should say which one instead of crashing with a long error.

Each member can use their own free keys. Free tiers have daily limits (for example, about 1,000 Gemini embeddings a day per project), so cache what you can: embeddings, model outputs in the evaluation, and anything else you would otherwise recompute.

## Put it online

The app runs as a free web service on [Render](https://render.com). Render builds it from your fork using `render.yaml`, and every push to `main` puts the new version online.

1. Before the first deploy, change `name` in `render.yaml` to your product's name (lowercase, with hyphens) and push. Your app's address will be `https://<name>.onrender.com`. If someone already has that name, Render adds a few characters to it.
2. The member who owns the fork creates a free Render account: <https://dashboard.render.com/register>, with **GitHub**. No credit card is needed.
3. In Render, click **New → Blueprint**, then **Connect GitHub**. GitHub asks which repositories Render may see: choose **Only select repositories** and pick your fork. Back in Render, select the fork. Do not paste the fork's address as a public repository instead: Render would deploy it once, but not again when you push.
4. Give the Blueprint any name, paste the keys your app uses in the values Render asks for (leave the others empty), and click **Deploy Blueprint**.
5. The first build takes a few minutes. Your app's address is at the top of the service's page. If the build or the app fails, the service's **Logs** page says why.

Only the member who created the service sees it on Render. The others don't need to: pushing to `main` is enough to put a new version online. On the free plan, a new version can take up to 15 minutes to go online. If it hasn't after 20 minutes, open the service on Render, cancel the deploy and click **Manual Deploy → Deploy latest commit**. Don't push a fix just before your presentation.

Keys: if your app needs a new one later, add it in the service's **Environment** page on Render (and to `.env.example`). Render does not read new keys from `render.yaml` after the first deploy.

The free service has limits that matter for your design:

- **512 MB of memory and a small share of one CPU.** PyTorch, `transformers` and YOLO don't fit. Use an API for those components, or precompute their outputs for the cases you demo and say so in REPORT.md. Locally, you can still run them in your evaluation.
- **It goes to sleep after 15 minutes without visits**, and the first visit after that takes about a minute. Open it a few minutes before your presentation.
- **Its disk is wiped** every time it restarts or goes to sleep. That is why the logs go to a database (next section).

## Logs

`logbook.py` saves every request and every 👍/👎. Where it saves them depends on where the app runs:

- **Online**, in a free Postgres database that Render creates with your app (it is declared in `render.yaml`, and Render gives the app its address in `DATABASE_URL`). The app's own disk is wiped on every restart, sleep and redeploy; the database is not.
- **On your laptop**, in JSON files in `logs/`, which is git-ignored. Leave `DATABASE_URL` empty in `.env`, so your tests don't mix with real use.

The Monitoring tab reads the logs from wherever the app is running.

To see the online logs on your laptop (for your analysis, or before the database expires):

1. On Render, open the database (`daiist-group-project-logs` or the name you gave it) → **Connect** → **External**, and copy the **External Database URL**.
2. Put it in `.env` as `LOGS_DATABASE_URL=...` (never commit it), then:

   ```bash
   uv run python main.py export-logs
   ```

   This writes `logs/requests-export.jsonl` and `logs/feedback-export.jsonl`. `uv run python app.py` then shows them in the Monitoring tab.

**Render deletes free databases 30 days after they are created.** A database created now lasts beyond the presentations, but export the logs after the presentation if you want to keep them. A Render account can have only one free database at a time.

Do not change the log fields the template defines. `check.py` and the grading rely on them. You may add your own.

## Dependencies

`uv add <package>`, then commit `pyproject.toml` and `uv.lock`. Render installs exactly what is in `uv.lock`.

## Check your submission

```bash
uv run python check.py                    # keys, evaluation files, one request from start to finish, logs, drift demo
uv run python check.py --url <url>        # also wakes your online app and sends it one request
```

`check.py` uses the keys in your environment, exactly as the professor will use his. If it fails for you, it will fail when grading too. Before you tag `final`, run it in a **fresh clone** of your fork, with a `.env` holding only the keys listed in `.env.example`. That is the quickest way to find a file you forgot to commit.

## Local garment intake agent

### Replay the grading example

From the repository root, run `uv sync` and set `GEMINI_API_KEY` in your local `.env`. The two example photos are included under `eval/inputs/skirt_demo`. Gemini receives the seller text and local visual predictions. Keep personal information out of examples and notes. By default the EUR charge is zero for a free-tier key. For a paid key, set both effective EUR-per-million token rates in `.env`. The cost covers Gemini usage; local compute and seller time are separate.

The trained assets are stored under `models/` using Git LFS. In a fresh checkout, install Git LFS and run `git lfs install --local` followed by `git lfs pull` from the repository root to download the weights. The adapters load the newest matching local run and record its ID on each request. The raw training archive is unnecessary for inference.

| Directory under `models/` | Files used by the demo |
|---|---|
| `front_back/v3/20261201-001728-630678` | `config.json`, `best.safetensors` |
| `clip_intake_v3/20261201-201314-839763` | `config.json`, `labels.json`, `intake.safetensors`, plus `intake_policy.json` if produced |
| `pricing_v3/station-benchmark-20261201T160747830820Z` | `benchmark.json`, `stratified-resale.cbm` |

1. Run `uv run python evaluate.py --check-demo` to execute the professor's single-request check on the skirt. This calls `app.serve()`, looks up the returned ID in its temporary logs and validates the record.
2. Run `uv run python evaluate.py --demo` to log a local request, compare its prediction to the recorded band and save its request ID and measurements in `eval/demo_results.csv`. The development example has no independent seller baseline.
3. Run `uv run python app.py` and click **Run** to log the same case for local monitoring. Run `uv run python listing_app.py --port 8770 --open` for the interactive presentation studio. One replay request logs a whole encounter. In the interactive studio each submitted turn gets its own request record.
4. Once the team's case files exist, use `uv run python main.py evaluate`, `uv run python main.py reference` and `uv run python check.py`. The full checker enforces the dataset counts before serving its first normal case. [Garment case format](eval/README.md)

**Presentation studio.** Double-click `Start Listing Studio.cmd` on Windows or use the command above. Open `http://127.0.0.1:8770/`. Start in seller view, price G11 by answering the actual follow-ups, then choose G14 for the missing-view case. The result identifies the source of each garment detail. **Your garment** accepts new uploads.

The **Developer mode** switch in the header reveals the model controls, measured photo scores, interview question, price-band explanation, and **Monitoring**. You can switch views during the same intake. Scripted replies require an explicit selection on each prepared case. **View saved Gemini run** opens the historical result offline; these historical records omit per-field price explanations. **Presenter notes** in the footer gives a six-minute run sheet.

Choose the **photo classifier** and **intake agent** before starting each garment. With **CLIP**, photos stay local. With **OpenAI vision**, the studio sends resized garment photos to OpenAI and bypasses both CLIP checkpoints. OpenAI vision suggestions require seller confirmation. The **Gemini** and **OpenAI** intake options use text and visual findings. All routes use the same local CatBoost pricing model. Keys come from the server environment or the local `.env`: `GEMINI_API_KEY` and optionally `OPEN_AI_KEY`. The presentation initially selects CLIP and OpenAI intake when the OpenAI key is available. The ordinary checker defaults to CLIP and Gemini. Live recordings from other providers should be identified separately from the saved 30-case Gemini evaluation.

For a network failure during the presentation, open the [captioned offline recording](analysis/selvedge_demo.webm) in a browser. It shows live CLIP and OpenAI intake on G11 and G14, followed by monitoring with isolated rehearsal logs.

The terminal intake accepts manual view labels or a binary CLIP checkpoint. For example, run `python intake_agent.py --front front.jpg --back back.jpg --note "Denim jacket, no holes"` in the project Python environment. [Agent instructions](intake_instructions.md)
