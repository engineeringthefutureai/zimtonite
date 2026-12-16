# Embedding on Google Colab

Offload Stage 3 (embedding) of a large book to a Colab GPU with one command.
No notebook, SSH, tunnel or Google Drive is involved. Design and rationale:
[docs/colab-offline-indexing.md](../../docs/colab-offline-indexing.md).

## One-time setup

1. A Google plan with Colab compute units (for example Google AI Pro, about
   200 units a month; the G4 GPU uses about 10 units an hour).
2. Install and sign in to the official Colab CLI (Linux or macOS):

   ```bash
   uv tool install google-colab-cli     # or: pip install google-colab-cli
   ```

   Open <https://colab.research.google.com> once and accept the terms, then
   run `colab sessions`. It prints a sign-in link; paste the code back. The
   token is cached in your keyring.
3. Gated models only (EmbeddingGemma 1 is gated; `google/embeddinggemma-2` is
   Apache-2.0 and is not): accept the license on its Hugging Face page, then
   `huggingface-cli login` or export `HF_TOKEN`. The driver
   uploads the token to your own VM, and the worker deletes it after reading.
4. Keep your normal **online** embedding endpoint (the one that embeds search
   queries) running during step 1 below. It embeds 32 reference chunks so the
   Colab run can prove it produces the same vectors (cosine ≥ 0.99).

## Run

```bash
export ZIMTONITE_DATA_DIR=/data          # same data dir the server uses
contrib/colab/embed-book.sh wikipedia_en_all_maxi_2026-08 \
    --provider default-openai \
    -- --gpu G4 --max-units 120 --hf-model google/embeddinggemma-300m
```

Options before `--` go to `zimtonite index`. Options after `--` go to
`zt_colab.py run`. The script:

1. runs `zimtonite index BOOK --external-embed`: scan, keyword index (search
   goes live), then export prompt shards to `spool/<job_id>.colab/` and pause;
2. runs `zt_colab.py run --book BOOK`: starts a G4 VM, streams shards up,
   embeds them in BF16, downloads and verifies vectors, and stops the VM;
3. reruns `zimtonite index BOOK --external-embed`: ingests the vectors,
   builds the HNSW index, activates it and deletes the export.

If the keyword index already exists elsewhere (same ZIM, same chunker
version), add `--mode semantic`: step 1 then only writes the shards, and the
finished vectors can be moved with `zimtonite export --parts semantic` /
`zimtonite import`.

**Interrupted, out of budget, or no G4 available? Rerun the same command.**
Finished shards are kept, so you lose at most the shard in flight.

`--hf-model` is needed when the provider's model name is not a Hugging Face
id (for example an Ollama tag). It must be the same model your online
endpoint serves; the parity gate catches mismatches.

## Useful driver options (`zt_colab.py run`)

| Option | Default | Meaning |
| --- | --- | --- |
| `--gpu` | `G4` | `T4`, `L4`, `G4`, `A100`, `H100` |
| `--max-units` | `60` | Compute-unit budget for this run. The worker finishes its current shard, then the VM stops |
| `--wait-gpu-mins` | `30` | How long to retry when the GPU pool is empty |
| `--shards` | all | Only these shard indexes, e.g. `0` or `0-39,45`: a one-shard speed test, or splitting work across sessions and machines |
| `--batch-size` | `256` | Max prompts per GPU batch |
| `--batch-tokens` | from VRAM | Max padded tokens per GPU batch (~4096 per GiB) |
| `--allow-no-parity` | off | Embed even if the export has no reference samples |
| `--progress-secs` | `30` | Interval of the live progress line (shard, chunks, tok/s, units, ETA) |
| `--keep` | off | Leave the VM running at the end (debugging) |

Other commands:

```bash
contrib/colab/zt_colab.py status --book BOOK    # shards done / remaining tokens
contrib/colab/zt_colab.py cleanup --book BOOK   # stop a VM a crashed run left behind
```

## Safety nets

- The VM is stopped in a `finally` block and on SIGINT, SIGTERM and SIGHUP.
- If the driver is killed outright, the worker exits after 15 idle minutes so
  Colab can reclaim the VM. The next run also stops the recorded session.
- Uploads are checked by SHA-256 on the VM. Downloads are checked by SHA-256
  and record count locally. `zimtonite` then checks dimensions, unit norm and
  the exact chunk-id set before ingesting.
- `zimtonite index --external-embed` refuses to rebuild an index that is
  already up to date unless you pass `--reindex`.

## Tests

```bash
python3 -m unittest discover -s contrib/colab/tests -v
```

These use `tests/fake_colab.py` (a local stand-in for the `colab` CLI) and the
worker's `--fake` hash embeddings, so they need no GPU, network or account.

## Embedding some shards locally (vLLM)

`local_embed.py` embeds shards of the same export on local
OpenAI-compatible servers, side by side with Colab lanes. Every embedder
claims the shard it works on in `claims/` inside the export directory,
so nobody embeds a shard twice; a claim not refreshed for 15 minutes is
taken over. Local vectors are written as the same `vecs_NNNN.f16.zst`
files and ingested the same way.

Start one server per GPU with the export's model, for example:

```sh
vllm serve google/embeddinggemma-300m --runner pooling --dtype bfloat16 --port 8001
vllm serve google/embeddinggemma-300m --runner pooling --dtype bfloat16 --port 8002
```

Then (stdlib Python is enough; numpy makes it faster):

```sh
python3 contrib/colab/local_embed.py EXPORT_DIR \
    --url http://127.0.0.1:8001/v1 --url http://127.0.0.1:8002/v1 \
    --order desc
```

If the servers require a key (`vllm serve --api-key`), export it as
`VLLM_API_KEY` or put it in `~/.config/zimtonite/vllm-api-key`
(`--api-key-env` / `--api-key-file` name others).

Restarts and outages cost little. Every finished batch is appended to
`partial/NNNN.part` in the export directory, so a rerun resumes a shard
where it stopped. A server that is down or restarting is waited for:
requests in progress retry for `--outage-mins` (10), then its shard
goes back to the pool for another server to resume, and the server
joins again (after a fresh parity check) once it answers. The run can
start while a server is still down.

Every server must first pass the parity gate against the export's
reference vectors (`--parity-min`, default 0.99), so a wrong model,
prompt format or dtype is refused before any shard is written. Shards
are taken from the top down by default (`--order desc`), away from the
Colab lanes; `--shards` and `--max-shards` narrow the work, and
`--batch` / `--concurrency` tune the request size and parallel requests
per server. Ctrl-C releases the claims.
