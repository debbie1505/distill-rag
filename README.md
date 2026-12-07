# distill-rag
Distills all the information from a source/the internet to your own personal knowledge base where you can have access to knowledge that will otherwise take hours to consume on your computer that you can query anytime

**Status:** all 6 milestones are done: ingestion, chunking, hybrid search, grounded Q&A, resume review and evaluation. See [Evaluation](#evaluation) for the numbers.

## Setup

Requires Python 3.11–3.13, and a [Voyage AI](https://dashboard.voyageai.com) API key for embeddings (`export VOYAGE_API_KEY=...`). The first 200M tokens are free; one 585-video channel is about 4M.

`distill ask` also needs an [Anthropic API key](https://console.anthropic.com) (`export ANTHROPIC_API_KEY=...`). With Claude Opus 5.5 and 10 clips, a question costs about 2–4 cents.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Usage

A knowledge base is one YAML file in `configs/`:
- `configs/youtube-channel.yaml`: every video from one channel.
- `configs/example-topic-search.yaml`: a topic across many creators (YouTube search, filtered and capped).

Copy a template to `configs/<name>.local.yaml` (git-ignored, so your own knowledge bases stay out of the repo) and set the channel URL or search terms. The examples below use `configs/my-channel.local.yaml`.

```bash
distill ingest -c configs/my-channel.local.yaml --dry-run    # show what would be downloaded
distill ingest -c configs/my-channel.local.yaml --limit 20   # fetch up to 20 new items
distill ingest -c configs/my-channel.local.yaml               # fetch everything left
distill ingest -c configs/my-channel.local.yaml --retry-failed
distill chunk  -c configs/my-channel.local.yaml --sample 2   # preview chunks, print 2 examples
distill index  -c configs/my-channel.local.yaml              # chunk + embed (only new chunks cost anything)
distill search -c configs/my-channel.local.yaml "should I list my GPA"
distill search -c configs/my-channel.local.yaml "CI/CD" --mode keyword   # compare: vector | keyword | hybrid
distill ask    -c configs/my-channel.local.yaml "should I list my GPA?"            # answer with timestamp citations
distill ask    -c configs/my-channel.local.yaml "..." --quotes --show-clips         # see the evidence behind it
distill review -c configs/my-channel.local.yaml resume.tex --out review.txt   # every point cites a clip (~35 cents)
distill eval   -c configs/my-channel.local.yaml evals/resume-advice.yaml   # measure search + answers (~$1.35)
distill status -c configs/my-channel.local.yaml
```

Ingestion is resumable: rerun the same command and it fetches only what isn't on disk yet. Downloaded content goes to `data/` (git-ignored, because it belongs to the creator).

### When YouTube blocks you: use a proxy

After a few dozen transcript downloads, YouTube blocks your IP for hours ("429 Too Many Requests"). A rotating residential proxy sends each transcript request from a different home IP.

1. Create a [Webshare](https://www.webshare.io) account and buy a **Residential** plan (not "Proxy Server" or "Static Residential"). Plans are billed by bandwidth; expect very roughly 1 MB per video, so check your usage after the first 20.
2. Add your proxy username and password (Webshare dashboard → Proxy → Settings) to `~/.zshrc`. Never put them in a config file; configs are committed to git, and the config loader refuses credential keys.
   ```bash
   echo 'export WEBSHARE_PROXY_USERNAME="..."' >> ~/.zshrc
   echo 'export WEBSHARE_PROXY_PASSWORD="..."' >> ~/.zshrc
   source ~/.zshrc
   ```
3. In the config, under `ingest:`, set `proxy: webshare`. Optionally set `proxy_locations: [us]`, and lower `delay_seconds` to about 2.

Any other proxy works too: `proxy: url` with `DISTILL_PROXY_URL=http://user:pass@host:port`. Only transcript requests use the proxy; listing a channel or a search stays on your own connection.

## Design

```
config (YAML) ──► source adapter ──► Document / Segment ──► chunker ──► Chunk / span ──► embedder ──► index
                  youtube             (shared format)        words,      (citable unit)    Voyage       vectors.npy
                  youtube_search      documents/*.json       not seconds  chunks.jsonl     (swappable)  + BM25 at load

query ──► vector search (meaning) ─┐
      └─► keyword search (BM25) ───┴─► reciprocal rank fusion ──► max 2 per video ──► top k
                                                                                             │
answer with [n] citations ◄── Claude (answers only from the clips) ◄── clips as search_result blocks
```

- **Shared format (`models.py`).** Every adapter produces `Document`s made of `Segment`s. In memory, a segment carries its text, a ready-made deep `link`, a human `label` ("5:12") and a sortable `position`, so later stages never branch on source type.
- **Compact storage.** On disk, a document stores a `link_template` and `label_style` once, and each segment is just `[position, text]`; links are rebuilt on load. Segments whose links don't fit the template are stored in full. This cut storage by 70% (about 18 MB for 585 videos).
- **Search adapter (`youtube_search`).** For a topic across many creators: search YouTube, filter on metadata from the listing (duration, views, channel allow/deny lists), cap with `max_results`, and only then download transcripts. Both YouTube adapters produce the same document IDs, so a video found twice is downloaded once.
- **Chunking (`chunking.py`).** Segments are grouped into ~200-word chunks (with a 40-word overlap) that prefer to end at a sentence. Each chunk is split into ~30-word *spans* with their own links, so a citation can point at the exact ~10-second moment.
- **Embeddings (`embeddings.py`).** An `Embedder` interface with a Voyage AI provider (`voyage-4-lite`, 1024 dims) instead of a local model, which would mean ~1 GB of PyTorch and model files. Swapping providers is a config change plus one class. The `hash` provider works offline for tests (`--embedder hash`), but its quality is poor.
- **Index (`index.py`).** Vectors are stored as float16 (~2 KB per chunk) and cached by a hash of each chunk's text, so re-indexing after new videos arrive embeds only the new chunks. A stale index, or one built with a different model, is detected rather than silently mixed.
- **Hybrid search (`search.py`).** Vector search finds paraphrases, and BM25 finds exact terms (GPA, C++, CI/CD). They're fused by rank (RRF), which needs no score tuning, then capped at 2 results per video for diversity. `--mode` lets you compare them.
- **Grounded answers (`ask.py`).** Each retrieved chunk is sent as a `search_result` content block with citations on, and each of its ~30-word spans is one text block inside it. A citation names the block it came from, so every cited sentence maps to a span and its timestamp link. The system prompt forbids outside knowledge and asks for a plain "not covered" when the clips don't answer; the code also flags any answer with no citations, whatever it says. The model and effort level are set in the config's `answer:` section, and server-side fallbacks are on in case the model declines.
- **Query rewriting (`ask.py`).** People ask "how long should my resume be?", but the creator says "two pages, three pages, it doesn't matter". Search alone missed every one of those clips and the answer said "not covered". So before searching, Claude (at low effort, with structured output) writes 3 phrasings the way someone would say it out loud ("keep it to one page"). The original question and the phrasings each get a vector and a keyword ranking, and all of them are fused with RRF. This adds about a cent per question; `--no-rewrite` turns it off for comparison.
- **Resume review (`review.py`, `resume.py`).** Three steps. Claude reads the resume and plans about 12 review topics with search phrasings (structured output, low effort). Each topic retrieves its best clips, about 40 in total from different videos. Then Claude reviews the resume with those clips as citable search results, at high effort; a point with no supporting clip is left out, and the code lists any feedback bullet that ended up uncited. LaTeX is converted with a small brace-aware parser, the layout facts plain text loses (font, size) are passed along, and phone numbers and emails are redacted before anything is sent.
- **Adapters (`sources/`).** Each adapter has two jobs: `list_items` (cheap, one request) and `fetch` (slow, one request per item). Keeping them apart is what makes resuming trivial: list everything, subtract what's on disk, fetch the rest.
- **Error classes (`sources/base.py`).** `PermanentError` (no captions, members-only): recorded and skipped next time. `TransientError` (network): retried with backoff. `BlockedError` (rate limited): stops the whole run immediately.
- **Boilerplate (`boilerplate.py`).** Text that repeats almost word for word in many videos (intros, ad reads, outros, a re-told explainer) is found with 8-word shingles. A repeated stretch counts only if it's at least 25 words long, so short catchphrases are kept. The first copy is kept and the repeats are dropped: for this channel that's ~1,000 scripted words per video, 23% of the text.
- **Proxy (`proxy.py`).** Optional Webshare or generic proxy for transcript requests only; credentials come from environment variables.
- **Storage (`store.py`).** One JSON file per document, written to a temp file and then renamed, so a crash or Ctrl-C never leaves a half-written file.

## Evaluation

The test set is a tech recruiter's YouTube channel: 585 videos of resume and job-search advice. `evals/resume-advice.yaml` has 30 questions I'd actually ask: 22 the creator answers and 8 the creator never covers. Each answerable question has an evidence regex that marks transcript text where the answer is given, and every pattern was checked against all 17,529 chunks. The "not covered" questions were checked by reading every keyword match: interview prep happens on the creator's live streams, not in these videos, so interview questions make clean negatives. Grading is plain code, no judge model, and the graders have their own tests (including real answers, and "length doesn't matter" not counting as a refusal).

`distill eval` writes one row per question (grade, tokens, cost, time) plus a trace of the search phrasings, clips and answer, and resumes if interrupted. Results stay under `data/` because traces contain transcript text.

**Search** (22 answerable questions; is a clip with the answer in the top 10?)

| Mode | hit@10 | Mean reciprocal rank |
|---|---|---|
| Vector only | 91% (20/22) | 0.74 |
| Keyword only (BM25) | 91% (20/22) | 0.81 |
| Hybrid (RRF) | 91% (20/22) | 0.73 |
| **Hybrid + query rewriting** | **95% (21/22)** | **0.85** |

On the 6 "hard" questions, whose wording doesn't match how the creator says it, hybrid found 5 and hybrid with rewriting found all 6. About $0.003 per question.

**Answers** (all 30 through `distill ask`)

| Metric | Result | 95% CI |
|---|---|---|
| Correct overall | 100% (30/30) | 89–100% |
| Covered: answered with citations | 100% (22/22) | 85–100% |
| Covered: cites a clip with the answer | 95% (21/22) | 78–99% |
| Not covered: said so | 100% (8/8) | 68–100% |
| Not covered: answered anyway | 0% (0/8) | 0–32% |

$1.29 for the run ($0.043 per question), median 8.9 s per question.

What the numbers don't show:
- The one "wrong clip" is a grader miss, not an answer miss: the bullet-point answer gives the creator's what/how/why formula correctly, but the video phrases it "the what, the how, and the why", which the evidence regex didn't anticipate. Regex grading undercounts.
- Query rewriting can pull toward generic advice. For "How do I write a good bullet point?" it wrote "start each bullet with an action verb" and "add numbers to your bullet points", common resume advice rather than the creator's words, and that search missed the formula. The answer step still got there because the original question is always searched too.
- Hybrid alone didn't beat either single retriever here. Vector missed the bullet-formula and qualifications-placement questions; keyword missed resume length and summary; hybrid missed the same two as keyword and ranked the first match lowest (0.73). Fusing two rankings only helps when the right clip ranks well in at least one of them. Rewriting is what fixed both of keyword's misses. With 22 questions, these differences are within the confidence intervals.
- A perfect answer score means this set is now too easy to measure improvements. Harder cases (questions answered only once, or answers differently in different videos) are the next step.

## Adding a source

Write a `SourceAdapter` subclass in `src/distill_rag/sources/`, register it in `sources/__init__.py`, and use its `type` in a config. Nothing after ingestion needs to change.

## Notes from building it

- The channel has 598 long videos; 13 are members-only. yt-dlp's listing marks them (`availability: subscriber_only`), so they're skipped before any transcript request.
- Captions are auto-generated, with errors like "résés" for "resumes".
- YouTube blocked transcript requests after about 24 fetches in a few minutes at a 1.5 s delay. The default delay is now 10 s; the full channel takes a few slow runs.
- At scale the limit is requests, not disk: 25,000 videos is a few GB of text but far too many transcript requests for one IP. Hence search, filter, cap, then download.
- The creator's "become a member" promo segments show up as noise in keyword results. They'll need filtering before answers are generated.
- YouTube's search listing reports no upload dates, so the search adapter has no date filter (looking dates up would cost a request per video).
