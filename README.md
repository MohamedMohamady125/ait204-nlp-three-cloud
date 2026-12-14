# Three-Cloud SMS Spam Classifier: Fine-Tuned vs Zero-Shot (CST-435)

**Name:** Mohamed Mohamady
**Section:** CST-435 Lecture & Lab
**GitHub:** https://github.com/MohamedMohamady125/ait204-nlp-three-cloud
**API URL (FastAPI tier):** https://api-production-88c9d19d.up.railway.app
**Hosting note:** The FastAPI service runs on Railway instead of Render.com. My Render account was auto-suspended at signup before any deploy; an appeal is filed. A ready `render.yaml` deploys the identical Docker service to Render once the account is restored.
**Supabase project ref:** `miegngdzxmipbnldwrbn` (tables in the dedicated `nlp` schema; the free tier caps active projects at two, so this assignment shares the project with its own isolated schema)
**Migration:** [`db/migrations/001_init.sql`](db/migrations/001_init.sql)
**Product Presentation (video):** https://www.loom.com/share/35071a922cea4bf3ad09c9adebed11d4
**Engineering Report:** in this README, [Engineering Report](#engineering-report) below
**Interactive docs:** https://api-production-88c9d19d.up.railway.app/docs
**FineTuneFleet dashboard (Product 6B):** https://ait204-nlp-three-cloud-fcthrrobeyabsflsblqzb9.streamlit.app (Streamlit Community Cloud); code in [`ui/app.py`](ui/app.py)
**For FleetDeck builders:** base URL above; read `GET /experiments`, `GET /metrics`, and the anon-key PostgREST `predictions` table (header `Accept-Profile: nlp`). CORS is open for GET.

## Pitch: the customer scenario

A small communications team runs an inbound-SMS contact form and is
drowning in spam. They have read the marketing for frontier-LLM APIs
and asked the real engineering question: would a fine-tuned small
model on free-tier compute be cheaper, faster, and good enough? This
repo is the answer, built as variant A: SMS spam classification
fine-tuned from `distilbert-base-uncased`, judged against a zero-shot
off-the-shelf baseline, with every experiment recorded in Supabase so
a future engineer can reproduce the decision. The customer story in
user-story form: *As a communications coordinator, I want incoming
SMS classified as spam or legitimate in real time, so that my team
answers real people instead of wading through prize-draw scams.* No
template repository URL was provided with the assignment, so the
three-cloud layout was built from scratch following the required
structure. The customer-facing dashboard is deliberately absent: it
is Product 6B (FleetDeck), built individually against this service.

## Architecture

```
FleetDeck dashboards (built separately, Product 6B)
   │  HTTPS JSON → POST /predict {text}, GET /experiments, GET /metrics
   ▼
FastAPI on Railway (api/main.py, api/inference.py)
   │  service-role key: read experiments, write predictions (hash only)
   ▼
Supabase Postgres, nlp schema (documents corpus, experiments, predictions)
```

## Repository layout

| Path | Purpose |
|---|---|
| `db/migrations/001_init.sql` | `nlp.documents`, `nlp.experiments`, `nlp.predictions` + read-only RLS |
| `db/load.py` | Loads the SMS Spam Collection via Hugging Face datasets |
| `train/baseline.py` | Zero-shot baseline, recorded as `base_model='zero_shot'` |
| `train/finetune.py` | Three Trainer configs, each an experiments row; best checkpoint kept |
| `api/` | FastAPI: `/predict`, `/predict_zero_shot`, `/experiments`, `/metrics`, `/healthz`, `/version` |
| `tests/` | Pytest: schema validation, frozen reference, behavioral superiority, Supabase round-trip |
| `Dockerfile` | CPU torch image; pulls the checkpoint from the GitHub release at build |

The fine-tuned checkpoint (248 MB) ships as a [GitHub release asset](https://github.com/MohamedMohamady125/ait204-nlp-three-cloud/releases/tag/v1.0), not in the git tree.

## Run locally

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
export SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=...
python db/load.py            # once: load the corpus
python train/baseline.py     # zero-shot experiments row
python train/finetune.py     # three Trainer runs + best checkpoint
uvicorn api.main:app --reload --port 8000
pytest                       # round-trip test runs when SUPABASE_* set
```

## Data preparation

Dataset: `ucirvine/sms_spam` (SMS Spam Collection, 5,574 messages;
Almeida, Gómez Hidalgo, & Yamakami, 2011).
Cleaning: whitespace stripped, empty rows and exact duplicate texts
dropped, leaving 5,160 unique messages (642 spam). Split: seeded
random 70/15/15 into train (3,611), validation (775), test (774),
stored with the text in `nlp.documents`. Tokenization:
`distilbert-base-uncased` WordPiece, truncated at 128 tokens (SMS are
short; nothing meaningful is cut).

---

## Engineering Report

### Decision justification

The customer asked whether a fine-tuned small model is cheaper,
faster, and good enough compared to calling a frontier LLM API. The
experiment leaderboard (live at `GET /experiments`, from the Supabase
`experiments` table) answers with numbers:

| base_model | lr | batch | epochs | test F1 (spam) | accuracy | duration (s) |
|---|---|---|---|---|---|---|
| distilbert-base-uncased | 3e-5 | 16 | 3 | 0.9645 | 0.9910 | 203 |
| **distilbert-base-uncased (deployed)** | 5e-5 | 16 | 2 | 0.9592 | 0.9897 | 141 |
| distilbert-base-uncased | 2e-5 | 32 | 3 | 0.9538 | 0.9884 | 152 |
| zero_shot (distilbert-mnli) | | | | 0.2456 | 0.2778 | 18 |

**Good enough:** yes, by a wide margin. The deployed model scores
spam F1 0.9592 with a 95% bootstrap confidence interval of
[0.9282, 0.9854] on the 774-message held-out test set, against
0.2456 [0.2046, 0.2887] for the zero-shot baseline: an improvement of
Δ = +0.71 F1, with non-overlapping intervals. The zero-shot NLI model
labels most messages spam because "this text message is spam" is
entailed by almost any promotional-sounding text; it was never taught
what this team's ham looks like. Fine-tuning on 3,611 examples fixed
that in 141 seconds of laptop GPU time. The deployed checkpoint is
the best by validation F1 (0.9740), selected on validation rather
than test to keep the test set honest; the three configurations span
learning rates 2e-5 to 5e-5, batch sizes 16 and 32, and 2 to 3
epochs, and all land within 0.011 F1 of each other, so the choice is
robust, not luck.

**Faster and cheaper:** the measured numbers, not estimates: warm
requests answer in roughly 90 to 300 ms of model time on free-tier
CPU, the live median across all logged calls is 260 ms, and the p95
is 2.3 s because it includes cold starts after idle periods
(`GET /metrics` reports these live from the predictions table). A
frontier-API round trip is assumed at 500 to 1500 ms, typical for a
hosted API over the public internet. On price, named and dated:
Anthropic's list prices in November 2026 are $0.10 per million input
tokens and $0.50 per million output tokens for Claude Haiku 5.5, and
$2.00 / $10.00 for Claude Sonnet 5.5. At roughly 150 prompt tokens
and 10 output tokens per classification, that is $0.00002 to $0.0004
per message, or $0.20 to $4.00 per month at the team's 10,000
messages, against $0 marginal cost here plus one 141-second training
run. Honestly stated, the frontier dollar bill at this volume is
small; the decisive advantages of the fine-tuned model are the warm
latency, the fact that message text never leaves the team's
infrastructure for a third party, and a training history a future
engineer can rerun from the recorded hyperparameters.

**Reproducible by design:** the customer's last requirement was that
a future engineer can reproduce this choice. Every row above was
written by the training scripts themselves at run time, not copied by
hand: `train/baseline.py` and `train/finetune.py` insert their
hyperparameters, headline metric, wall-clock duration, and (for the
winner) the bootstrap interval and checkpoint location into
`nlp.experiments` the moment each run finishes. The split is seeded,
the Trainer seed is fixed at 42, and the exact corpus sits in
`nlp.documents`, so rerunning `python train/finetune.py` regenerates
the same leaderboard within noise. The decision is an artifact in the
database, not a memory in an engineer's head.

### Ethical reflection

The realistic bias risk: the SMS Spam Collection is 2000s-era,
UK-centric English. Messages in other dialects, code-switched
language, or non-English text are out of distribution, and the
likeliest failure is flagging a legitimate message from a minority
dialect writer as spam, silencing exactly the people a contact form
exists to hear. Mitigations built in: the API returns its confidence
with every label so a dashboard can route low-confidence messages to
a human instead of a bin, and the data-limits note in this README
names the training corpus's boundaries so no one mistakes 99%
accuracy on this corpus for 99% accuracy on their traffic. A
mitigation I would add before production: a periodic audit of flagged
messages by language, with retraining on the team's own labeled
traffic. On persistence: the service stores the SHA-256 hash of each
message, both models' labels, and the latency, never the message
text. People text contact forms their names, addresses, and problems;
a spam log must not quietly become a surveillance archive of that.
The corpus itself is a published research dataset, which is the only
reason raw text sits in `documents` at all.

### Worldview reflection

"Do not withhold good from those to whom it is due, when it is in
your power to do it" (Proverbs 3:27, ESV). This model was bent toward
its task by 5,160 messages real people once sent, and the service
owes debts in both directions. To the people whose messages trained
it, it owes restraint in what it keeps: their texts stay in a
research corpus with a documented origin, and the production audit
trail stores hashes, labels, and latencies, nothing a future owner
could mine for identities. To the people whose messages it will
judge, it owes the good it is in our power to give: an honest
confidence score instead of a bare verdict, published error rates
with confidence intervals instead of marketing adjectives, and a
recorded, reproducible training history so the engineer who inherits
this can check whether the model still deserves its job. Withholding
any of those would be withholding good that costs us almost nothing
and is plainly due.

*(Core report word count: ~860. The two sections below extend the
report with the neural network performance and tuning analysis behind
the numbers cited above.)*

### What drives neural network performance

Four factors moved every number on the leaderboard above, and they
are the same factors developers manage on any network.

**Data beats architecture.** The zero-shot baseline (an NLI
entailment classifier, following the approach benchmarked by Yin et
al., 2019) and the deployed model share the same transformer family,
yet they sit 0.71 F1 apart.
The only difference is 3,611 in-domain labeled examples. This is the
central lesson of transfer learning: a pre-trained encoder already
knows English; supervised examples teach it the task (Devlin et al.,
2019). Data quality mattered as much as quantity: exact duplicate
messages were dropped before splitting, because a duplicate that
lands in both train and test leaks the answer and inflates the
metric. The remaining corpus is 12.4% spam, which dictated the
metric choice below.

**Capacity and transfer.** `distilbert-base-uncased` has 66M
parameters, distilled from BERT's 110M while retaining about 97% of
its language-understanding performance at 60% faster inference
(Sanh et al., 2019). Against 3,611 training examples that is still
enormous capacity, so the risk is overfitting, not underfitting;
the short 2 to 3 epoch budget below is the counterweight. During
fine-tuning the model minimizes cross-entropy over the two classes,

$$L = -\frac{1}{N}\sum_{i=1}^{N} \log p_\theta(y_i \mid x_i),$$

and backpropagation adjusts all 66M weights a small step at a time,
which is why the learning rate is the most dangerous knob: steps
large enough to learn fast are large enough to destroy the
pre-trained representations.

**Optimization.** The Trainer uses AdamW, which decouples weight
decay from the gradient-based update (Loshchilov & Hutter, 2019):

$$\theta_{t+1} = \theta_t - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\,\theta_t\right)$$

The per-parameter scaling by $\sqrt{\hat v_t}$ is what lets one
global learning rate work across embedding, attention, and
classifier-head parameters with very different gradient magnitudes,
and the decoupled $\lambda\theta_t$ term is the regularizer that
keeps the fine-tuned weights near their pre-trained values.

**The metric must match the data.** With 12.4% spam, a classifier
that answers "ham" every time scores 87.6% accuracy and catches
nothing. The headline metric is therefore spam-class F1,

$$F_1 = \frac{2PR}{P + R},$$

the harmonic mean of precision and recall, which a do-nothing
classifier scores 0 on. The implementation is deliberately boring,
so a future engineer can audit it in one glance:

```python
def classification_metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_spam": round(float(f1_score(y_true, y_pred, pos_label=1)), 4),
        "n_test": len(y_true),
    }
```

The key developer practices tying these factors together: a seeded
70/15/15 split so no configuration ever sees the test set during
development, `torch.manual_seed(42)` before every run so results
reproduce, truncation at 128 WordPiece tokens chosen from the data
(SMS are short, so nothing informative is cut), and a bootstrap
confidence interval so a leaderboard difference can be told apart
from sampling noise (Efron & Tibshirani, 1993).

### Tuning methodology and when to stop

The generic process for tuning any neural network, as run in this
repository: establish a baseline first, freeze everything that is
not being tuned (seed, split, tokenizer, architecture), sweep the
few hyperparameters that matter most, select on validation data,
touch the test set exactly once, and quantify the uncertainty of the
final number. Bengio (2012) ranks the learning rate as the single
most important hyperparameter, and the BERT authors recommend
searching 2e-5 to 5e-5 with small batches and 2 to 4 epochs for
fine-tuning (Devlin et al., 2019). The sweep follows both:

```python
CONFIGS = [
    {"lr": 5e-5, "batch_size": 16, "epochs": 2},
    {"lr": 2e-5, "batch_size": 32, "epochs": 3},
    {"lr": 3e-5, "batch_size": 16, "epochs": 3},
]
```

Each configuration trades the same budget differently. The high
learning rate with the shortest schedule bets on fast adaptation;
too much higher (1e-3, say) and fine-tuning catastrophically
overwrites the pre-trained weights. The low learning rate with the
larger batch takes fewer, cleaner gradient steps per epoch, since a
batch of 32 averages more noise out of each gradient estimate, but
fewer updates risk underfitting the budget. The middle configuration
splits the difference. Epochs stay at 2 to 3 because the dataset is
small relative to model capacity: every extra pass increases the
gap between training loss (which always falls) and validation F1
(which stalls, then degrades once the model starts memorizing).

Two pieces of mathematics make these tradeoffs precise. The
mini-batch gradient is an estimate of the true gradient from $B$
sampled examples,

$$\hat g = \frac{1}{B}\sum_{i=1}^{B} \nabla_\theta L_i, \qquad \mathrm{Var}(\hat g) \propto \frac{\sigma^2}{B},$$

so doubling the batch halves the gradient noise but also halves the
number of updates per epoch: with 3,611 training examples, batch 16
takes 226 steps per epoch and batch 32 takes 113. The learning rate
is not constant either. The Trainer's default schedule decays it
linearly to zero over the total step budget $T$,

$$\eta_t = \eta_0\left(1 - \frac{t}{T}\right),$$

which means batch size and epochs do not just scale the budget, they
reshape the entire learning-rate trajectory. A tuning sweep over
(lr, batch, epochs) is therefore a sweep over three coupled
schedules, which is exactly why they are varied together rather than
one at a time here.

Every run writes its hyperparameters, headline metric, and duration
to `nlp.experiments` before the next run starts, so the tuning
history is a queryable artifact rather than a terminal scrollback.
Selection is by validation F1, and only the winner's test metrics
are reported:

```python
if f1_val > best["f1_val"]:
    lo, hi = bootstrap_f1_ci(splits["test"][1], test_pred)
    best = {"f1_val": f1_val, "id": exp_id, "cfg": cfg,
            "metrics": {**metrics, "f1_ci95": [lo, hi]}}
```

What to expect at the end of tuning, and what ending looks like
here: diminishing returns. The three configurations land at 0.9538,
0.9592, and 0.9645 test F1, a spread of 0.011, while the 95%
bootstrap interval on the winner is about 0.057 wide ([0.9282,
0.9854]). When the differences between configurations are several
times smaller than the uncertainty of measuring any one of them,
further search is curve-fitting to noise, and the correct move is to
stop, keep the validation-selected checkpoint, and spend remaining
effort on data (more labeled traffic from the customer's own form)
rather than on hyperparameters. That is the expectation a developer
should carry into any tuning exercise: a plateau, identified
statistically, not a magic configuration.

### References

- Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. *Proceedings of the 11th ACM Symposium on Document Engineering*, 259-262.
- Bengio, Y. (2012). Practical recommendations for gradient-based training of deep architectures. In G. Montavon, G. B. Orr, & K.-R. Müller (Eds.), *Neural Networks: Tricks of the Trade* (2nd ed., pp. 437-478). Springer.
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *Proceedings of NAACL-HLT 2019*, 4171-4186.
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *International Conference on Learning Representations*.
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: Smaller, faster, cheaper and lighter. *arXiv:1910.01108*.
- Yin, W., Hay, J., & Roth, D. (2019). Benchmarking zero-shot text classification: Datasets, evaluation and entailment approach. *Proceedings of EMNLP-IJCNLP 2019*, 3914-3923.

## Tests

```bash
pytest tests/ -v
```

- `test_schema_validation.py`: `/predict` rejects missing, empty, whitespace, oversized, and wrongly typed input
- `test_regression_reference.py`: a frozen reference SMS keeps its label, confidence, and hash
- `test_behavioral.py`: the fine-tuned model strictly outperforms the zero-shot baseline on a frozen 100-message sample of the held-out test split
- `test_supabase_roundtrip.py`: each `/predict` writes an `nlp.predictions` row joined to a real `nlp.experiments` row, then cleans up

## FineTuneFleet Dashboard (Product 6B, individual)

The customer-facing tier lives in [`ui/app.py`](ui/app.py) and is
deployed on Streamlit Community Cloud at
https://ait204-nlp-three-cloud-fcthrrobeyabsflsblqzb9.streamlit.app,
verified against the deployed service, not a local one. It targets
this repository's deployed Railway service
(https://api-production-88c9d19d.up.railway.app) and this Supabase
project (`miegngdzxmipbnldwrbn`, `nlp` schema).

**Secrets:** the API base URL and the Supabase anon key are read from
Streamlit secrets (`.streamlit/secrets.toml` locally, the Streamlit
Cloud secrets manager when deployed). No key is committed; the
service-role key never appears in the Streamlit tier.

**Boundary verification:** the Streamlit tier loads no model weights
and issues no SQL writes. Every prediction crosses the network to
FastAPI (`/predict`, `/predict_zero_shot`); every Supabase write
happens server-side with the service-role key. The dashboard's only
Supabase access is anon-key SELECTs on `experiments` and
`predictions`. It degrades gracefully: cold starts and outages
surface as errors, never as stale or fabricated predictions.

**Tabs:** Concepts (MLM, CLM, span corruption, contrastive
pre-training in LaTeX), Try It (side-by-side outputs, logged
server-side), Experiment Leaderboard (anon-key view with the 95%
bootstrap CI beside the headline metric), Cost & Latency (fixed
batch, measured server-side latency, frontier-cost assumptions on the
same screen), Model Card.

### Deployment Reflection

Cheaper, faster, and good enough: yes. The fine-tuned model scores
spam F1 0.9592 with a 95% bootstrap confidence interval of [0.9282,
0.9854] against the zero-shot baseline's 0.2456 [0.2046, 0.2887], a
gain of +0.71 with non-overlapping intervals. Measured server-side
latency: warm calls run 90 to 300 ms, the live median is 260 ms, and
the p95 is 2.3 s because it includes cold starts, against 500 to
1500 ms assumed for a hosted frontier API. Marginal cost is $0 on
free-tier CPU against $0.20 to $4.00 per month at 10,000 messages
(Claude Haiku 5.5 at $0.10/$0.50 per million tokens, Claude Sonnet
5.5 at $2/$10, Anthropic list prices, November 2026).

One presentation choice changes how convincing this looks: the Try It
tab runs the customer's own message through both models side by side
instead of only showing aggregate metrics. A manager who watches the
baseline call their own legitimate message spam while the fine-tuned
model gets it right needs no statistics lecture; the leaderboard then
confirms the anecdote is the rule.

The number I was tempted to leave off is the cold-start latency. The
warm numbers make the speed story look clean, and the first request
after an idle period runs over two seconds, which muddies it. I kept the full latency distribution, cold starts
included, and I state plainly that the frontier bill at this volume
is small, because the communications team will hit those cold starts
every morning, and a cost case built on the flattering half of the
data would not survive its first week in production. Counting the true cost before making
the claim is the posture Scripture commends: "For which of you,
desiring to build a tower, does not first sit down and count the
cost, whether he has enough to complete it?" (Luke 14:28, ESV).

## Individual contribution evidence

Completed as a solo submission; every task below is my own work.

- Chose variant A and documented the customer scenario
- Authored and applied the SQL migration (`documents`, `experiments`, `predictions` in the `nlp` schema with read-only RLS)
- Prepared the dataset with Hugging Face datasets and loaded it via `db/load.py`, documenting split, tokenization, and cleaning
- Established the zero-shot baseline and recorded it as an experiments row tagged `base_model='zero_shot'`
- Fine-tuned with the Hugging Face Trainer API across three hyperparameter configurations, each persisted to `experiments`, keeping the best checkpoint
- Evaluated with accuracy and F1, reported Δ vs zero-shot with a 95% bootstrap confidence interval, and persisted the headline numbers
- Built the FastAPI service: validated `/predict` and `/predict_zero_shot` with prediction logging, `/experiments` leaderboard, `/metrics`, `/healthz`, `/version`
- Wrote all four pytest tests and both frozen fixtures
- Deployed the API and Supabase tiers and verified end to end; published the checkpoint as a release asset for reproducible builds
- Wrote the engineering report and this README
- Recorded the product presentation video
