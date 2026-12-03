# Model Card: SMS Spam Classifier

## Model details
- **Serving model:** `distilbert-base-uncased` fine-tuned for binary
  SMS spam classification (spam vs ham). Deployed checkpoint: lr 5e-5,
  batch 16, 2 epochs, selected by validation F1 (0.9740).
- **Baseline:** zero-shot `typeform/distilbert-base-uncased-mnli`
  asked "this text message is spam / ham", kept for live comparison.
- **Developed for:** CST-435 (Search Engines and Data Mining), as the
  backend of the FineTuneFleet cost-and-quality demo.

## Intended use
Classify short English SMS-style messages for a small communications
team's inbound form, and teach the fine-tuned-vs-frontier tradeoff.
Not a content-moderation system, not for messages with legal
consequences, and never the sole reason to silently discard a message.

## Training data
SMS Spam Collection (`ucirvine/sms_spam`): 5,574 messages collected
in the 2000s, largely UK English; 5,157 unique after cleaning (653
spam). Seeded 70/15/15 train/validation/test split, stored in the
Supabase `documents` table.

## Evaluation
On the 774-message held-out test split: spam F1 0.9592 with a 95%
bootstrap confidence interval of [0.9282, 0.9854], accuracy 0.9897.
The zero-shot baseline scores F1 0.2456 [0.2046, 0.2887] on the same
split. All runs are recorded in the `experiments` table.

## Limitations and bias
- The corpus is dated, UK-centric English. Slang, other dialects,
  code-switched, or non-English messages are out of distribution; the
  likeliest harm is a false spam flag on a legitimate message from an
  underrepresented writer.
- Confidence is a softmax score, not calibrated truth, especially off
  distribution.
- 128-token truncation: unusually long messages are judged on their
  first 128 tokens.

## Privacy and data handling
The service logs the SHA-256 hash of each message, both models'
labels, and server-side latency. The message text is never persisted
by the serving path. The dashboard tier holds only a read-only key
and stores nothing.
