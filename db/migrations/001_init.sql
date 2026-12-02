-- Three-cloud NLP assignment (variant A: SMS spam classification,
-- fine-tuned distilbert vs zero-shot baseline). Tables live in their
-- own `nlp` schema (free tier caps active Supabase projects at two);
-- the schema is exposed through PostgREST alongside `public`.

create schema if not exists nlp;

-- The training corpus with split labels.
create table if not exists nlp.documents (
    id bigint generated always as identity primary key,
    text text not null,
    label_or_summary text not null,           -- 'spam' | 'ham'
    split text not null check (split in ('train', 'validation', 'test'))
);

-- One row per Trainer run (and one for the zero-shot baseline).
create table if not exists nlp.experiments (
    id uuid primary key default gen_random_uuid(),
    base_model text not null,                 -- 'distilbert-base-uncased'
                                              -- or 'zero_shot'
    lr double precision,                      -- null for zero_shot
    batch_size integer,
    epochs integer,
    headline_metric double precision not null, -- F1 on the spam class
    duration_seconds double precision not null,
    metrics jsonb not null default '{}',      -- accuracy, f1, CI bounds
    checkpoint_path text,                     -- storage path of weights
    created_at timestamptz not null default now()
);

-- Audit trail: hash only, never the original message text.
create table if not exists nlp.predictions (
    id uuid primary key default gen_random_uuid(),
    request_hash text not null,               -- SHA-256 of the input text
    fine_tuned_output text,                   -- 'spam' | 'ham'
    zero_shot_output text,
    latency_ms double precision not null,
    served_by_experiment_id uuid not null
        references nlp.experiments(id) on delete cascade,
    created_at timestamptz not null default now()
);

create index if not exists idx_nlp_documents_split on nlp.documents (split);
create index if not exists idx_nlp_predictions_created
    on nlp.predictions (created_at desc);
create index if not exists idx_nlp_experiments_metric
    on nlp.experiments (headline_metric desc);

-- PostgREST roles need explicit privileges in a non-default schema.
grant usage on schema nlp to anon, authenticated, service_role;
grant select on all tables in schema nlp to anon, authenticated;
grant all on all tables in schema nlp to service_role;
grant usage, select on all sequences in schema nlp to service_role;
alter default privileges in schema nlp
    grant select on tables to anon, authenticated;
alter default privileges in schema nlp
    grant all on tables to service_role;

-- RLS: anon may only read. Writes go through the API service-role key.
alter table nlp.documents enable row level security;
alter table nlp.experiments enable row level security;
alter table nlp.predictions enable row level security;

create policy anon_read_documents on nlp.documents
    for select to anon using (true);
create policy anon_read_experiments on nlp.experiments
    for select to anon using (true);
create policy anon_read_predictions on nlp.predictions
    for select to anon using (true);
