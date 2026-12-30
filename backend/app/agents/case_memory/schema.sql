CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS cm_cases (
    case_id     text PRIMARY KEY,
    data        jsonb NOT NULL,
    search_text text NOT NULL,
    embedding   vector(__DIM__) NOT NULL,
    fingerprint text NOT NULL
);
CREATE INDEX IF NOT EXISTS cm_cases_vec ON cm_cases USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS cm_cases_fts ON cm_cases USING gin (to_tsvector('simple', search_text))
