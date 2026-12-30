CREATE TABLE IF NOT EXISTS "nyabot_sessions" (
    "id" VARCHAR(255) NOT NULL PRIMARY KEY,
    "valence" REAL NOT NULL DEFAULT 0.5,
    "arousal" REAL NOT NULL DEFAULT 0.5,
    "dominance" REAL NOT NULL DEFAULT 0.5,
    "chat_summary" TEXT NOT NULL,
    "last_speak_time" TIMESTAMP,
    last_read_time TIMESTAMP,
    group_notes TEXT NOT NULL DEFAULT '',
    notes_summarized_until TIMESTAMP,
    episodes_until TIMESTAMP,
    emotion_updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    preset VARCHAR(255) NOT NULL DEFAULT '',
    climbed_until TIMESTAMP
);

CREATE TABLE IF NOT EXISTS "nyabot_global_messages" (
    "id" INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
    "session_id" VARCHAR(255) NOT NULL REFERENCES "nyabot_sessions" ("id") ON DELETE CASCADE,
    "msg_id" VARCHAR(255) NOT NULL DEFAULT '',
    "user_id" VARCHAR(255) NOT NULL DEFAULT '',
    "user_name" VARCHAR(255) NOT NULL,
    "kind" VARCHAR(16) NOT NULL DEFAULT 'message',
    "reply_to" VARCHAR(255) NOT NULL DEFAULT '',
    "parts" TEXT NOT NULL DEFAULT '[]',
    "recall_note" TEXT NOT NULL DEFAULT '',
    "time" TIMESTAMP NOT NULL,
    "to_me" INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS "nyabot_user_profiles" (
    "id" INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
    "user_id" VARCHAR(255) NOT NULL,
    "session_id" VARCHAR(255) NOT NULL REFERENCES "nyabot_sessions" ("id") ON DELETE CASCADE,
    interaction_count INT NOT NULL DEFAULT 0,
    first_interaction_at TIMESTAMP,
    last_interaction_at TIMESTAMP,
    summary TEXT NOT NULL DEFAULT '',
    summarized_until TIMESTAMP,
    affinity REAL NOT NULL DEFAULT 0,
    affinity_updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "uid_nyabot_user_session_d33254" UNIQUE ("session_id", "user_id")
);

CREATE TABLE IF NOT EXISTS "nyabot_enabled_groups" (
    "group_id" INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL
);

CREATE TABLE IF NOT EXISTS "nyabot_token_usage" (
    "id" INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
    "session_id" VARCHAR(255) NOT NULL,
    "model_name" VARCHAR(255) NOT NULL,
    "prompt_tokens" INT NOT NULL,
    "completion_tokens" INT NOT NULL,
    "timestamp" TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    prompt_cache_hit_tokens INT NOT NULL DEFAULT 0,
    prompt_cache_miss_tokens INT NOT NULL DEFAULT 0,
    reasoning_tokens INT NOT NULL DEFAULT 0,
    finish_reason VARCHAR(64) NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS "nyabot_daily_token_usage" (
    "id" INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
    "day" DATE NOT NULL,
    "session_id" VARCHAR(255) NOT NULL,
    "model_name" VARCHAR(255) NOT NULL,
    "prompt_tokens" BIGINT NOT NULL,
    "completion_tokens" BIGINT NOT NULL,
    "prompt_cache_hit_tokens" BIGINT NOT NULL,
    "prompt_cache_miss_tokens" BIGINT NOT NULL,
    "reasoning_tokens" BIGINT NOT NULL,
    "request_count" INT NOT NULL,
    CONSTRAINT "uid_nyabot_dail_day_session" UNIQUE ("day", "session_id", "model_name")
);

CREATE TABLE IF NOT EXISTS "nyabot_memories" (
    "id" VARCHAR(36) NOT NULL PRIMARY KEY,
    "content" TEXT NOT NULL,
    "embedding" BLOB,
    "embedding_model" VARCHAR(255) NOT NULL,
    "category" VARCHAR(32) NOT NULL,
    "subject_user_id" VARCHAR(255) NOT NULL,
    "subject_user_name" VARCHAR(255) NOT NULL,
    "speaker_user_id" VARCHAR(255) NOT NULL,
    "speaker_user_name" VARCHAR(255) NOT NULL,
    "confidence" REAL NOT NULL,
    "importance" REAL NOT NULL,
    "date" INT NOT NULL,
    "expires_at" TIMESTAMP,
    "last_recalled_at" TIMESTAMP,
    "recall_count" INT NOT NULL DEFAULT 0,
    "created_at" TIMESTAMP NOT NULL,
    "updated_at" TIMESTAMP NOT NULL,
    "session_id" VARCHAR(255) NOT NULL REFERENCES "nyabot_sessions" ("id") ON DELETE CASCADE,
    source_msg_ids TEXT NOT NULL DEFAULT '',
    is_correction INT NOT NULL DEFAULT 0,
    participant_ids TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS "nyabot_persona_history" (
    "id" INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
    "scope" VARCHAR(16) NOT NULL,
    "preset" VARCHAR(255) NOT NULL DEFAULT '',
    "session_id" VARCHAR(255) NOT NULL DEFAULT '',
    "date" DATE NOT NULL,
    "text" TEXT NOT NULL,
    "changes" TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS "nyabot_persona_life" (
    "preset" VARCHAR(255) NOT NULL PRIMARY KEY,
    "text" TEXT NOT NULL,
    "last_digest" DATE,
    "pending_facts" JSON NOT NULL
);

CREATE TABLE IF NOT EXISTS "nyabot_persona_group" (
    "id" INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
    "preset" VARCHAR(255) NOT NULL,
    "text" TEXT NOT NULL,
    "journal" JSON NOT NULL,
    "digested_until" DATE,
    "session_id" VARCHAR(255) NOT NULL REFERENCES "nyabot_sessions" ("id") ON DELETE CASCADE,
    CONSTRAINT "uid_nyabot_pers_session_0b20f5" UNIQUE ("session_id", "preset")
);

CREATE TABLE IF NOT EXISTS "nyabot_stickers" (
    "digest" VARCHAR(40) NOT NULL PRIMARY KEY,
    "ext" VARCHAR(8) NOT NULL,
    "reaction" TEXT NOT NULL,
    "subject" TEXT NOT NULL,
    "tags" JSON NOT NULL,
    "source_kind" VARCHAR(16) NOT NULL DEFAULT '',
    "source_id" VARCHAR(255) NOT NULL DEFAULT '',
    "embedding" BLOB,
    "embedding_model" VARCHAR(255) NOT NULL,
    "blocked" INT NOT NULL,
    "created_at" TIMESTAMP NOT NULL,
    "last_sent_at" TIMESTAMP,
    seen_count INT NOT NULL DEFAULT 0,
    last_seen_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS "nyabot_persona_status" (
    "preset" VARCHAR(255) NOT NULL PRIMARY KEY,
    "timeline" JSON NOT NULL,
    "until" TIMESTAMP,
    "nights" JSON NOT NULL,
    "diary" JSON NOT NULL,
    "diary_until" DATE,
    plan TEXT NOT NULL DEFAULT '',
    feed JSON NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS "nyabot_threads" (
    "id" VARCHAR(36) NOT NULL PRIMARY KEY,
    "kind" VARCHAR(16) NOT NULL,
    "user_id" VARCHAR(255) NOT NULL,
    "user_name" VARCHAR(255) NOT NULL,
    "content" TEXT NOT NULL,
    "due" INT,
    "ask_from" TIMESTAMP NOT NULL,
    "forget_at" TIMESTAMP NOT NULL,
    "source_msg_ids" TEXT NOT NULL,
    "created_at" TIMESTAMP NOT NULL,
    "session_id" VARCHAR(255) NOT NULL REFERENCES "nyabot_sessions" ("id") ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS "nyabot_photos" (
    "id" INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
    "session_id" VARCHAR(255) NOT NULL,
    "preset" VARCHAR(255) NOT NULL,
    "kind" VARCHAR(16) NOT NULL,
    "request" TEXT NOT NULL,
    "caption" TEXT NOT NULL,
    "digest" VARCHAR(40) NOT NULL,
    "embedding" BLOB,
    "embedding_model" VARCHAR(255) NOT NULL,
    "created_at" TIMESTAMP NOT NULL,
    "last_sent_at" TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS "nyabot_jargon" (
    "id" INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
    "session_id" VARCHAR(255) NOT NULL REFERENCES "nyabot_sessions" ("id") ON DELETE CASCADE,
    "term" VARCHAR(64) NOT NULL,
    "norm_term" VARCHAR(64) NOT NULL,
    "meaning" TEXT NOT NULL DEFAULT '',
    "status" VARCHAR(16) NOT NULL DEFAULT 'candidate',
    "seen_count" INT NOT NULL DEFAULT 1,
    "inferred_at_count" INT NOT NULL DEFAULT 0,
    "web_checked" INT NOT NULL DEFAULT 0,
    "contexts" JSON NOT NULL DEFAULT '[]',
    "first_seen_at" TIMESTAMP NOT NULL,
    "last_seen_at" TIMESTAMP NOT NULL,
    "updated_at" TIMESTAMP NOT NULL,
    CONSTRAINT "uq_nyabot_jargon_session_term" UNIQUE ("session_id", "norm_term")
);

CREATE INDEX IF NOT EXISTS idx_token_usage_model_time ON nyabot_token_usage(model_name, timestamp);

CREATE INDEX IF NOT EXISTS idx_messages_session_time ON nyabot_global_messages(session_id, time);

CREATE INDEX IF NOT EXISTS idx_messages_session_user_time ON nyabot_global_messages(session_id, user_id, time);

CREATE UNIQUE INDEX IF NOT EXISTS uq_messages_session_msg_id ON nyabot_global_messages(session_id, msg_id);

CREATE INDEX IF NOT EXISTS "idx_messages_time" ON "nyabot_global_messages" ("time");

CREATE INDEX IF NOT EXISTS "idx_token_usage_session_time" ON "nyabot_token_usage" ("session_id", "timestamp");

CREATE INDEX IF NOT EXISTS "idx_daily_token_session_day"
    ON "nyabot_daily_token_usage" ("session_id", "day");

CREATE INDEX IF NOT EXISTS "idx_daily_token_model_day"
    ON "nyabot_daily_token_usage" ("model_name", "day");

CREATE INDEX IF NOT EXISTS "idx_memories_session_subject" ON "nyabot_memories" ("session_id", "subject_user_id");

CREATE INDEX IF NOT EXISTS "idx_memories_expires_at" ON "nyabot_memories" ("expires_at");

CREATE INDEX IF NOT EXISTS "idx_persona_history_lookup" ON "nyabot_persona_history" ("scope", "preset", "session_id", "date");

CREATE INDEX IF NOT EXISTS "idx_threads_session_forget" ON "nyabot_threads" ("session_id", "forget_at");

CREATE INDEX IF NOT EXISTS "idx_nyabot_phot_session_d3c16d" ON "nyabot_photos" ("session_id");

CREATE INDEX IF NOT EXISTS idx_jargon_session_status ON nyabot_jargon(session_id, status);
