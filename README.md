# Notes Chat

Windows desktop app: **Tauri 2** + **React**, local **SQLite** index, and **OpenRouter** (OpenAI-compatible HTTPS) for **streaming chat** and **embeddings**. Notes stay on disk; model calls go to the API you configure.

## Setup

1. Create an [OpenRouter](https://openrouter.ai/) API key (free-tier models available).
2. `npm install`
3. Optional: set `OPENROUTER_API_KEY` instead of saving the key in the app.
4. `npm run tauri dev`

In the app, open **Models**, confirm **API base URL** (default `https://openrouter.ai/api/v1`), set **chat** and **embedding** model ids, save, then add folders under **Folders & index** and run **Reindex**.

## Defaults

- Chat: `meta-llama/llama-3.3-70b-instruct:free` (change if rate-limited or unavailable).
- Embeddings: `openai/text-embedding-3-small` (often low cost; pick a $0 embedding on OpenRouter if you need strictly free — then **reindex**).

## Streaming

Assistant replies stream over the Tauri `rag-chat` event (`delta` chunks, then `done` with RAG source metadata).

## Build

`npm run tauri build` (MSI/NSIS on Windows).

## Later: local / private inference

Point **API base URL** at any **OpenAI-compatible** server (including a future local stack). If you change the **embedding** model or provider, run **Reindex** so vectors stay consistent.

## Optional environment variables

| Variable | Purpose |
|----------|---------|
| `OPENROUTER_API_KEY` | API key (overrides saved key) |
| `OPENROUTER_HTTP_REFERER` | `Referer` header for OpenRouter |
| `OPENROUTER_APP_TITLE` | `X-Title` header |

## License

[MIT](LICENSE)
