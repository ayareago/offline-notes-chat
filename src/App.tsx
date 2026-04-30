import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { open } from "@tauri-apps/plugin-dialog";
import { Tabs } from "@base-ui/react/tabs";
import { Dialog } from "@base-ui/react/dialog";
import { Button } from "@base-ui/react/button";
import "./App.css";
import { ChatPanel, type ChatPanelMessage } from "./components/ChatPanel";
import { LoaderMatrix } from "./components/LoaderMatrix";

type InferencePing = {
  ok: boolean;
  error: string | null;
  model_count: number;
};

type FolderRow = { id: number; path: string; created_at: number };

type RagSource = {
  path: string;
  line: number;
  snippet: string;
  score: number;
};

type RagChatEvent =
  | { kind: "delta"; text: string }
  | { kind: "done"; sources: RagSource[]; topSimilarity: number }
  | { kind: "error"; message: string };

type Settings = {
  api_base: string;
  chat_model: string;
  embed_model: string;
  has_api_key: boolean;
};

const CUSTOM_MODEL = "__custom__";

/** Visible quick picks — OpenRouter ids change over time; custom field always works. */
const CHAT_MODEL_PRESETS = [
  "meta-llama/llama-3.3-70b-instruct:free",
  "meta-llama/llama-3.3-70b-instruct",
  "meta-llama/llama-3.1-8b-instruct:free",
  "google/gemma-2-9b-it:free",
  "mistralai/mistral-7b-instruct:free",
  "qwen/qwen-2.5-7b-instruct:free",
  "openai/gpt-4o-mini",
  "anthropic/claude-3.5-haiku",
];

const EMBED_MODEL_PRESETS = [
  "openai/text-embedding-3-small",
  "openai/text-embedding-3-large",
  "openai/text-embedding-ada-002",
  "baai/bge-m3",
  "baai/bge-large-en-v1.5",
  "intfloat/multilingual-e5-large",
  "google/gemini-embedding-001",
];

export default function App() {
  const [ping, setPing] = useState<InferencePing | null>(null);
  const [models, setModels] = useState<string[]>([]);
  const [folders, setFolders] = useState<FolderRow[]>([]);
  const [settings, setSettings] = useState<Settings>({
    api_base: "https://openrouter.ai/api/v1",
    chat_model: "meta-llama/llama-3.3-70b-instruct:free",
    embed_model: "openai/text-embedding-3-small",
    has_api_key: false,
  });
  const [apiBaseInput, setApiBaseInput] = useState(settings.api_base);
  const [chatModelInput, setChatModelInput] = useState(settings.chat_model);
  const [embedModelInput, setEmbedModelInput] = useState(settings.embed_model);
  const [apiKeyInput, setApiKeyInput] = useState("");
  const [messages, setMessages] = useState<ChatPanelMessage[]>([]);
  const [input, setInput] = useState("");
  const [useRag, setUseRag] = useState(true);
  const busyRef = useRef(false);
  const [busy, setBusy] = useState(false);
  const setBusyBoth = (v: boolean) => {
    busyRef.current = v;
    setBusy(v);
  };
  const [indexBusy, setIndexBusy] = useState(false);
  const [indexNote, setIndexNote] = useState<string | null>(null);
  const [helpOpen, setHelpOpen] = useState(false);

  const chatDatalistIds = useMemo(() => {
    const s = new Set<string>([...CHAT_MODEL_PRESETS, ...models]);
    return [...s].sort((a, b) => a.localeCompare(b));
  }, [models]);

  const embedDatalistIds = useMemo(() => {
    const s = new Set<string>([...EMBED_MODEL_PRESETS, ...models]);
    return [...s].sort((a, b) => a.localeCompare(b));
  }, [models]);

  const refreshPing = useCallback(async () => {
    try {
      const p = await invoke<InferencePing>("ping_inference");
      setPing(p);
      if (p.ok) {
        try {
          const m = await invoke<string[]>("list_remote_models");
          setModels(m);
        } catch {
          setModels([]);
        }
      } else {
        setModels([]);
      }
    } catch {
      setPing({
        ok: false,
        error: "Failed to reach API",
        model_count: 0,
      });
    }
  }, []);

  const loadFolders = useCallback(async () => {
    const f = await invoke<FolderRow[]>("list_folders");
    setFolders(f);
  }, []);

  const loadSettings = useCallback(async () => {
    const s = await invoke<Settings>("get_settings");
    setSettings(s);
    setApiBaseInput(s.api_base);
    setChatModelInput(s.chat_model);
    setEmbedModelInput(s.embed_model);
    setApiKeyInput("");
  }, []);

  useEffect(() => {
    void refreshPing();
    void loadFolders();
    void loadSettings();
    const t = setInterval(() => void refreshPing(), 20000);
    return () => clearInterval(t);
  }, [refreshPing, loadFolders, loadSettings]);

  async function pickFolder() {
    const dir = await open({ directory: true, multiple: false, title: "Notes folder" });
    if (typeof dir === "string" && dir.length > 0) {
      await invoke("add_folder", { path: dir });
      await loadFolders();
      setIndexNote("Folder added — indexing in background.");
    }
  }

  async function removeFolder(id: number) {
    await invoke("remove_folder", { id });
    await loadFolders();
  }

  async function runReindex() {
    setIndexBusy(true);
    setIndexNote(null);
    try {
      const r = await invoke<{
        files_scanned: number;
        files_indexed: number;
        chunks_written: number;
      }>("reindex");
      setIndexNote(
        `Indexed ${r.files_indexed} changed files (${r.files_scanned} scanned), ${r.chunks_written} chunks.`,
      );
    } catch (e) {
      setIndexNote(String(e));
    } finally {
      setIndexBusy(false);
    }
  }

  async function saveSettings() {
    await invoke("set_settings", {
      apiBase: apiBaseInput.trim() || null,
      chatModel: chatModelInput,
      embedModel: embedModelInput,
      apiKey: apiKeyInput.trim() || null,
    });
    await loadSettings();
    await refreshPing();
  }

  async function send() {
    const text = input.trim();
    if (!text || busyRef.current) return;
    const ragOn = useRag;
    setInput("");
    setBusyBoth(true);
    setMessages((m) => [...m, { role: "user", content: text }, { role: "assistant", content: "" }]);

    const unlisten = await listen<RagChatEvent>("rag-chat", (ev) => {
      const p = ev.payload;
      if (p.kind === "delta") {
        setMessages((m) => {
          const next = [...m];
          const last = next[next.length - 1];
          if (last?.role === "assistant") {
            next[next.length - 1] = { ...last, content: last.content + p.text };
          }
          return next;
        });
      } else if (p.kind === "done") {
        const meta =
          ragOn && p.sources.length > 0
            ? `Top match score ${p.topSimilarity.toFixed(2)} · ${p.sources.length} context snippets`
            : undefined;
        setMessages((m) => {
          const next = [...m];
          const last = next[next.length - 1];
          if (last?.role === "assistant") {
            next[next.length - 1] = { ...last, meta };
          }
          return next;
        });
        void unlisten();
        setBusyBoth(false);
      } else if (p.kind === "error") {
        setMessages((m) => {
          const next = [...m];
          const last = next[next.length - 1];
          if (last?.role === "assistant") {
            next[next.length - 1] = {
              role: "assistant",
              content: `Error: ${p.message}`,
            };
          }
          return next;
        });
        void unlisten();
        setBusyBoth(false);
      }
    });

    try {
      await invoke("rag_chat_stream", { message: text, useRag: ragOn });
    } catch (e) {
      void unlisten();
      setMessages((m) => {
        const next = [...m];
        const last = next[next.length - 1];
        if (last?.role === "assistant") {
          next[next.length - 1] = {
            role: "assistant",
            content: `Error: ${String(e)}`,
          };
        }
        return next;
      });
      setBusyBoth(false);
    }
  }

  const pingLabel = ping
    ? ping.ok
      ? `API ok · ${ping.model_count} models`
      : ping.error ?? "API offline"
    : "Checking API…";

  return (
    <div className="app-shell">
      <header className="app-header">
        <span className="app-title">Notes Chat</span>
        <span
          className={`ollama-pill ${ping?.ok ? "ok" : ping ? "err" : ""}`}
          title={pingLabel}
        >
          {pingLabel}
        </span>
        <Button className="btn btn-ghost" onClick={() => setHelpOpen(true)}>
          API help
        </Button>
      </header>

      <Tabs.Root className="tabs-root" defaultValue="chat">
        <Tabs.List className="tabs-list">
          <Tabs.Tab className="tabs-tab" value="chat">
            Chat
          </Tabs.Tab>
          <Tabs.Tab className="tabs-tab" value="library">
            Folders & index
          </Tabs.Tab>
          <Tabs.Tab className="tabs-tab" value="models">
            Models
          </Tabs.Tab>
        </Tabs.List>

        <Tabs.Panel className="tabs-panel" value="chat">
          <ChatPanel
            messages={messages}
            busy={busy}
            useRag={useRag}
            onUseRagChange={setUseRag}
            chatModelLabel={settings.chat_model}
            input={input}
            onInputChange={setInput}
            onSend={() => void send()}
          />
        </Tabs.Panel>

        <Tabs.Panel className="tabs-panel" value="library">
          <p style={{ fontSize: 13, color: "var(--text-secondary)", marginTop: 0 }}>
            Markdown and plain text (.md, .txt, .mdx) are indexed. A background
            watcher refreshes watches every ~25s and reindexes after file events
            (debounced).
          </p>
          <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
            <button type="button" className="btn btn-primary" onClick={() => void pickFolder()}>
              Add folder
            </button>
            <button
              type="button"
              className="btn"
              disabled={indexBusy}
              onClick={() => void runReindex()}
            >
              {indexBusy ? "Indexing…" : "Reindex now"}
            </button>
          </div>
          {indexNote && (
            <p style={{ fontSize: 13, color: "var(--text-secondary)" }}>{indexNote}</p>
          )}
          {indexBusy && <LoaderMatrix label="Embedding chunks" />}
          <ul className="library-list">
            {folders.map((f) => (
              <li key={f.id} className="library-item">
                <span style={{ wordBreak: "break-all" }}>{f.path}</span>
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() => void removeFolder(f.id)}
                >
                  Remove
                </button>
              </li>
            ))}
          </ul>
        </Tabs.Panel>

        <Tabs.Panel className="tabs-panel" value="models">
          <div className="settings-grid">
            <div className="field">
              <label htmlFor="api-base">API base URL</label>
              <input
                id="api-base"
                value={apiBaseInput}
                onChange={(e) => setApiBaseInput(e.target.value)}
                placeholder="https://openrouter.ai/api/v1"
              />
            </div>
            <div className="field">
              <label htmlFor="api-key">OpenRouter API key</label>
              <input
                id="api-key"
                type="password"
                autoComplete="off"
                value={apiKeyInput}
                onChange={(e) => setApiKeyInput(e.target.value)}
                placeholder={settings.has_api_key ? "•••• (saved; enter to replace)" : "sk-or-…"}
              />
              {settings.has_api_key && (
                <p style={{ fontSize: 11, color: "var(--text-muted)", margin: "4px 0 0" }}>
                  Key is set (env or saved). Leave blank to keep; or set{" "}
                  <code>OPENROUTER_API_KEY</code>.
                </p>
              )}
            </div>
            <div className="field">
              <label htmlFor="chat-model-preset">Chat model</label>
              <select
                id="chat-model-preset"
                value={
                  CHAT_MODEL_PRESETS.includes(chatModelInput) ? chatModelInput : CUSTOM_MODEL
                }
                onChange={(e) => {
                  const v = e.target.value;
                  if (v !== CUSTOM_MODEL) setChatModelInput(v);
                }}
              >
                <option value={CUSTOM_MODEL}>Custom (type any model id below)</option>
                {CHAT_MODEL_PRESETS.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
              <input
                id="chat-model"
                value={chatModelInput}
                onChange={(e) => setChatModelInput(e.target.value)}
                list="model-list-chat"
                placeholder="Model id from OpenRouter…"
                aria-label="Chat model id"
              />
              <p style={{ fontSize: 11, color: "var(--text-muted)", margin: "6px 0 0" }}>
                Quick pick above, or type here — with API connected, the browser suggests matches
                from {models.length > 0 ? `${models.length} remote` : "remote"} models (datalist).
              </p>
            </div>
            <div className="field">
              <label htmlFor="embed-model-preset">Embedding model</label>
              <select
                id="embed-model-preset"
                value={
                  EMBED_MODEL_PRESETS.includes(embedModelInput) ? embedModelInput : CUSTOM_MODEL
                }
                onChange={(e) => {
                  const v = e.target.value;
                  if (v !== CUSTOM_MODEL) setEmbedModelInput(v);
                }}
              >
                <option value={CUSTOM_MODEL}>Custom (type any model id below)</option>
                {EMBED_MODEL_PRESETS.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
              <input
                id="embed-model"
                value={embedModelInput}
                onChange={(e) => setEmbedModelInput(e.target.value)}
                list="model-list-embed"
                placeholder="Embedding model id from OpenRouter…"
                aria-label="Embedding model id"
              />
              <p style={{ fontSize: 11, color: "var(--text-muted)", margin: "6px 0 0" }}>
                Quick pick above, or type here — with API connected, the browser suggests matches
                from {models.length > 0 ? `${models.length} remote` : "remote"} models (datalist).
                After you change the embedding model, run <strong>Reindex</strong>.
              </p>
            </div>
            <datalist id="model-list-chat">
              {chatDatalistIds.map((m) => (
                <option key={m} value={m} />
              ))}
            </datalist>
            <datalist id="model-list-embed">
              {embedDatalistIds.map((m) => (
                <option key={m} value={m} />
              ))}
            </datalist>
            <button type="button" className="btn btn-primary" onClick={() => void saveSettings()}>
              Save settings
            </button>
            <p style={{ fontSize: 12, color: "var(--text-muted)", margin: 0 }}>
              Defaults target OpenRouter free chat; embedding model may be paid — pick $0
              models on{" "}
              <a href="https://openrouter.ai/models" target="_blank" rel="noreferrer">
                openrouter.ai/models
              </a>
              . Change embed model → run <strong>Reindex</strong>.
            </p>
          </div>
        </Tabs.Panel>
      </Tabs.Root>

      <Dialog.Root
        open={helpOpen}
        onOpenChange={(open) => setHelpOpen(open)}
      >
        <Dialog.Portal>
          <Dialog.Backdrop className="dialog-backdrop" />
          <Dialog.Popup className="dialog-popup">
            <Dialog.Title className="dialog-title">OpenRouter</Dialog.Title>
            <Dialog.Description className="dialog-desc">
              Chat streams from <code>POST …/chat/completions</code> (OpenAI-compatible).
              Embeddings use <code>POST …/embeddings</code> for indexing and RAG. Set your API
              key in <strong>Models</strong> or environment variable{" "}
              <code>OPENROUTER_API_KEY</code>. Optional: <code>OPENROUTER_HTTP_REFERER</code>,{" "}
              <code>OPENROUTER_APP_TITLE</code>. Free models have rate limits — large reindexes
              may return 429 (the app retries with backoff). For local-only inference later,
              point <strong>API base URL</strong> at an OpenAI-compatible local server and
              reindex after changing the embedding model.
            </Dialog.Description>
            <div className="dialog-actions">
              <Dialog.Close className="btn">Close</Dialog.Close>
            </div>
          </Dialog.Popup>
        </Dialog.Portal>
      </Dialog.Root>
    </div>
  );
}
