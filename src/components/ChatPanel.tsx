import { useEffect, useRef } from "react";
import { motion, useReducedMotion } from "framer-motion";
import { LoaderMatrix } from "./LoaderMatrix";

export type ChatPanelMessage = {
  role: "user" | "assistant";
  content: string;
  meta?: string;
};

type ChatPanelProps = {
  messages: ChatPanelMessage[];
  busy: boolean;
  useRag: boolean;
  onUseRagChange: (value: boolean) => void;
  chatModelLabel: string;
  input: string;
  onInputChange: (value: string) => void;
  onSend: () => void;
};

export function ChatPanel({
  messages,
  busy,
  useRag,
  onUseRagChange,
  chatModelLabel,
  input,
  onInputChange,
  onSend,
}: ChatPanelProps) {
  const reduceMotion = useReducedMotion();
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
  }, [messages, busy]);

  return (
    <div className="chat-layout">
      <div className="chat-toolbar">
        <label>
          <input
            type="checkbox"
            className="checkbox-rag"
            checked={useRag}
            onChange={(e) => onUseRagChange(e.target.checked)}
          />
          Use notes (RAG)
        </label>
        <span className="chat-toolbar-model">
          Chat model: <strong>{chatModelLabel}</strong>
        </span>
      </div>

      <div ref={scrollRef} className="scroll-viewport chat-scroll-viewport">
        <div className="scroll-content chat-scroll-content">
          {messages.length === 0 && (
            <div className="chat-empty">
              <h2 className="chat-empty-title">Notes Chat</h2>
              <p className="chat-empty-lead">
                Ask questions about your indexed notes. Answers stream from your configured model.
              </p>
              <p className="chat-empty-hint">
                Add folders under <em>Folders &amp; index</em>, run <strong>Reindex</strong>, then type
                below.
              </p>
            </div>
          )}
          {messages.map((msg, i) => {
            const isStreamingSlot =
              msg.role === "assistant" &&
              msg.content === "" &&
              busy &&
              i === messages.length - 1;

            return (
              <motion.div
                key={i}
                className={`msg ${msg.role === "user" ? "msg-user" : "msg-assistant"}`}
                initial={reduceMotion ? false : { opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                transition={
                  reduceMotion
                    ? { duration: 0 }
                    : { duration: 0.22, ease: [0.22, 1, 0.36, 1] }
                }
              >
                {isStreamingSlot && (
                  <div className="msg-streaming-row" aria-live="polite">
                    <span className="stream-shimmer" aria-hidden />
                    <LoaderMatrix label="Streaming…" />
                  </div>
                )}
                {msg.content !== "" && <div className="msg-body">{msg.content}</div>}
                {msg.meta && <div className="msg-meta">{msg.meta}</div>}
              </motion.div>
            );
          })}
        </div>
      </div>

      <div className="chat-composer-shell">
        <textarea
          className="chat-input"
          value={input}
          onChange={(e) => onInputChange(e.target.value)}
          placeholder="Message…"
          rows={3}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              onSend();
            }
          }}
        />
        <button type="button" className="btn btn-primary chat-send" disabled={busy} onClick={onSend}>
          Send
        </button>
      </div>
    </div>
  );
}
