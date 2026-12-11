import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { api, type ApiConfig, type ChatMessage, type Notice } from '../lib/api'
import { ArrowUp, AtSign, FileText, ShieldAlert, X } from './icons'

// Grammar runs from the editor ("Check grammar"), where changes are accepted or rejected.
export type ChatTask = 'qa' | 'feedback'

type DisplayMessage = ChatMessage & { attachments?: string[]; notices?: Notice[] }

const MODES: { label: string; task: ChatTask }[] = [
  { label: 'Q&A', task: 'qa' },
  { label: 'Feedback', task: 'feedback' },
]

const STYLE_KEY = 'localquill.style'
const DEFAULT_STYLES = ['formal', 'fiction']

// Browser storage can be blocked (private windows, cleared site data); the default style is used then.
function loadStyle(): string {
  try {
    return localStorage.getItem(STYLE_KEY) ?? DEFAULT_STYLES[0]
  } catch {
    return DEFAULT_STYLES[0]
  }
}

function saveStyle(style: string) {
  try {
    localStorage.setItem(STYLE_KEY, style)
  } catch {
    // Not persisted; the choice still holds until the page reloads.
  }
}

const capitalize = (word: string) => word.charAt(0).toUpperCase() + word.slice(1)

type ChatProps = {
  config: ApiConfig | null
  files: string[]
  task: ChatTask
  onTaskChange: (task: ChatTask) => void
  attached: string[]
  onAttach: (path: string) => void
  onDetach: (path: string) => void
  // Messages from elsewhere in the app (e.g. a grammar check summary), shown as Quill's.
  inbox?: { id: number; content: string } | null
}

export default function Chat({
  config,
  files,
  task,
  onTaskChange,
  attached,
  onAttach,
  onDetach,
  inbox,
}: ChatProps) {
  const [messages, setMessages] = useState<DisplayMessage[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [pickerOpen, setPickerOpen] = useState(false)
  const [style, setStyle] = useState(loadStyle)
  const scrollRef = useRef<HTMLDivElement>(null)

  const mode = MODES.find((entry) => entry.task === task) ?? MODES[0]
  const styles = config?.styles?.length ? config.styles : DEFAULT_STYLES
  // A stored style the API no longer offers falls back to the first one.
  const activeStyle = styles.includes(style) ? style : styles[0]
  const model = config?.tasks[activeStyle]?.[task]?.model ?? 'model'

  const chooseStyle = (next: string) => {
    setStyle(next)
    saveStyle(next)
  }

  const [seenInbox, setSeenInbox] = useState(0)
  if (inbox && inbox.id !== seenInbox) {
    setSeenInbox(inbox.id)
    setMessages((current) => [...current, { role: 'assistant', content: inbox.content }])
  }

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight })
  }, [messages, busy])

  const send = async () => {
    const text = input.trim()
    if ((!text && attached.length === 0) || busy) return
    const history = messages
      .slice(-6)
      .map(({ role, content }) => ({ role, content }))
    setMessages((current) => [
      ...current,
      { role: 'user', content: text, attachments: attached },
    ])
    setInput('')
    setBusy(true)
    try {
      const response = await api.chat({
        task,
        style: activeStyle,
        text,
        history,
        contextPaths: attached,
      })
      setMessages((current) => [
        ...current,
        { role: 'assistant', content: response.result, notices: response.notices },
      ])
    } catch (reason) {
      setMessages((current) => [
        ...current,
        { role: 'assistant', content: `Error: ${(reason as Error).message}` },
      ])
    } finally {
      setBusy(false)
    }
  }

  return (
    <aside className="rise rise-3 flex h-full min-h-0 flex-col bg-base-900">
      {/* header */}
      <div className="flex h-11 shrink-0 items-center justify-between gap-2 border-b border-line px-4">
        <span className="min-w-0 truncate rounded-full border border-line px-2 py-0.5 text-[12px] text-muted">
          {model}
        </span>
        <div
          className="flex shrink-0 rounded-full border border-line p-0.5"
          role="group"
          aria-label="Writing style"
        >
          {styles.map((entry) => (
            <button
              key={entry}
              onClick={() => chooseStyle(entry)}
              aria-pressed={entry === activeStyle}
              title={`Use the ${entry} style guides and editing rules`}
              className={`rounded-full px-2.5 py-0.5 text-[12px] whitespace-nowrap transition-colors ${
                entry === activeStyle
                  ? 'bg-accent font-semibold text-base-950'
                  : 'text-muted hover:text-text'
              }`}
            >
              {capitalize(entry)}
            </button>
          ))}
        </div>
      </div>

      {/* conversation */}
      <div ref={scrollRef} className="min-h-0 flex-1 space-y-6 overflow-y-auto p-4">
        {messages.length === 0 && (
          <p className="text-[13px] leading-relaxed text-muted/70">
            Ask a question about your reference documents, or attach a file to check it
            against your outline.
          </p>
        )}

        {messages.map((message, index) =>
          message.role === 'user' ? (
            <div
              key={index}
              className="ml-auto max-w-[88%] rounded-lg bg-base-800 px-3 py-2"
            >
              {message.attachments && message.attachments.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {message.attachments.map((path) => (
                    <span
                      key={path}
                      className="inline-flex items-center gap-1.5 rounded-md bg-base-700/70 px-1.5 py-0.5 text-[12px] text-text"
                    >
                      <FileText size={12} className="text-muted" />
                      {path.split('/').pop()}
                    </span>
                  ))}
                </div>
              )}
              {message.content && (
                <p
                  className={`text-[14px] whitespace-pre-wrap text-text ${
                    message.attachments?.length ? 'mt-1.5' : ''
                  }`}
                >
                  {message.content}
                </p>
              )}
            </div>
          ) : (
            <div key={index}>
              <div className="mb-1.5 text-[12px] font-medium text-muted">Quill</div>
              <div className="chat-markdown">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>
                  {message.content}
                </ReactMarkdown>
              </div>
              {message.notices && message.notices.length > 0 && (
                <div
                  role="status"
                  className="mt-2 rounded-md border border-warn-line bg-warn-soft px-3 py-2 text-[12px] text-text"
                >
                  <div className="mb-1 flex items-center gap-1.5 font-medium text-warn">
                    <ShieldAlert size={14} />
                    Withheld by the safety filter
                  </div>
                  <ul className="space-y-1">
                    {message.notices.map((notice, noticeIndex) => (
                      <li key={noticeIndex}>{notice.message}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          ),
        )}

        {busy && (
          <div>
            <div className="mb-1.5 text-[12px] font-medium text-muted">Quill</div>
            <p className="animate-pulse text-[14px] text-muted">Thinking…</p>
          </div>
        )}
      </div>

      {/* composer */}
      <div className="relative shrink-0 border-t border-line p-3">
        {pickerOpen && (
          <div className="absolute bottom-full left-3 z-10 mb-2 max-h-64 w-72 overflow-y-auto rounded-lg border border-line bg-base-850 p-1 shadow-lg">
            {files.filter((path) => !attached.includes(path)).length === 0 && (
              <p className="px-2 py-1.5 text-[12px] text-muted/60">
                No files to attach
              </p>
            )}
            {files
              .filter((path) => !attached.includes(path))
              .map((path) => (
                <button
                  key={path}
                  onClick={() => {
                    onAttach(path)
                    setPickerOpen(false)
                  }}
                  className="block w-full truncate rounded-md px-2 py-1.5 text-left text-[13px] text-muted hover:bg-base-800 hover:text-text"
                >
                  {path}
                </button>
              ))}
          </div>
        )}

        <div className="rounded-xl border border-line bg-base-850 transition-colors focus-within:border-accent/50">
          {attached.length > 0 && (
            <div className="flex flex-wrap gap-1.5 px-2.5 pt-2.5">
              {attached.map((path) => (
                <span
                  key={path}
                  className="flex max-w-full items-center gap-1.5 rounded-md bg-base-700/70 py-1 pr-1 pl-2 text-[12px] text-text"
                >
                  <FileText size={12} className="shrink-0 text-muted" />
                  <span className="truncate">{path.split('/').pop()}</span>
                  <button
                    aria-label={`Remove ${path}`}
                    onClick={() => onDetach(path)}
                    className="shrink-0 rounded p-0.5 text-muted hover:text-text"
                  >
                    <X size={12} />
                  </button>
                </span>
              ))}
            </div>
          )}

          <textarea
            rows={2}
            value={input}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault()
                void send()
              }
            }}
            placeholder={
              task === 'qa'
                ? 'Ask about your documents…'
                : attached.length > 0
                  ? 'Optional note. The attached file will be reviewed'
                  : `Paste text for ${mode.label.toLowerCase()}…`
            }
            className="mt-1 w-full resize-none bg-transparent px-3 py-1.5 text-[14px] text-text outline-none placeholder:text-muted/50"
          />

          <div className="flex items-center gap-1.5 px-2 pb-2">
            <button
              aria-label="Add context"
              title="Add context file"
              onClick={() => setPickerOpen((open) => !open)}
              className={`flex size-7 shrink-0 items-center justify-center rounded-full border text-muted transition-colors hover:text-text ${
                pickerOpen
                  ? 'border-accent/60 text-text'
                  : 'border-line hover:border-base-700'
              }`}
            >
              <AtSign size={13} />
            </button>
            <div
              className="flex min-w-0 rounded-full border border-line p-0.5"
              role="group"
              aria-label="Assistant mode"
            >
              {MODES.map((m) => (
                <button
                  key={m.task}
                  onClick={() => onTaskChange(m.task)}
                  aria-pressed={m.task === task}
                  className={`rounded-full px-2.5 py-1 text-[12px] whitespace-nowrap transition-colors ${
                    m.task === task
                      ? 'bg-accent font-semibold text-base-950'
                      : 'text-muted hover:text-text'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
            <button
              onClick={() => void send()}
              disabled={busy}
              aria-label="Send"
              className="ml-auto flex size-7 shrink-0 items-center justify-center rounded-full bg-accent text-base-950 transition-colors hover:bg-accent-bright disabled:opacity-40"
            >
              <ArrowUp size={14} />
            </button>
          </div>
        </div>
      </div>
    </aside>
  )
}
