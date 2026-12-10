import { useEffect, useRef, useState } from 'react'
import type { KeyboardEvent } from 'react'
import { api } from '../lib/api'
import { X } from './icons'

// Ghost text and textarea must wrap identically; scrollbar-gutter keeps their widths equal.
const TEXT_LAYOUT =
  'whitespace-pre-wrap break-words text-[15.5px] leading-[1.75] [scrollbar-gutter:stable]'

// Shown only while the text still equals base, so any edit or file switch hides it.
type Suggestion = { base: string; text: string }

export type OpenFile = { id: string; name: string }

type EditorProps = {
  openFiles: OpenFile[]
  activeId: string | null
  content: string
  wordCount: number
  style: string
  autocompleteDelayMs: number
  onSelect: (id: string) => void
  onClose: (id: string) => void
  onChange: (value: string) => void
}

export default function Editor({
  openFiles,
  activeId,
  content,
  wordCount,
  style,
  autocompleteDelayMs,
  onSelect,
  onClose,
  onChange,
}: EditorProps) {
  const activeName =
    openFiles.find((file) => file.id === activeId)?.name ?? null

  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const ghostRef = useRef<HTMLDivElement>(null)
  const requestRef = useRef<AbortController | null>(null)
  const [suggestion, setSuggestion] = useState<Suggestion | null>(null)
  const ghost = suggestion?.base === content ? suggestion.text : ''

  useEffect(() => {
    const textarea = textareaRef.current
    if (!textarea || !content.trim()) return
    const timer = setTimeout(() => {
      const atEnd =
        textarea.selectionStart === content.length && textarea.selectionEnd === content.length
      if (document.activeElement !== textarea || !atEnd) return
      const controller = new AbortController()
      requestRef.current = controller
      const endsWithSpace = /\s$/.test(content)
      api
        .autocomplete(content, style, controller.signal, (soFar) => {
          setSuggestion({ base: content, text: endsWithSpace ? soFar.trimStart() : soFar })
        })
        .catch((error: unknown) => {
          if (!controller.signal.aborted) console.warn('autocomplete failed', error)
        })
    }, autocompleteDelayMs)
    return () => {
      clearTimeout(timer)
      requestRef.current?.abort()
      requestRef.current = null
    }
  }, [content, style, activeId, autocompleteDelayMs])

  const dismiss = () => {
    requestRef.current?.abort()
    requestRef.current = null
    setSuggestion(null)
  }

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (!ghost) return
    if (event.key === 'Tab') {
      event.preventDefault()
      setSuggestion(null)
      onChange(content + ghost)
    } else if (event.key === 'Escape') {
      event.preventDefault()
      dismiss()
    }
  }

  const handleSelect = () => {
    const textarea = textareaRef.current
    if (ghost && textarea && textarea.selectionStart !== content.length) dismiss()
  }

  const syncScroll = () => {
    if (ghostRef.current && textareaRef.current) {
      ghostRef.current.scrollTop = textareaRef.current.scrollTop
    }
  }

  return (
    <section className="rise rise-2 flex h-full min-w-0 flex-1 flex-col border-x border-line bg-base-950">
      {/* open files */}
      {openFiles.length > 0 && (
        <div className="flex h-11 shrink-0 items-end gap-1 overflow-x-auto border-b border-line bg-base-900 px-2">
          {openFiles.map((file) => {
            const isActive = file.id === activeId
            return (
              <div
                key={file.id}
                className={`group flex h-9 items-center gap-1.5 rounded-t-md px-3 text-[13px] ${
                  isActive
                    ? 'border border-b-0 border-line bg-base-950 text-text'
                    : 'text-muted hover:text-text'
                }`}
              >
                <button onClick={() => onSelect(file.id)} className="flex items-center">
                  {file.name}
                </button>
                <button
                  onClick={() => onClose(file.id)}
                  aria-label={`Close ${file.name}`}
                  className={`rounded p-0.5 transition-opacity hover:bg-base-700 ${
                    isActive ? 'opacity-60' : 'opacity-0 group-hover:opacity-60'
                  }`}
                >
                  <X size={12} />
                </button>
              </div>
            )
          })}
        </div>
      )}

      {/* writing surface */}
      {activeId === null ? (
        <div className="flex flex-1 items-center justify-center text-[14px] text-muted">
          Select a file, or create a new one.
        </div>
      ) : (
        <div className="min-h-0 flex-1 overflow-y-auto">
          <div className="mx-auto h-full max-w-[78ch] px-8 py-6">
            <div className="relative h-full">
              <div
                ref={ghostRef}
                aria-hidden="true"
                className={`pointer-events-none absolute inset-0 overflow-hidden ${TEXT_LAYOUT}`}
              >
                <span className="invisible">{content}</span>
                <span className="text-muted">{ghost}</span>
              </div>
              <textarea
                ref={textareaRef}
                value={content}
                onChange={(event) => onChange(event.target.value)}
                onKeyDown={handleKeyDown}
                onSelect={handleSelect}
                onScroll={syncScroll}
                placeholder="Start writing…"
                aria-label="File contents"
                className={`relative h-full w-full resize-none bg-transparent text-text outline-none placeholder:text-muted/60 ${TEXT_LAYOUT}`}
              />
            </div>
          </div>
        </div>
      )}

      {/* status bar */}
      <div className="flex h-9 shrink-0 items-center justify-between gap-3 border-t border-line bg-base-900 px-4">
        <span className="truncate text-[20px] font-semibold text-accent">
          {activeName ?? ''}
        </span>
        {activeId !== null && (
          <span className="shrink-0 text-[20px] font-semibold text-accent">
            {wordCount} {wordCount === 1 ? 'word' : 'words'}
          </span>
        )}
      </div>
    </section>
  )
}
