import { useEffect, useRef, useState } from 'react'
import type { KeyboardEvent } from 'react'
import { api } from '../lib/api'
import {
  buildSegments,
  changeIds,
  compose,
  focusChange,
  type Decision,
  type Review,
} from '../lib/grammarDiff'
import { ReviewBar, ReviewText } from './GrammarReview'
import { SpellCheck, X } from './icons'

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
  onGrammarDone?: (summary: string) => void
}

// While a check runs the textarea is read-only, so the file cannot drift from what was sent.
type Checking = { path: string; controller: AbortController }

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
  onGrammarDone,
}: EditorProps) {
  const activeName =
    openFiles.find((file) => file.id === activeId)?.name ?? null
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  // The change the user is on (last focused), so the < > arrows step from there.
  const currentChange = useRef(-1)
  const [checkingState, setChecking] = useState<Checking | null>(null)
  const [reviewState, setReview] = useState<Review | null>(null)
  // A check or review of a file whose tab was closed is dropped.
  const isOpen = (path: string) => openFiles.some((file) => file.id === path)
  const checking = checkingState && isOpen(checkingState.path) ? checkingState : null
  const review = reviewState && isOpen(reviewState.path) ? reviewState : null
  const [grammarError, setGrammarError] = useState<string | null>(null)

  const reviewing = review !== null && review.path === activeId
  const busyHere = checking !== null && checking.path === activeId
  // One check or review at a time; other files stay editable meanwhile.
  const blockedElsewhere =
    (checking !== null && checking.path !== activeId) ||
    (review !== null && review.path !== activeId)

  const checkGrammar = async () => {
    if (!activeId || checking || review) return
    const el = textareaRef.current
    const hasSelection = !!el && el.selectionStart !== el.selectionEnd
    const start = hasSelection ? el.selectionStart : 0
    const end = hasSelection ? el.selectionEnd : content.length
    const target = content.slice(start, end)
    if (!target.trim()) {
      setGrammarError('There is no text to check.')
      return
    }

    const path = activeId
    const controller = new AbortController()
    setGrammarError(null)
    setChecking({ path, controller })
    try {
      const result = await api.grammar(
        { text: target, style, name: activeName ?? undefined },
        controller.signal,
      )
      if (!target.startsWith(result.original)) {
        throw new Error('The checked text does not match the file. Please try again.')
      }
      const rest = target.slice(result.original.length)
      currentChange.current = -1   // a new review starts before its first change
      setReview({
        path,
        prefix: content.slice(0, start),
        segments: buildSegments(result.original, result.corrected),
        suffix: rest + content.slice(end),
        decisions: {},
        unknownWords: result.unknown_words,
        cut: result.cut,
        partial: hasSelection,
        seconds: result.seconds,
      })
    } catch (reason) {
      if ((reason as Error).name !== 'AbortError') {
        setGrammarError((reason as Error).message)
      }
    } finally {
      setChecking(null)
    }
  }

  // Move focus on to the next open change, like stepping through suggestions in Word.
  const stepFrom = (from: number, direction: 1 | -1, current: Review) => {
    const ids = changeIds(current.segments)
    const open = ids.filter((id) => !current.decisions[id])
    if (open.length === 0) return
    const next =
      direction === 1
        ? (open.find((id) => id > from) ?? open[0])
        : ([...open].reverse().find((id) => id < from) ?? open[open.length - 1])
    requestAnimationFrame(() => focusChange(next))
  }

  const decide = (id: number, decision: Decision | undefined) => {
    if (!review) return
    const next = { ...review, decisions: { ...review.decisions, [id]: decision } }
    setReview(next)
    if (decision) stepFrom(id, 1, next)
  }

  const finish = (all?: Decision) => {
    if (!review) return
    const decisions = { ...review.decisions }
    const ids = changeIds(review.segments)
    // "Accept/Reject rest" fills only the open changes; the user's own decisions stay.
    if (all) ids.forEach((id) => (decisions[id] ??= all))
    const text = review.prefix + compose(review.segments, decisions) + review.suffix
    const accepted = ids.filter((id) => decisions[id] === 'accepted').length
    if (accepted > 0) onChange(text)
    onGrammarDone?.(
      ids.length === 0
        ? `Grammar check of **${activeName}**: no issues found.`
        : `Grammar check of **${activeName}**: ${accepted} of ${ids.length} ${
            ids.length === 1 ? 'change' : 'changes'
          } accepted.`,
    )
    setReview(null)
  }

  const ghostRef = useRef<HTMLDivElement>(null)
  const requestRef = useRef<AbortController | null>(null)
  const [suggestion, setSuggestion] = useState<Suggestion | null>(null)
  const ghost = suggestion?.base === content && !busyHere ? suggestion.text : ''

  useEffect(() => {
    const textarea = textareaRef.current
    // A running grammar check rebuilds the file from what it sent, so a Tab-accept would be lost.
    if (!textarea || !content.trim() || busyHere) return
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
  }, [content, style, activeId, autocompleteDelayMs, busyHere])

  const dismiss = () => {
    requestRef.current?.abort()
    requestRef.current = null
    setSuggestion(null)
  }

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (!ghost || busyHere) return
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
          {activeId !== null && (
            <div className="ml-auto flex shrink-0 items-center gap-2 self-center pl-2">
              {busyHere ? (
                <>
                  <span className="animate-pulse text-[12.5px] text-muted">
                    Checking grammar…
                  </span>
                  <button
                    onClick={() => checking?.controller.abort()}
                    className="rounded-md px-2 py-1 text-[12.5px] text-muted hover:bg-base-800 hover:text-text"
                  >
                    Cancel
                  </button>
                </>
              ) : (
                !reviewing && (
                  <button
                    onClick={() => void checkGrammar()}
                    disabled={blockedElsewhere}
                    title={
                      blockedElsewhere
                        ? 'Finish the grammar check of the other file first'
                        : 'Check the grammar of the selection, or of the whole file'
                    }
                    className="flex items-center gap-1.5 rounded-md border border-line bg-base-850 px-2.5 py-1 text-[12.5px] text-text transition-colors hover:border-accent/50 disabled:opacity-40"
                  >
                    <SpellCheck size={14} className="text-accent" />
                    Check grammar
                  </button>
                )
              )}
            </div>
          )}
        </div>
      )}

      {reviewing && review && (
        <ReviewBar
          review={review}
          // Not document.activeElement: clicking the arrow focuses the arrow, which lost the
          // position and sent ">" to the first change and "<" to the last every time.
          onStep={(direction) => stepFrom(currentChange.current, direction, review)}
          onAcceptAll={() => finish('accepted')}
          onRejectAll={() => finish('rejected')}
          onFinish={() => finish()}
        />
      )}
      {grammarError && (
        <button
          onClick={() => setGrammarError(null)}
          className="shrink-0 border-b border-mark/30 bg-mark/5 px-4 py-2 text-left text-[12.5px] text-mark"
          title="Dismiss"
        >
          {grammarError}
        </button>
      )}

      {/* writing surface */}
      {activeId === null ? (
        <div className="flex flex-1 items-center justify-center text-[14px] text-muted">
          Select a file, or create a new one.
        </div>
      ) : (
        <div className="min-h-0 flex-1 overflow-y-auto">
          <div className="mx-auto h-full max-w-[78ch] px-8 py-6">
            {reviewing && review ? (
              <div
                className="pt-4 pb-16"
                onFocus={(event) => {
                  const id = (event.target as HTMLElement).closest('[data-change]')
                  if (id) currentChange.current = Number(id.getAttribute('data-change'))
                }}
              >
                <ReviewText review={review} onDecide={decide} />
              </div>
            ) : (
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
                  readOnly={busyHere}
                  value={content}
                  onChange={(event) => onChange(event.target.value)}
                  onKeyDown={handleKeyDown}
                  onSelect={handleSelect}
                  onScroll={syncScroll}
                  placeholder="Start writing…"
                  aria-label="File contents"
                  className={`relative h-full w-full resize-none bg-transparent text-text outline-none placeholder:text-muted/60 ${TEXT_LAYOUT} ${
                    busyHere ? 'opacity-60' : ''
                  }`}
                />
              </div>
            )}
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
