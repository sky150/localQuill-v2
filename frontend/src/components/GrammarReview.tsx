import type { KeyboardEvent } from 'react'
import type { Decision, Review } from '../lib/grammarDiff'
import { Check, ChevronLeft, ChevronRight, SpellCheck, X } from './icons'

type BarProps = {
  review: Review
  onStep: (direction: 1 | -1) => void
  onAcceptAll: () => void
  onRejectAll: () => void
  onFinish: () => void
}

export function ReviewBar({ review, onStep, onAcceptAll, onRejectAll, onFinish }: BarProps) {
  const ids = review.segments.flatMap((s) => (s.kind === 'change' ? [s.id] : []))
  const open = ids.filter((id) => !review.decisions[id]).length
  const accepted = ids.filter((id) => review.decisions[id] === 'accepted').length
  // After the first decision the bulk buttons act on the rest only, and say so.
  const scope = open < ids.length ? 'rest' : 'all'

  const notes = [
    review.cut &&
      `Only the first part${review.partial ? ' of the selection' : ''} was checked (word limit). Check the rest by selecting it.`,
    review.unknownWords.length > 0 &&
      `Left unchanged as unknown: ${review.unknownWords.join(', ')}.`,
  ].filter(Boolean) as string[]

  const button =
    'flex h-7 items-center gap-1 rounded-md px-2 text-[12.5px] transition-colors disabled:opacity-40'

  return (
    <div
      role="region"
      aria-label="Grammar suggestions"
      className="shrink-0 border-b border-line bg-base-900 px-4 py-2"
    >
      <div className="flex flex-wrap items-center gap-2">
        <span className="flex items-center gap-1.5 text-[13px] font-medium text-text">
          <SpellCheck size={15} className="text-accent" />
          {ids.length === 0
            ? 'No grammar issues found'
            : open > 0
              ? `${open} of ${ids.length} ${ids.length === 1 ? 'change' : 'changes'} to review`
              : `All reviewed · ${accepted} accepted`}
        </span>
        <span className="text-[12px] text-muted">{review.seconds.toFixed(1)} s</span>

        <div className="ml-auto flex items-center gap-1">
          {open > 0 ? (
            <>
              <button
                className={`${button} text-muted hover:bg-base-800 hover:text-text`}
                onClick={() => onStep(-1)}
                disabled={open === 0}
                aria-label="Previous open change"
                title="Previous open change"
              >
                <ChevronLeft size={14} />
              </button>
              <button
                className={`${button} text-muted hover:bg-base-800 hover:text-text`}
                onClick={() => onStep(1)}
                disabled={open === 0}
                aria-label="Next open change"
                title="Next open change"
              >
                <ChevronRight size={14} />
              </button>
              <button
                className={`${button} text-muted hover:bg-base-800 hover:text-text`}
                onClick={onRejectAll}
                title={
                  scope === 'all'
                    ? 'Keep the original text everywhere'
                    : 'Keep the original text for the open changes; your decisions stay'
                }
              >
                <X size={13} /> Reject {scope}
              </button>
              <button
                className={`${button} text-muted hover:bg-base-800 hover:text-text`}
                onClick={onAcceptAll}
                title={
                  scope === 'all'
                    ? 'Apply every change'
                    : 'Apply the open changes; your decisions stay'
                }
              >
                <Check size={13} /> Accept {scope}
              </button>
            </>
          ) : (
            // Every change decided (or none found): one button applies the decisions and closes.
            <button
              className={`${button} bg-accent font-semibold text-base-950 hover:bg-accent-bright`}
              onClick={onFinish}
              title={ids.length === 0 ? 'Close the grammar check' : 'Apply your decisions'}
            >
              {ids.length === 0 ? 'Close' : 'Done'}
            </button>
          )}
        </div>
      </div>
      {notes.map((note) => (
        <p key={note} className="mt-1 text-[12px] text-muted">
          {note}
        </p>
      ))}
    </div>
  )
}

type TextProps = {
  review: Review
  onDecide: (id: number, decision: Decision | undefined) => void
}

/** The file with every change inline: red = removed, green = added. */
export function ReviewText({ review, onDecide }: TextProps) {
  const onKey = (id: number, decided: boolean) => (event: KeyboardEvent) => {
    const key = event.key.toLowerCase()
    if (!decided && (key === 'enter' || key === 'a')) onDecide(id, 'accepted')
    else if (!decided && (key === 'r' || key === 'backspace' || key === 'delete'))
      onDecide(id, 'rejected')
    else if (decided && (key === 'u' || key === 'backspace')) onDecide(id, undefined)
    else return
    event.preventDefault()
  }

  const toolbar =
    'absolute bottom-full left-0 z-10 hidden pb-1 group-hover:flex group-focus:flex group-focus-within:flex'
  const toolButton =
    'flex items-center gap-1 px-2 py-1 text-[12px] font-sans whitespace-nowrap hover:bg-base-800'

  return (
    <div className="text-[15.5px] leading-[1.75] break-words whitespace-pre-wrap text-text">
      {review.prefix && <span className="text-muted">{review.prefix}</span>}
      {review.segments.map((seg, index) => {
        if (seg.kind === 'same') return <span key={index}>{seg.text}</span>
        const decision = review.decisions[seg.id]

        if (decision) {
          const text = decision === 'accepted' ? seg.after : seg.before
          return (
            <span
              key={index}
              data-change={seg.id}
              tabIndex={0}
              onKeyDown={onKey(seg.id, true)}
              className={`group relative rounded-sm underline decoration-dotted underline-offset-4 outline-none focus-visible:bg-accent-soft ${
                decision === 'accepted' ? 'decoration-emerald-600/60' : 'decoration-muted/50'
              }`}
            >
              {text || <span className="text-muted">∅</span>}
              <span className={toolbar}>
                <span className="flex overflow-hidden rounded-md border border-line bg-base-850 shadow-md">
                  <span className="px-2 py-1 text-[12px] font-sans text-muted">
                    {decision === 'accepted' ? 'Accepted' : 'Rejected'}
                  </span>
                  <button className={toolButton} onClick={() => onDecide(seg.id, undefined)}>
                    Undo
                  </button>
                </span>
              </span>
            </span>
          )
        }

        return (
          <span
            key={index}
            data-change={seg.id}
            tabIndex={0}
            onKeyDown={onKey(seg.id, false)}
            aria-label={`Change ${seg.id + 1}: "${seg.before.trim()}" to "${seg.after.trim()}". Press A to accept, R to reject.`}
            className="group relative rounded-sm outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
          >
            {seg.before && (
              <del className="bg-mark/10 text-mark decoration-mark/70">{seg.before}</del>
            )}
            {seg.after && (
              <ins className="bg-emerald-600/12 text-emerald-800 no-underline">{seg.after}</ins>
            )}
            <span className={toolbar}>
              <span className="flex overflow-hidden rounded-md border border-line bg-base-850 shadow-md">
                <button
                  className={`${toolButton} text-emerald-700`}
                  onClick={() => onDecide(seg.id, 'accepted')}
                  title="Accept (A)"
                >
                  <Check size={12} /> Accept
                </button>
                <button
                  className={`${toolButton} border-l border-line text-mark`}
                  onClick={() => onDecide(seg.id, 'rejected')}
                  title="Reject (R)"
                >
                  <X size={12} /> Reject
                </button>
              </span>
            </span>
          </span>
        )
      })}
      {review.suffix && <span className="text-muted">{review.suffix}</span>}
    </div>
  )
}
