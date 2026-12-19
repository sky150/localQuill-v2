import { diffWordsWithSpace } from 'diff'

// Word-level diff between the checked text and the model's correction, split into
// changes the user accepts or rejects one by one (like suggested edits in Word).

export type Segment =
  | { kind: 'same'; text: string }
  | { kind: 'change'; id: number; before: string; after: string }

export type Decision = 'accepted' | 'rejected'
export type Decisions = Record<number, Decision | undefined>

/** One grammar review of a file in the editor. */
export type Review = {
  path: string
  prefix: string // text before the checked part (outside the selection): unchanged
  segments: Segment[]
  suffix: string // text after the checked part: unchanged
  decisions: Decisions
  unknownWords: string[]
  cut: boolean
  partial: boolean // only a selection was checked
  seconds: number
}

const isBlank = (text: string) => text.trim() === ''
const HAS_WORD = /[\p{L}\p{N}]/u

export function buildSegments(before: string, after: string): Segment[] {
  // 1. Raw diff: runs of removed/added tokens become one change.
  const raw: Segment[] = []
  let change: { before: string; after: string } | null = null
  const flush = () => {
    if (change) raw.push({ kind: 'change', id: 0, ...change })
    change = null
  }
  for (const part of diffWordsWithSpace(before, after)) {
    if (part.added || part.removed) {
      change ??= { before: '', after: '' }
      if (part.added) change.after += part.value
      else change.before += part.value
    } else {
      flush()
      raw.push({ kind: 'same', text: part.value })
    }
  }
  flush()

  // 2. A punctuation-only change ("" -> ",") is a tiny target and hard to read alone:
  //    attach the neighbouring word, so it reads "however" -> "however,".
  for (let i = 0; i < raw.length; i++) {
    const seg = raw[i]
    if (seg.kind !== 'change' || HAS_WORD.test(seg.before + seg.after)) continue
    if (isBlank(seg.before) && isBlank(seg.after)) continue
    const prev = raw[i - 1]
    const next = raw[i + 1]
    const tail = prev?.kind === 'same' ? /\S+$/.exec(prev.text) : null
    const head = next?.kind === 'same' ? /^\S+/.exec(next.text) : null
    if (tail && prev.kind === 'same') {
      prev.text = prev.text.slice(0, tail.index)
      seg.before = tail[0] + seg.before
      seg.after = tail[0] + seg.after
    } else if (head && next.kind === 'same') {
      next.text = next.text.slice(head[0].length)
      seg.before += head[0]
      seg.after += head[0]
    }
  }

  // 3. Whitespace-only changes are noise (the model reflowed spaces or line breaks):
  //    keep the original. Two changes split by a single space become one ("has been" ->
  //    "have been" reads as one fix, not two).
  const out: Segment[] = []
  for (let i = 0; i < raw.length; i++) {
    const seg = raw[i]
    if (seg.kind === 'change' && isBlank(seg.before) && isBlank(seg.after)) {
      pushSame(out, seg.before)
      continue
    }
    const prev = out[out.length - 1]
    const next = raw[i + 1]
    if (
      seg.kind === 'same' &&
      /^[ \t]+$/.test(seg.text) &&
      prev?.kind === 'change' &&
      next?.kind === 'change' &&
      !(isBlank(next.before) && isBlank(next.after))
    ) {
      prev.before += seg.text + next.before
      prev.after += seg.text + next.after
      i++
      continue
    }
    if (seg.kind === 'same') pushSame(out, seg.text)
    else out.push({ ...seg })
  }

  let id = 0
  for (const seg of out) if (seg.kind === 'change') seg.id = id++
  return out
}

function pushSame(out: Segment[], text: string) {
  if (!text) return
  const prev = out[out.length - 1]
  if (prev?.kind === 'same') prev.text += text
  else out.push({ kind: 'same', text })
}

/** The text with every decision applied. Open changes keep the original wording. */
export function compose(segments: Segment[], decisions: Decisions): string {
  return segments
    .map((seg) =>
      seg.kind === 'same'
        ? seg.text
        : decisions[seg.id] === 'accepted'
          ? seg.after
          : seg.before,
    )
    .join('')
}

export function changeIds(segments: Segment[]): number[] {
  return segments.flatMap((seg) => (seg.kind === 'change' ? [seg.id] : []))
}

/** Scroll a change into view and focus it (its toolbar shows on focus). */
export function focusChange(id: number) {
  const el = document.querySelector<HTMLElement>(`[data-change="${id}"]`)
  el?.scrollIntoView({ block: 'center', behavior: 'smooth' })
  el?.focus({ preventScroll: true })
}
