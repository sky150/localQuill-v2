import type { ApiConfig } from './api'

const STYLE_KEY = 'localquill.style'
export const DEFAULT_STYLES = ['formal', 'fiction']

// Browser storage can be blocked (private windows, cleared site data); the default style is used then.
export function loadStyle(): string {
  try {
    return localStorage.getItem(STYLE_KEY) ?? DEFAULT_STYLES[0]
  } catch {
    return DEFAULT_STYLES[0]
  }
}

export function saveStyle(style: string) {
  try {
    localStorage.setItem(STYLE_KEY, style)
  } catch {
    // Not persisted; the choice still holds until the page reloads.
  }
}

// A stored style the API no longer offers falls back to the first one.
export function resolveStyle(config: ApiConfig | null, style: string): string {
  const styles = config?.styles?.length ? config.styles : DEFAULT_STYLES
  return styles.includes(style) ? style : styles[0]
}