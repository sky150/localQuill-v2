export type FileNode = {
  name: string
  path: string
  type: 'file' | 'folder'
  children?: FileNode[]
}

export type DocumentInfo = {
  doc_id: string
  filename: string
  kind: string
  source: string
  chunks: number
  size_bytes: number
}

export type Notice = {
  source: string
  name: string | null
  message: string
}

export type UploadResult = {
  doc_id: string
  filename: string
  kind: string
  added: number
  skipped: number
  total: number
  notices?: Notice[]
}

export type TaskInfo = {
  model: string
  temperature: number
  collection: string | null
  top_k: number
}

export type ApiConfig = {
  styles: string[]
  tasks: Record<string, Record<string, TaskInfo>> // style -> task
  upload_extensions: string[]
  upload_max_mb: number
  guardrails: boolean
  autocomplete_delay_ms: number
}

export type GrammarResult = {
  original: string // exact prefix of the text sent; the rest was not checked
  corrected: string
  unknown_words: string[]
  cut: boolean
  seconds: number
}

export type ChatMessage = {
  role: 'user' | 'assistant'
  content: string
}

// Shown when the backend gives no detail of its own (e.g. an unhandled exception).
const STATUS_HINTS: Record<number, string> = {
  500: 'Something went wrong on the server. Check the backend logs for details.',
  502: 'The backend is not reachable. Is it running?',
  503: 'A required service is unavailable.',
  504: 'The backend took too long to answer.',
}

// The status code always stays in the message so errors are easy to trace in the logs.
async function errorDetail(response: Response): Promise<string> {
  const status = response.status
  try {
    const body = (await response.json()) as { detail?: unknown }
    if (typeof body?.detail === 'string') return `${body.detail} (${status})`
  } catch {
    /* body was not json */
  }
  return `${STATUS_HINTS[status] ?? 'Request failed.'} (${status})`
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, init)
  if (!response.ok) throw new Error(await errorDetail(response))
  return (await response.json()) as T
}

function json(method: string, body: unknown): RequestInit {
  return {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }
}

export const api = {
  getConfig: () => request<ApiConfig>('/config'),

  getTree: () => request<FileNode[]>('/files'),
  getContent: (path: string) =>
    request<{ path: string; content: string }>(
      `/files/content?path=${encodeURIComponent(path)}`,
    ),
  saveContent: (path: string, content: string) =>
    request<{ path: string }>('/files/content', json('PUT', { path, content })),
  createNode: (parent: string, name: string, kind: 'file' | 'folder') =>
    request<{ path: string }>('/files', json('POST', { parent, name, kind })),
  renameNode: (path: string, name: string) =>
    request<{ path: string }>('/files/rename', json('POST', { path, name })),
  moveNode: (path: string, parent: string) =>
    request<{ path: string }>('/files/move', json('POST', { path, parent })),
  deleteNode: (path: string) =>
    request<{ path: string }>(`/files?path=${encodeURIComponent(path)}`, {
      method: 'DELETE',
    }),

  getDocuments: (kind?: string) =>
    request<DocumentInfo[]>(
      kind ? `/documents?kind=${encodeURIComponent(kind)}` : '/documents',
    ),
  deleteDocument: (docId: string, deleteFile = false) =>
    request<{ doc_id: string }>(
      `/documents/${docId}?delete_file=${deleteFile}`,
      {
        method: 'DELETE',
      },
    ),
  indexWorkspaceDocument: (path: string, kind = 'outline') =>
    request<UploadResult>('/documents/from-workspace', json('POST', { path, kind })),

  chat: (payload: {
    task: string
    style: string
    text: string
    history: ChatMessage[]
    contextPaths: string[]
  }) =>
    request<{ result: string; notices: Notice[] }>(
      '/chat',
      json('POST', {
        task: payload.task,
        style: payload.style,
        text: payload.text,
        history: payload.history,
        context_paths: payload.contextPaths,
      }),
    ),

  grammar: (
    payload: { text: string; style: string; name?: string },
    signal?: AbortSignal,
  ) => request<GrammarResult>('/grammar', { ...json('POST', payload), signal }),

  autocomplete: async (
    text: string,
    style: string,
    signal: AbortSignal,
    onPiece: (soFar: string) => void,
  ): Promise<string> => {
    const response = await fetch('/api/autocomplete', {
      ...json('POST', { text, style }),
      signal,
    })
    if (!response.ok) throw new Error(await errorDetail(response))
    const reader = response.body!.getReader()
    const decoder = new TextDecoder()
    let soFar = ''
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      soFar += decoder.decode(value, { stream: true })
      onPiece(soFar)
    }
    return soFar
  },

  uploadDocument: (file: File, kind: string, onProgress: (percent: number) => void) =>
    new Promise<UploadResult>((resolve, reject) => {
      const xhr = new XMLHttpRequest()
      xhr.open('POST', `/api/documents?kind=${encodeURIComponent(kind)}`)

      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable) {
          onProgress(Math.round((event.loaded / event.total) * 100))
        }
      }

      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(JSON.parse(xhr.responseText) as UploadResult)
          return
        }
        let message = `Upload failed (${xhr.status})`
        try {
          const body = JSON.parse(xhr.responseText) as { detail?: string }
          if (body.detail) message = body.detail
        } catch {
          /* body was not json */
        }
        reject(new Error(message))
      }

      xhr.onerror = () => reject(new Error('Upload failed'))

      const data = new FormData()
      data.append('file', file)
      xhr.send(data)
    }),
}
