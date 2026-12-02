export type VideoStatus =
  | 'queued'
  | 'running'
  | 'completed'
  | 'partial'
  | 'failed'
  | 'interrupted'

export type AlertItem = {
  id: string
  type: string
  time: string
  timeSeconds: number
  trackId: string
  workerIds: string
  observations: number
  potentialObservations: number
}

export type VideoItem = {
  id: string
  label: string
  name: string
  status: VideoStatus
  progress: number
  processedFrames: number
  sourceFrames: number
  duration: number
  tracks: number
  potentialTracks: number
  uncertainTracks: number
  compliantTracks: number
  alerts: number
  alertsList: AlertItem[]
  videoUrl: string | null
  error: string
  createdAt: string
}

type VideosResponse = {
  videos: VideoItem[]
}

type UploadResponse = {
  jobId: string
}

async function readError(response: Response): Promise<string> {
  try {
    const payload = (await response.json()) as { error?: string }
    return payload.error || `Request failed (${response.status})`
  } catch {
    return `Request failed (${response.status})`
  }
}

export async function fetchVideos(): Promise<VideoItem[]> {
  const response = await fetch('/api/videos')
  if (!response.ok) {
    throw new Error(await readError(response))
  }
  const payload = (await response.json()) as VideosResponse
  return payload.videos ?? []
}

export async function deleteVideo(jobId: string): Promise<void> {
  const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, {
    method: 'DELETE',
  })
  if (!response.ok) {
    throw new Error(await readError(response))
  }
}

export function uploadVideo(
  file: File,
  onProgress?: (percent: number) => void,
): Promise<string> {
  return new Promise((resolve, reject) => {
    const form = new FormData()
    form.append('video', file)
    const request = new XMLHttpRequest()
    request.open('POST', '/api/upload')
    request.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        onProgress?.(Math.round((event.loaded / event.total) * 100))
      }
    }
    request.onload = () => {
      try {
        const payload = JSON.parse(request.responseText) as
          | UploadResponse
          | { error?: string }
        if (request.status >= 200 && request.status < 300 && 'jobId' in payload) {
          resolve(payload.jobId)
          return
        }
        reject(
          new Error(
            'error' in payload && payload.error
              ? payload.error
              : `Upload failed (${request.status})`,
          ),
        )
      } catch {
        reject(new Error(`Upload failed (${request.status})`))
      }
    }
    request.onerror = () => {
      reject(new Error('Could not reach the local model server.'))
    }
    request.send(form)
  })
}
