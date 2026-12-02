import { useRef } from 'react'
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Film,
  Loader2,
  Trash2,
  Upload,
} from 'lucide-react'
import type { VideoItem, VideoStatus } from '../api'

type VideoSidebarProps = {
  videos: VideoItem[]
  selectedVideoId: string | null
  uploading: boolean
  uploadProgress: number
  deletingVideoId: string | null
  error: string
  onSelectVideo: (videoId: string) => void
  onUpload: (file: File) => void
  onDeleteVideo: (video: VideoItem) => void
}

const dotStyles: Record<VideoStatus, string> = {
  queued: 'bg-muted',
  running: 'bg-text/60',
  completed: 'bg-text/80',
  partial: 'bg-text/80',
  failed: 'bg-danger',
  interrupted: 'bg-danger',
}

function statusText(video: VideoItem): string {
  if (video.status === 'running') {
    return `Processing ${Math.round(video.progress * 100)}%`
  }
  if (video.status === 'queued') return 'Queued'
  if (video.status === 'completed') return 'Ready'
  if (video.status === 'partial') return 'Ready with errors'
  if (video.status === 'failed') return 'Failed'
  return 'Interrupted'
}

export function VideoSidebar({
  videos,
  selectedVideoId,
  uploading,
  uploadProgress,
  deletingVideoId,
  error,
  onSelectVideo,
  onUpload,
  onDeleteVideo,
}: VideoSidebarProps) {
  const inputRef = useRef<HTMLInputElement>(null)

  return (
    <aside className="glass-panel hidden w-[236px] shrink-0 flex-col overflow-hidden rounded-2xl sm:flex">
      <div className="border-b border-white/[0.06] p-3">
        <div className="flex items-center justify-between">
          <div>
            <div className="text-[11px] font-semibold text-text">Videos</div>
            <div className="text-[10px] text-muted">
              {videos.length} {videos.length === 1 ? 'video' : 'videos'}
            </div>
          </div>
          <Film size={14} className="text-muted" strokeWidth={1.8} />
        </div>

        <button
          type="button"
          disabled={uploading}
          onClick={() => inputRef.current?.click()}
          className="glass-button mt-3 flex h-9 w-full items-center justify-center gap-2 rounded-xl text-[11px] font-medium text-accent-light transition-colors disabled:cursor-wait disabled:opacity-70"
        >
          {uploading ? (
            <Loader2 size={14} className="animate-spin" strokeWidth={2} />
          ) : (
            <Upload size={14} strokeWidth={2} />
          )}
          {uploading ? `Uploading ${uploadProgress}%` : 'Upload video'}
        </button>
        <input
          ref={inputRef}
          type="file"
          accept="video/*"
          className="hidden"
          onChange={(event) => {
            const file = event.currentTarget.files?.[0]
            if (file) onUpload(file)
            event.currentTarget.value = ''
          }}
        />

        {error && (
          <div className="mt-2 flex items-start gap-1.5 rounded-md border border-danger/30 bg-danger/10 px-2 py-1.5 text-[9px] leading-4 text-danger">
            <AlertCircle size={11} className="mt-0.5 shrink-0" />
            <span className="min-w-0 break-words">{error}</span>
          </div>
        )}
      </div>

      <div className="min-h-0 flex-1 space-y-1 overflow-y-auto p-2">
        {videos.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center px-3 text-center">
            <div className="glass-inset flex h-11 w-11 items-center justify-center rounded-full">
              <Film size={20} className="text-muted" strokeWidth={1.6} />
            </div>
            <div className="mt-2 text-[11px] font-medium text-text">
              No videos yet
            </div>
            <div className="mt-1 text-[9px] leading-4 text-muted">
              Upload a raw video and the local model will annotate it.
            </div>
          </div>
        ) : (
          videos.map((video) => {
            const selected = video.id === selectedVideoId
            const deleting = deletingVideoId === video.id
            const canDelete =
              video.status !== 'running' && video.status !== 'queued'
            return (
              <div
                key={video.id}
                className={`group relative rounded-xl border transition-all ${
                  selected
                    ? 'glass-card border-accent/35 shadow-[0_14px_34px_-26px_rgba(255,255,255,0.55)]'
                    : 'border-transparent hover:border-white/[0.06] hover:bg-white/[0.035]'
                }`}
              >
                <button
                  type="button"
                  onClick={() => onSelectVideo(video.id)}
                  disabled={deleting}
                  aria-current={selected ? 'true' : undefined}
                  className="w-full rounded-lg px-2.5 py-2 pr-8 text-left disabled:cursor-wait"
                >
                  <div className="flex items-center gap-2">
                    <Film
                      size={13}
                      strokeWidth={1.8}
                      className={selected ? 'text-accent-light' : 'text-muted'}
                    />
                    <span className="min-w-0 flex-1">
                      <span
                        className={`block text-[11px] font-medium ${
                          selected ? 'text-accent-light' : 'text-text'
                        }`}
                      >
                        {video.label}
                      </span>
                      <span className="block truncate text-[9px] text-muted">
                        {video.name}
                      </span>
                    </span>
                  </div>

                  <div className="mt-1 flex items-center justify-between gap-2 text-[9px]">
                    <span className="flex min-w-0 items-center gap-1.5">
                      <span
                        className={`h-1.5 w-1.5 shrink-0 rounded-full ${dotStyles[video.status]}`}
                      />
                      <span
                        className={
                          video.status === 'failed' ||
                          video.status === 'interrupted'
                            ? 'text-danger'
                            : 'text-muted'
                        }
                      >
                        {statusText(video)}
                      </span>
                    </span>
                    {video.status === 'completed' && (
                      <span
                        className={`flex items-center gap-1 ${
                          video.alerts > 0 ? 'text-warning' : 'text-success'
                        }`}
                      >
                        {video.alerts > 0 ? (
                          <AlertTriangle size={10} />
                        ) : (
                          <CheckCircle2 size={10} />
                        )}
                        {video.alerts} alerts
                      </span>
                    )}
                  </div>

                  {video.status === 'running' && (
                    <div className="mt-1.5 h-1 overflow-hidden rounded-full bg-border/60">
                      <div
                        className="h-full rounded-full bg-accent transition-[width]"
                        style={{
                          width: `${Math.round(video.progress * 100)}%`,
                        }}
                      />
                    </div>
                  )}
                </button>

                <button
                  type="button"
                  onClick={() => onDeleteVideo(video)}
                  disabled={!canDelete || deleting}
                  title={
                    canDelete
                      ? `Delete ${video.label}`
                      : 'Wait for processing to finish'
                  }
                  aria-label={
                    canDelete
                      ? `Delete ${video.label}`
                      : `${video.label} is processing`
                  }
                  className="absolute right-1.5 top-1.5 flex h-6 w-6 items-center justify-center rounded-md text-muted/60 transition-colors hover:bg-danger/10 hover:text-danger disabled:cursor-not-allowed disabled:opacity-30"
                >
                  {deleting ? (
                    <Loader2 size={12} className="animate-spin" />
                  ) : (
                    <Trash2 size={12} />
                  )}
                </button>
              </div>
            )
          })
        )}
      </div>

      <div className="glass-inset m-2 rounded-xl px-3 py-2.5 text-[9px] leading-4 text-muted">
        Runs locally with the production PPE model.
      </div>
    </aside>
  )
}
