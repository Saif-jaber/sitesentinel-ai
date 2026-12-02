import { useEffect, useRef } from 'react'
import type { ReactNode } from 'react'
import {
  AlertCircle,
  CheckCircle2,
  Film,
  Loader2,
  Upload,
} from 'lucide-react'
import type { VideoItem, VideoStatus } from '../api'

type VideoStageProps = {
  video: VideoItem | null
  loading: boolean
  seekRequest: { time: number; nonce: number } | null
}

const statusStyles: Record<VideoStatus, string> = {
  queued: 'border-border bg-pill text-muted',
  running: 'border-border bg-pill text-text',
  completed: 'border-border bg-pill text-text',
  partial: 'border-border bg-pill text-text',
  failed: 'border-danger/30 bg-danger/10 text-danger',
  interrupted: 'border-danger/30 bg-danger/10 text-danger',
}

const statusLabels: Record<VideoStatus, string> = {
  queued: 'Queued',
  running: 'Processing',
  completed: 'Ready',
  partial: 'Ready',
  failed: 'Failed',
  interrupted: 'Interrupted',
}

function formatDuration(seconds: number): string {
  const safe = Math.max(0, Math.floor(seconds))
  const minutes = Math.floor(safe / 60)
  return `${String(minutes).padStart(2, '0')}:${String(safe % 60).padStart(2, '0')}`
}

function CenteredMessage({
  icon,
  title,
  detail,
}: {
  icon: ReactNode
  title: string
  detail: string
}) {
  return (
    <div className="absolute inset-0 flex flex-col items-center justify-center px-6 text-center">
      <div className="glass-card flex h-11 w-11 items-center justify-center rounded-full">
        {icon}
      </div>
      <div className="mt-3 text-[13px] font-medium text-text">{title}</div>
      <div className="mt-1 max-w-[340px] text-[10px] leading-5 text-muted">
        {detail}
      </div>
    </div>
  )
}

export function VideoStage({ video, loading, seekRequest }: VideoStageProps) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const ready = Boolean(
    video?.videoUrl &&
      (video.status === 'completed' || video.status === 'partial'),
  )
  const processing = video?.status === 'running' || video?.status === 'queued'
  const failed =
    video?.status === 'failed' || video?.status === 'interrupted'

  useEffect(() => {
    if (!seekRequest) return
    const node = videoRef.current
    if (!node) return

    const applySeek = () => {
      const duration = Number.isFinite(node.duration) ? node.duration : null
      const target =
        duration === null
          ? Math.max(0, seekRequest.time)
          : Math.min(Math.max(0, seekRequest.time), duration)
      node.currentTime = target
      node.focus()
      void node.play().catch(() => {})
    }

    if (node.readyState >= 1) {
      applySeek()
      return
    }

    node.addEventListener('loadedmetadata', applySeek, { once: true })
    return () => node.removeEventListener('loadedmetadata', applySeek)
  }, [seekRequest])

  return (
    <section className="glass-panel flex min-h-0 flex-1 flex-col overflow-hidden rounded-2xl">
      <div className="flex h-11 shrink-0 items-center justify-between gap-2 border-b border-white/[0.06] bg-white/[0.02] px-3">
        <div className="flex min-w-0 items-center gap-2">
          <Film size={14} className="shrink-0 text-muted" strokeWidth={1.8} />
          <span className="truncate text-[12px] font-medium text-text">
            {video ? `${video.label} / ${video.name}` : 'Annotated video'}
          </span>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          {ready && video && (
            <span className="hidden text-[9px] text-muted sm:inline">
              {formatDuration(video.duration)} ·{' '}
              <span
                className={
                  video.alerts > 0 ? 'text-warning' : 'text-success'
                }
              >
                {video.alerts} alerts
              </span>
            </span>
          )}
          {video && (
            <span
              className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[9px] font-medium backdrop-blur-sm ${statusStyles[video.status]}`}
            >
              {ready ? (
                <CheckCircle2 size={10} />
              ) : processing ? (
                <Loader2 size={10} className="animate-spin" />
              ) : (
                <AlertCircle size={10} />
              )}
              {statusLabels[video.status]}
            </span>
          )}
        </div>
      </div>

      <div className="video-frame relative m-2 flex min-h-0 flex-1 items-center justify-center overflow-hidden rounded-xl border border-white/[0.07]">
        {ready && video?.videoUrl ? (
          <video
            key={video.id}
            ref={videoRef}
            src={video.videoUrl}
            controls
            playsInline
            preload="auto"
            className="mx-auto block max-h-full max-w-full rounded-lg object-contain"
          />
        ) : loading ? (
          <CenteredMessage
            icon={<Loader2 size={18} className="animate-spin text-muted" />}
            title="Loading videos"
            detail="Checking for previously processed videos."
          />
        ) : processing && video ? (
          <div className="absolute inset-0 flex flex-col items-center justify-center px-8 text-center">
            <Loader2 size={24} className="animate-spin text-accent-light" />
            <div className="mt-4 text-[13px] font-medium text-text">
              {video.status === 'queued'
                ? 'Waiting for the local model'
                : 'Annotating video'}
            </div>
            <div className="mt-1 max-w-[380px] truncate text-[10px] text-muted">
              {video.name}
            </div>
            <div className="mt-4 h-1.5 w-full max-w-[320px] overflow-hidden rounded-full bg-border/60">
              <div
                className="h-full rounded-full bg-accent transition-[width]"
                style={{ width: `${Math.round(video.progress * 100)}%` }}
              />
            </div>
            <div className="mt-2 flex items-center gap-2 font-mono text-[9px] text-muted">
              <span>{Math.round(video.progress * 100)}%</span>
              {video.sourceFrames > 0 && (
                <>
                  <span className="text-border">·</span>
                  <span>
                    {video.processedFrames.toLocaleString()} /{' '}
                    {video.sourceFrames.toLocaleString()} frames
                  </span>
                </>
              )}
            </div>
            <div className="mt-4 max-w-[360px] text-[9px] leading-4 text-muted">
              The annotated video will appear here automatically when
              processing finishes.
            </div>
          </div>
        ) : failed && video ? (
          <CenteredMessage
            icon={<AlertCircle size={19} className="text-danger" />}
            title="Processing failed"
            detail={video.error || 'The video could not be processed. Try another file.'}
          />
        ) : (
          <CenteredMessage
            icon={<Upload size={19} className="text-muted" />}
            title="Upload a video"
            detail="Use the upload button in the sidebar. The local model will annotate the video and play it here."
          />
        )}
      </div>
    </section>
  )
}
