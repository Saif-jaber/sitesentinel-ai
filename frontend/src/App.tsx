import { useCallback, useEffect, useMemo, useState } from 'react'
import { Cpu, HardHat, ShieldCheck } from 'lucide-react'
import { deleteVideo, fetchVideos, uploadVideo } from './api'
import type { VideoItem } from './api'
import { AlertsPanel } from './components/AlertsPanel'
import { VideoSidebar } from './components/VideoSidebar'
import { VideoStage } from './components/VideoStage'

function App() {
  const [videos, setVideos] = useState<VideoItem[]>([])
  const [selectedVideoId, setSelectedVideoId] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [uploading, setUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [deletingVideoId, setDeletingVideoId] = useState<string | null>(null)
  const [error, setError] = useState('')
  const [seekRequest, setSeekRequest] = useState<{
    time: number
    nonce: number
  } | null>(null)

  const refresh = useCallback(async () => {
    try {
      const next = await fetchVideos()
      setVideos(next)
      setSelectedVideoId((current) => {
        if (current && next.some((video) => video.id === current)) {
          return current
        }
        return next[next.length - 1]?.id ?? null
      })
      setError('')
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : 'Could not reach the local model server.',
      )
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void refresh()
    const timer = window.setInterval(() => void refresh(), 2000)
    return () => window.clearInterval(timer)
  }, [refresh])

  const selectedVideo = useMemo(
    () => videos.find((video) => video.id === selectedVideoId) ?? null,
    [videos, selectedVideoId],
  )

  const handleSelectVideo = useCallback((videoId: string) => {
    setSelectedVideoId(videoId)
    setSeekRequest(null)
  }, [])

  const handleUpload = useCallback(
    async (file: File) => {
      setUploading(true)
      setUploadProgress(0)
      setError('')
      setSeekRequest(null)
      try {
        const jobId = await uploadVideo(file, setUploadProgress)
        await refresh()
        setSelectedVideoId(jobId)
      } catch (cause) {
        setError(
          cause instanceof Error ? cause.message : 'Could not upload the video.',
        )
      } finally {
        setUploading(false)
      }
    },
    [refresh],
  )

  const handleDeleteVideo = useCallback(
    async (video: VideoItem) => {
      if (
        !window.confirm(
          `Delete ${video.label} (${video.name})? This removes the video and its alerts.`
        )
      ) {
        return
      }

      const wasSelected = selectedVideoId === video.id
      setDeletingVideoId(video.id)
      setError('')
      if (wasSelected) {
        setSelectedVideoId(null)
        setSeekRequest(null)
        await new Promise<void>((resolve) => window.setTimeout(resolve, 200))
      }

      try {
        await deleteVideo(video.id)
        await refresh()
      } catch (cause) {
        setError(
          cause instanceof Error
            ? cause.message
            : 'Could not delete the video.',
        )
        if (wasSelected) setSelectedVideoId(video.id)
      } finally {
        setDeletingVideoId(null)
      }
    },
    [refresh, selectedVideoId],
  )

  return (
    <div className="app-shell flex h-screen min-h-0 flex-col text-text">
      <div className="ambient-orb ambient-orb--one" aria-hidden="true" />
      <div className="ambient-orb ambient-orb--two" aria-hidden="true" />
      <div className="ambient-orb ambient-orb--three" aria-hidden="true" />

      <header className="relative z-10 shrink-0 px-3 pt-3 sm:px-4 sm:pt-4">
        <div className="glass-panel flex h-14 items-center justify-between gap-3 rounded-2xl px-3 sm:px-4">
          <div className="flex min-w-0 items-center gap-3">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-text text-bg shadow-[0_10px_24px_-14px_rgba(255,255,255,0.65)]">
              <HardHat size={18} strokeWidth={2.2} />
            </div>
            <div className="min-w-0">
              <div className="truncate text-[15px] font-semibold tracking-[-0.02em] text-text">
                PPE Guard
              </div>
              <div className="truncate text-[10px] text-muted">
                Construction safety review
              </div>
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-2">
            <span className="glass-chip hidden h-7 items-center gap-1.5 rounded-full px-2.5 text-[9px] font-medium text-muted sm:inline-flex">
              <span className="h-1.5 w-1.5 rounded-full bg-success shadow-[0_0_10px_rgba(74,222,128,0.8)]" />
              Local model
            </span>
            <span className="glass-chip hidden h-7 items-center gap-1.5 rounded-full px-2.5 text-[9px] font-medium text-muted md:inline-flex">
              <Cpu size={11} strokeWidth={1.9} />
              960 / 640
            </span>
            <span className="glass-chip hidden h-7 items-center gap-1.5 rounded-full px-2.5 text-[9px] font-medium text-muted lg:inline-flex">
              <ShieldCheck size={11} strokeWidth={1.9} />
              Review mode
            </span>
          </div>
        </div>
      </header>

      <div className="relative z-10 flex min-h-0 flex-1 gap-3 p-3 sm:gap-4 sm:p-4">
        <VideoSidebar
          videos={videos}
          selectedVideoId={selectedVideoId}
          uploading={uploading}
          uploadProgress={uploadProgress}
          deletingVideoId={deletingVideoId}
          error={error}
          onSelectVideo={handleSelectVideo}
          onUpload={handleUpload}
          onDeleteVideo={handleDeleteVideo}
        />

        <main className="flex min-w-0 flex-1 flex-col">
          <VideoStage
            video={selectedVideo}
            loading={loading}
            seekRequest={seekRequest}
          />
        </main>

        <AlertsPanel
          video={selectedVideo}
          onSeek={(time) => setSeekRequest({ time, nonce: Date.now() })}
        />
      </div>
    </div>
  )
}

export default App
