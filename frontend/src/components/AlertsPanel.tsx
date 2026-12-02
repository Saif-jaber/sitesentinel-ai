import { AlertTriangle, CheckCircle2, ShieldAlert } from 'lucide-react'
import type { AlertItem, VideoItem } from '../api'

function alertTone(type: string) {
  const value = type.toLowerCase()
  if (value.includes('both')) {
    return { text: 'text-danger', dot: 'bg-danger' }
  }
  if (value.includes('helmet') || value.includes('vest')) {
    return { text: 'text-warning', dot: 'bg-warning' }
  }
  return { text: 'text-text', dot: 'bg-muted' }
}

function AlertRow({
  alert,
  onSeek,
}: {
  alert: AlertItem
  onSeek: (time: number) => void
}) {
  const tone = alertTone(alert.type)
  return (
    <button
      type="button"
      onClick={() => onSeek(alert.timeSeconds)}
      title={`Jump to ${alert.time}`}
      aria-label={`Jump to ${alert.type} at ${alert.time}`}
      className="glass-card glass-card-hover w-full rounded-xl px-2.5 py-2 text-left transition-all focus-visible:border-text/40"
    >
      <div className="flex items-start justify-between gap-2">
        <div className="flex min-w-0 items-center gap-1.5">
          <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${tone.dot}`} />
          <span className={`truncate text-[11px] font-medium ${tone.text}`}>
            {alert.type}
          </span>
        </div>
        <span className="shrink-0 font-mono text-[9px] text-muted">
          {alert.time}
        </span>
      </div>
      <div className="mt-1.5 flex items-center justify-between gap-2 text-[9px] text-muted">
        <span>Track {alert.trackId || '--'}</span>
        <span>{alert.observations} obs</span>
      </div>
      {alert.workerIds && (
        <div className="mt-1 truncate text-[9px] text-muted">
          Workers {alert.workerIds}
        </div>
      )}
    </button>
  )
}

export function AlertsPanel({
  video,
  onSeek,
}: {
  video: VideoItem | null
  onSeek: (time: number) => void
}) {
  const alerts = video?.alertsList ?? []
  const hasDanger = alerts.some((alert) =>
    alert.type.toLowerCase().includes('both'),
  )
  const countTone = !alerts.length
    ? 'text-success'
    : hasDanger
      ? 'text-danger'
      : 'text-warning'

  return (
    <aside className="glass-panel hidden w-[296px] shrink-0 flex-col overflow-hidden rounded-2xl lg:flex">
      <div className="flex h-11 shrink-0 items-center justify-between border-b border-white/[0.06] bg-white/[0.02] px-3">
        <div className="flex items-center gap-2">
          <ShieldAlert size={14} className="text-muted" strokeWidth={1.8} />
          <span className="text-[11px] font-semibold text-text">Alerts</span>
        </div>
        <span className="text-[9px] text-muted">{video?.label ?? '--'}</span>
      </div>

      <div className="border-b border-white/[0.06] p-3">
        <div className="grid grid-cols-2 gap-2">
          <div className="glass-card rounded-xl px-2.5 py-2">
            <div className="text-[9px] text-muted">Potential alerts</div>
            <div
              className={`mt-1 text-[20px] font-semibold leading-none ${countTone}`}
            >
              {alerts.length}
            </div>
          </div>
          <div className="glass-card rounded-xl px-2.5 py-2">
            <div className="text-[9px] text-muted">Tracks</div>
            <div className="mt-1 text-[16px] font-semibold leading-none text-text">
              {(video?.tracks ?? 0).toLocaleString()}
            </div>
          </div>
        </div>
        {video && video.uncertainTracks > 0 && (
          <div className="glass-inset mt-2 flex items-center justify-between rounded-xl px-2.5 py-1.5 text-[9px]">
            <span className="text-muted">Uncertain PPE</span>
            <span className="font-mono text-warning">
              {video.uncertainTracks}
            </span>
          </div>
        )}
      </div>

      <div className="min-h-0 flex-1 space-y-1.5 overflow-y-auto p-2">
        {alerts.length ? (
          alerts.map((alert) => (
            <AlertRow key={alert.id} alert={alert} onSeek={onSeek} />
          ))
        ) : (
          <div className="flex h-full flex-col items-center justify-center px-4 text-center">
            <div className="glass-inset flex h-11 w-11 items-center justify-center rounded-full">
              {video ? (
                <CheckCircle2 size={20} className="text-success" strokeWidth={1.7} />
              ) : (
                <AlertTriangle size={20} className="text-muted" strokeWidth={1.7} />
              )}
            </div>
            <div className="mt-2 text-[11px] font-medium text-text">
              {video ? 'No PPE alerts' : 'No video selected'}
            </div>
            <div className="mt-1 text-[9px] leading-4 text-muted">
              {video
                ? video.tracks > 0
                  ? `${video.tracks} tracks detected. No missing PPE was confirmed${
                      video.uncertainTracks > 0
                        ? `; ${video.uncertainTracks} tracks were uncertain`
                        : ''
                    }.`
                  : 'No people were tracked in this video.'
                : 'Select a video to see its alerts.'}
            </div>
          </div>
        )}
      </div>

      <div className="glass-inset m-2 rounded-xl px-3 py-2.5 text-[9px] leading-4 text-muted">
        <div>Click an alert to jump to that moment.</div>
        <div className="mt-1">
          Potential events from the local model. Human review required.
        </div>
      </div>
    </aside>
  )
}
