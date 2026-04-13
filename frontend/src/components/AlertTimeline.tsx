import type { Alert } from '../types';

interface AlertTimelineProps {
  alerts: Alert[];
}

export function AlertTimeline({ alerts }: AlertTimelineProps) {
  const recent = alerts.slice(0, 12);

  return (
    <div className='mt-3 rounded-xl bg-slate-950/70 border border-slate-800/80 px-3 py-2.5'>
      <div className='flex items-center justify-between mb-1.5'>
        <p className='text-[11px] uppercase tracking-[0.18em] text-slate-500'>
          Alert timeline
        </p>
        <span className='text-[10px] text-slate-600 font-mono'>
          {recent.length} recent
        </span>
      </div>
      <div className='flex items-center gap-1.5 overflow-x-auto pb-1'>
        {recent.length === 0 && (
          <span className='text-[11px] text-slate-600'>No alerts yet</span>
        )}
        {recent.map((a) => (
          <div
            key={a.id}
            className='flex-shrink-0 px-2 py-1 rounded-full border text-[10px] font-medium flex items-center gap-1.5 shadow-sm'
            title={a.message}
          >
            <span
              className={a.type === 'red' ? 'h-1.5 w-1.5 rounded-full bg-red-400' : 'h-1.5 w-1.5 rounded-full bg-amber-300'}
            />
            <span className='max-w-[120px] truncate'>
              {a.message}
            </span>
            <span className='text-[9px] text-slate-400 font-mono'>
              {new Date(a.timestamp * 1000).toLocaleTimeString([], {
                hour: '2-digit',
                minute: '2-digit',
              })}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

