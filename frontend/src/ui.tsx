import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError } from './api'
import { ERRORS, reason } from './text'

/** Загрузка с сервера и действия с блокировкой повторных нажатий. */
export function useResource<T>(load: () => Promise<T>) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<ApiError | null>(null)
  const [busy, setBusy] = useState(false)
  const lock = useRef(false)

  const reload = useCallback(async () => setData(await load()), [load])
  const fail = (e: unknown) => setError(e instanceof ApiError ? e : new ApiError('server'))

  useEffect(() => {
    reload().catch(fail)
  }, [reload])

  const run = async (action: () => Promise<unknown>) => {
    if (lock.current) return
    lock.current = true
    setBusy(true)
    setError(null)
    let failed = false
    try {
      await action()
    } catch (e) {
      failed = true
      fail(e)
    }
    // Ошибка самого действия объясняет больше, чем ошибка последующей перезагрузки: не затираем её.
    await reload().catch((e) => { if (!failed) fail(e) })
    lock.current = false
    setBusy(false)
  }
  return { data, error, busy, run }
}

export function ErrorBox({ error, names = {} }: { error: ApiError | null; names?: Record<string, string> }) {
  if (!error) return null
  const details = [
    ...new Set(
      error.details.map((d) => {
        const subject = d.batch_id ?? d.sku_id ?? d.household_id
        return (subject ? `${names[subject] ?? subject}: ` : '') + reason(d.code)
      }),
    ),
  ]
  return (
    <div className="alert" role="alert">
      <strong>{ERRORS[error.code] ?? 'Не удалось выполнить действие.'}</strong>
      {details.length > 0 && <ul>{details.map((d) => <li key={d}>{d}</li>)}</ul>}
    </div>
  )
}

export const Loading = ({ failed }: { failed: boolean }) =>
  failed ? <p>Данные не загружены. Обновите страницу.</p> : <p aria-live="polite">Загрузка…</p>
