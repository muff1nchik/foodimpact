import { useCallback, useId, useState } from 'react'
import { api, type Batch } from './api'
import { ALLERGENS, STORAGE, when } from './text'
import { ErrorBox, Loading, useResource } from './ui'

export function Store({ token, name }: { token: string; name: string }) {
  const load = useCallback(() => api<Batch[]>(token, '/store/batches'), [token])
  const { data, error, busy, run } = useResource(load)
  return (
    <section className="store-workspace" aria-labelledby="store-title">
      <header className="store-heading">
        <h2 id="store-title">Партии магазина: {name}</h2>
        <p className="hint">Фонд может запланировать передачу упаковок, которые подтвердил сотрудник магазина.</p>
      </header>
      <ErrorBox error={error} />
      {!data ? <Loading failed={!!error} /> : data.length === 0 ? <p>У магазина пока нет партий.</p> : (
        <div className="store-grid">
          {data.map((b) => (
            <BatchCard key={b.id} batch={b} busy={busy}
              confirm={(packs) => run(() => api(token, `/store/batches/${b.id}/confirm`, 'POST', { packs, condition_checked: true }))}
              withdraw={() => run(() => api(token, `/store/batches/${b.id}/withdraw`, 'POST'))} />
          ))}
        </div>
      )}
    </section>
  )
}

function BatchCard({ batch: b, busy, confirm, withdraw }: { batch: Batch; busy: boolean; confirm: (n: number) => void; withdraw: () => void }) {
  const confirmed = b.status === 'confirmed'
  const surplusKnown = !b.expired && b.potential_surplus_packs !== null
  const forecastNote = b.expired ? 'Срок годности истёк. Подтверждение недоступно.'
    : b.intraday_demand_unknown ? 'Срок истекает сегодня, остаток спроса до конца дня неизвестен. Укажите количество вручную.'
    : b.insufficient_history ? 'Недостаточно истории продаж. Укажите количество вручную.'
    : `Прогноз продаж до срока — ${b.expected_sales_packs} уп.`
  return (
    <article className="card store-batch" data-testid={`batch-${b.id}`}>
      <header>
        <div>
          <small>Партия {b.id}</small>
          <h3>{b.sku_name}</h3>
        </div>
        <span className={`badge ${b.expired ? 'bad' : confirmed ? 'good' : ''}`}>
          {b.expired ? 'Срок истёк' : confirmed ? 'Подтверждена' : 'Не подтверждена'}
        </span>
      </header>
      <p className="store-expiry">Годен до <time dateTime={b.expires_at}>{when(b.expires_at)}</time></p>
      <dl className="store-metrics">
        <div><dt>На складе</dt><dd data-testid="on-hand">{b.on_hand_packs} уп.</dd></div>
        <div>
          <dt>Излишек по прогнозу</dt>
          <dd data-testid="surplus-value" className={surplusKnown ? undefined : 'store-metric-unknown'}>
            {surplusKnown ? `${b.potential_surplus_packs} уп.` : 'Нет оценки'}
          </dd>
        </div>
        <div><dt>Подтверждено фонду</dt><dd data-testid="available">{b.available_packs} уп.</dd></div>
      </dl>
      <p className="hint store-forecast" data-testid="surplus">{forecastNote}</p>
      {confirmed ? (
        <button className="secondary" disabled={busy} onClick={withdraw}>Отозвать подтверждение</button>
      ) : !b.expired && <ConfirmForm batch={b} busy={busy} confirm={confirm} />}
      <details className="store-batch-details">
        <summary>Хранение и аллергены</summary>
        <dl>
          <dt>Хранение</dt><dd>{STORAGE[b.storage] ?? b.storage}</dd>
          <dt>Аллергены</dt>
          <dd>{b.allergens === null ? 'Неизвестны. Партия не будет выдана.' : b.allergens.map((a) => ALLERGENS[a] ?? a).join(', ') || 'нет'}</dd>
        </dl>
      </details>
    </article>
  )
}

/** Монтируется заново после отзыва, поэтому отметка о проверке не переносится. */
function ConfirmForm({ batch: b, busy, confirm }: { batch: Batch; busy: boolean; confirm: (n: number) => void }) {
  // Подсказка подставляется только из известного положительного излишка; null оставляет поле пустым.
  const [packs, setPacks] = useState(b.potential_surplus_packs ? String(b.potential_surplus_packs) : '')
  const [checked, setChecked] = useState(false)
  const hintId = useId()
  const value = packs.trim()
  const quantity = /^\d+$/.test(value) ? Number(value) : null
  const stock = b.on_hand_packs
  const invalid = value !== '' && quantity === null
  const aboveStock = quantity !== null && quantity > stock
  const canConfirm = !busy && checked && quantity !== null && quantity > 0 && !aboveStock
  const extra = quantity !== null && quantity > 0 && b.potential_surplus_packs !== null
    ? b.potential_surplus_packs - quantity : 0
  let hint = ''
  if (invalid) hint = `Введите целое число упаковок от 0 до ${stock}`
  else if (aboveStock) hint = `На складе ${stock} уп. Укажите количество до ${stock}`
  else if (quantity === 0) hint = 'Эта партия не будет передана'
  else if (extra > 0) hint = `По прогнозу можно добавить ещё ${extra} уп.`
  return (
    <form className="store-confirm" onSubmit={(e) => {
      e.preventDefault()
      if (canConfirm) confirm(quantity)
    }}>
      <label>Упаковок к передаче
        <input inputMode="numeric" value={packs} onChange={(e) => setPacks(e.target.value)}
          aria-describedby={hintId} aria-invalid={invalid || aboveStock || undefined} />
      </label>
      <div id={hintId} aria-live="polite" className={invalid || aboveStock ? 'store-input-hint deficit' : 'store-input-hint hint'}>{hint}</div>
      <label className="check">
        <input type="checkbox" checked={checked} onChange={(e) => setChecked(e.target.checked)} />
        Пригодность партии проверена
      </label>
      <button disabled={!canConfirm}>Подтвердить партию</button>
    </form>
  )
}
