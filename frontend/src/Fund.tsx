import { useCallback, useEffect, useState } from 'react'
import { AidMap } from './AidMap'
import { RideComparison } from './RideComparison'
import { api, ApiError, type Budget, type Comparison, type Figures, type Plan, type Reference, type ReplacementSource } from './api'
import { category, delta, money, moneyDelta, parseRubles, reason, when } from './text'
import { ErrorBox, Loading, useResource } from './ui'

const TOKEN = 'demo-fund'
const DAY = 24 * 60 * 60 * 1000

/** Передача через сутки после демо-часов API: часы браузера не участвуют. */
async function createPlan() {
  const { demo_now } = await api<{ demo_now: string }>(TOKEN, '/health')
  const handover_at = new Date(Date.parse(demo_now) + DAY).toISOString()
  return api<Plan>(TOKEN, '/fund/plans', 'POST', { handover_at })
}

export function Fund({ jumpToRides = false }: { jumpToRides?: boolean }) {
  const load = useCallback(async () => {
    const [budget, plans, names] = await Promise.all([
      api<Budget>(TOKEN, '/fund/budget'),
      api<Plan[]>(TOKEN, '/fund/plans'),
      api<Reference>(TOKEN, '/fund/reference'),
    ])
    return { budget, plans, names }
  }, [])
  const { data, error, busy, run } = useResource(load)
  const [staleId, setStaleId] = useState<number | null>(null)
  const [lostResponseId, setLostResponseId] = useState<number | null>(null)
  const plan = data?.plans[0]
  const rideHeading = jumpToRides && data ? (plan ? 'ride-comparison-title' : 'ride-empty-title') : null
  useEffect(() => {
    if (!rideHeading) return
    const heading = document.getElementById(rideHeading)
    heading?.focus({ preventScroll: true })
    heading?.closest('section')?.scrollIntoView({ block: 'start' })
  }, [rideHeading, plan?.id])
  if (!data) return <section><h2>Кабинет фонда</h2><ErrorBox error={error} /><Loading failed={!!error} /></section>

  const { budget, plans, names } = data
  const stale = plan?.id === staleId || !!plan?.stale
  const previous = plans.find((item) => item.id === plan?.comparison?.previous_plan_id)
  const approve = (id: number) =>
    run(async () => {
      try {
        await api(TOKEN, `/fund/plans/${id}/approve`, 'POST')
      } catch (e) {
        if (e instanceof ApiError && e.code === 'plan_stale') setStaleId(id)
        if (!(e instanceof ApiError && e.code === 'network')) throw e
        // Ответ не дошёл, но сервер мог уже сохранить план: спрашиваем его состояние, а не гадаем.
        let checked: Plan
        try {
          checked = await api<Plan>(TOKEN, `/fund/plans/${id}`)
        } catch {
          throw new ApiError('approve_unknown')
        }
        if (checked.status !== 'approved') throw e
        setLostResponseId(id)
      }
    })
  const allNames = { ...names.skus, ...names.households, ...names.batches }
  const calculate = (
    <button className={plan ? 'secondary' : ''} disabled={busy} onClick={() => run(createPlan)}>
      {plan ? 'Пересчитать план' : 'Рассчитать план'}
    </button>
  )

  return (
    <section className="fund-workspace">
      <div className="fund-hero">
        <div>
          {plan && <div className="fund-plan-label">
            <b>Городской план №{plan.id}</b>
            <span className={`badge ${stale ? 'bad' : plan.status === 'approved' ? 'good' : ''}`} data-testid="plan-status">
              {stale ? 'Устарел' : plan.status === 'draft' ? 'Черновик — не утверждён' : 'Утверждён'}
            </span>
          </div>}
          <h2>{plan ? 'Куда пойдёт помощь' : 'Кабинет фонда'}</h2>
        </div>
        <div className="fund-actions">
          {plan?.comparison && <button className="secondary" onClick={() => {
            const comparison = document.getElementById('comparison-title')
            comparison?.focus({ preventScroll: true })
            comparison?.scrollIntoView({ block: 'start' })
          }}>Сравнить планы</button>}
          {(plan || !jumpToRides) && calculate}
          {plan?.status === 'draft' && (
            <button disabled={busy || stale || plan.lines.length === 0} onClick={() => approve(plan.id)}>Утвердить план</button>
          )}
        </div>
      </div>
      {plan && <PlanMetrics plan={plan} budget={budget} families={Object.keys(names.households).length} />}
      <div className="fund-budget">
        <dl>
          <div><dt>Бюджет закупок</dt><dd data-testid="budget-total">{money(budget.total_kopecks)}</dd></div>
          <div><dt>Потрачено</dt><dd data-testid="budget-spent">{money(budget.spent_kopecks)}</dd></div>
          <div><dt>Остаток</dt><dd data-testid="budget-remaining">{money(budget.remaining_kopecks)}</dd></div>
        </dl>
        <details>
          <summary>Управление бюджетом</summary>
          <BudgetForm busy={busy} save={(total_kopecks) => run(() => api(TOKEN, '/fund/budget', 'PUT', { total_kopecks }))} />
        </details>
      </div>
      <ErrorBox error={error} names={allNames} />
      {plan && plan.id === lostResponseId && plan.status === 'approved' && (
        <p className="notice" role="status" data-testid="approve-notice">
          Связь прервалась, и ответ сервера не дошёл, но план утверждён: состояние проверено повторным запросом. Утверждать заново не нужно.
        </p>
      )}
      {plan ? <PlanView plan={plan} previous={previous} names={names} stale={stale} />
        : jumpToRides ? (
          <section className="card ride-empty" aria-labelledby="ride-empty-title">
            <h3 id="ride-empty-title" tabIndex={-1}>Сравнение рейсов</h3>
            <p>Планов ещё нет. Рассчитайте план, чтобы сравнить рейсы.</p>
            {calculate}
          </section>
        ) : <p>Планов ещё нет.</p>}
      {plans.length > 1 && (
        <details>
          <summary>Предыдущие планы ({plans.length - 1})</summary>
          <ul>{plans.slice(1).map((p) => (
            <li key={p.id} data-testid={`previous-plan-${p.id}`}>
              План №{p.id}: {p.status === 'approved' ? 'утверждён' : p.stale ? 'черновик устарел' : 'черновик'}
              {p.replaced_by_plan_id !== null && `, заменён пересчётом в плане №${p.replaced_by_plan_id}`}, закупки {money(p.purchase_total_kopecks)}
            </li>
          ))}</ul>
        </details>
      )}
    </section>
  )
}

function BudgetForm({ busy, save }: { busy: boolean; save: (kopecks: number) => void }) {
  const [value, setValue] = useState('')
  const kopecks = parseRubles(value)
  return (
    <form className="inline" onSubmit={(e) => { e.preventDefault(); if (kopecks !== null) { save(kopecks); setValue('') } }}>
      <label>Новый общий бюджет, ₽
        <input inputMode="decimal" value={value} onChange={(e) => setValue(e.target.value)} />
      </label>
      <button className="secondary" disabled={busy || kopecks === null}>Изменить бюджет</button>
    </form>
  )
}

function PlanMetrics({ plan, budget, families }: { plan: Plan; budget: Budget; families: number }) {
  const totals = plan.distribution.totals
  return (
    <dl className="fund-metrics">
      <div><dt>Из магазинов</dt><dd>{totals.store_packs} уп.<small>Из подтверждённых партий</small></dd></div>
      <div><dt>Закупки по плану</dt><dd><b data-testid="plan-total">{money(plan.purchase_total_kopecks)}</b><small>{totals.purchase_packs} уп. · бюджет {money(budget.total_kopecks)}</small></dd></div>
      <div><dt>Семьи с помощью</dt><dd>{totals.households_helped} из {families}</dd></div>
      <div><dt>Осталось закрыть</dt><dd>{totals.missing_packs} уп.</dd></div>
    </dl>
  )
}

function PlanView({ plan, previous, names, stale }: { plan: Plan; previous?: Plan; names: Reference; stale: boolean }) {
  const draft = plan.status === 'draft'
  const households = Object.keys(names.households).sort()
  const batchWide = plan.exclusions.filter((e) => e.household_id === null)
  const c = plan.comparison
  return (
    <div data-testid="plan">
      {draft && plan.lines.length === 0 && <p>В плане нет позиций: нечего утверждать.</p>}
      {stale && <p>Нажмите «Пересчитать план», чтобы учесть изменения.</p>}
      {c?.previous_stale && (
        <p className="notice plan-notice">
          План №{c.previous_plan_id} устарел. Распределение пересчитано в плане №{plan.id}.
          {c.reasons[0] && <> {describeReason(c.reasons[0], names)}.</>}
        </p>
      )}
      <AidMap plan={plan} previous={previous} names={names} stale={stale} />
      {c && <ComparisonView c={c} names={names} status={plan.status} />}
      <RideComparison plan={plan} names={names} stale={stale} />
      <h3>Состав помощи по семьям</h3>
      <p className="hint">Передача {when(plan.handover_at)}. План сначала использует подтверждённые партии, затем самые дешёвые допустимые покупки.</p>
      <div className="grid">
        {households.map((id) => {
          const lines = plan.lines.filter((l) => l.household_id === id)
          const deficits = plan.deficits.filter((d) => d.household_id === id)
          const excluded = plan.exclusions.filter((e) => e.household_id === id)
          return (
            <article className="card" key={id} data-testid={`plan-${id}`}>
              <h3>{names.households[id]}</h3>
              <p className="hint">{names.pickup_points[names.household_points[id] ?? ''] ?? 'Пункт не назначен'}</p>
              <h4>{draft ? 'Предлагается передать' : 'Передаётся'}</h4>
              {lines.length === 0 ? <p>Ничего.</p> : (
                <ul>{lines.map((l) => (
                  <li key={`${l.source}-${l.sku_id}-${l.batch_id}`}>
                    {names.skus[l.sku_id]} — {l.packs} уп.,{' '}
                    {l.source === 'batch'
                      ? `из партии ${l.batch_id}, ${names.stores[names.batch_stores[l.batch_id!]] ?? 'магазин неизвестен'}`
                      : `закупка ${money(l.packs * l.unit_price_kopecks)}`}
                  </li>
                ))}</ul>
              )}
              {deficits.length > 0 && (<>
                <h4>Не закрыто</h4>
                <ul className="deficit">{deficits.map((d) => <li key={d.category}>{category(d.category)}: {d.missing_packs} уп. — {reason(d.reason)}</li>)}</ul>
              </>)}
              {excluded.length > 0 && (
                <details>
                  <summary>Что не подходит семье</summary>
                  <ul>{excluded.map((e) => <li key={e.batch_id}>{names.batches[e.batch_id]} ({e.batch_id}): {e.reasons.map(reason).join(', ')}</li>)}</ul>
                </details>
              )}
            </article>
          )
        })}
      </div>
      <div className="card" data-testid="excluded-batches">
        <h3>Исключённые партии</h3>
        {batchWide.length === 0 ? <p>Нет.</p> : (
          <ul>{batchWide.map((e) => <li key={e.batch_id}>{names.batches[e.batch_id]} ({e.batch_id}): {e.reasons.map(reason).join(', ')}</li>)}</ul>
        )}
      </div>
    </div>
  )
}

function describeReason(r: Comparison['reasons'][number], names: Reference) {
  const subject = r.batch_id
    ? `${r.store_name ?? 'Магазин неизвестен'}, ${names.batches[r.batch_id] ?? r.batch_id} (партия ${r.batch_id})`
    : r.sku_id ? names.skus[r.sku_id] ?? r.sku_id : r.category ? category(r.category) : null
  return subject ? `${subject}: ${reason(r.code)}` : reason(r.code)
}

/** «До и после пересчёта»: показатели заменённого черновика и нового плана, все числа — из двух планов. */
function ComparisonView({ c, names, status }: { c: Comparison; names: Reference; status: Plan['status'] }) {
  const direct = c.replacements.filter((r) => r.direct)
  const indirect = c.replacements.filter((r) => !r.direct)
  const source = (x: ReplacementSource) =>
    x.source === 'batch'
      ? `${names.skus[x.sku_id] ?? x.sku_id} ${x.packs} уп. из партии ${x.batch_id} (${x.store_name ?? 'магазин неизвестен'})`
      : `${names.skus[x.sku_id] ?? x.sku_id} ${x.packs} уп., закупка ${money(x.kopecks)}`
  const change = (r: Comparison['replacements'][number]) => (
    <li key={`${r.household_id}-${r.category}`} data-testid={`change-${r.household_id}-${r.category}`}>
      <b>{names.households[r.household_id] ?? r.household_id}</b>
      {' '}({names.pickup_points[r.pickup_point_id ?? ''] ?? 'пункт не назначен'}), {category(r.category)}:{' '}
      {r.removed.length > 0 && <>убрано — {r.removed.map(source).join('; ')}. </>}
      {r.added.length > 0 ? <>Замена — {r.added.map(source).join('; ')}. </> : r.direct && <>Замены нет. </>}
      Не закрыто: {r.missing_before} → {r.missing_after} уп.
    </li>
  )
  return (
    <section className="card fund-comparison" data-testid="comparison" aria-labelledby="comparison-title">
      <h3 id="comparison-title" tabIndex={-1}>Что изменилось</h3>
      <p className="hint">Сравнение планов №{c.previous_plan_id} и №{c.plan_id}</p>
      <dl className="comparison-overview">
        <div><dt>Из магазинов</dt><dd>{c.totals.before.store_packs} → {c.totals.after.store_packs} уп.</dd></div>
        <div><dt>Закупки фонда</dt><dd>{money(c.totals.before.purchase_kopecks)} → {money(c.totals.after.purchase_kopecks)}</dd></div>
        {c.points.map((point) => (
          <div key={point.pickup_point_id ?? 'none'}>
            <dt>Дефицит · {point.name ?? 'Пункт не назначен'}</dt>
            <dd>{point.before.missing_packs} → {point.after.missing_packs} уп.</dd>
          </div>
        ))}
      </dl>
      <details>
        <summary>Причины и изменения по категориям</summary>
        <div className="comparison-status">
          <span className={`badge ${c.previous_stale ? 'bad' : ''}`} data-testid="comparison-previous">
            План №{c.previous_plan_id}: {c.previous_stale ? 'устарел' : 'заменён'}
          </span>
          <span className={`badge ${status === 'approved' ? 'good' : ''}`} data-testid="comparison-current">
            План №{c.plan_id}: {status === 'approved' ? 'утверждён' : 'черновик'}
          </span>
        </div>
        <h4>Причина пересчёта</h4>
        {c.reasons.length === 0 ? (
          <p data-testid="comparison-reasons">Причина не зафиксирована: на момент пересчёта старый черновик ещё можно было утвердить.</p>
        ) : (
          <ul data-testid="comparison-reasons">{c.reasons.map((r) => (
            <li key={`${r.code}-${r.batch_id}-${r.sku_id}-${r.category}`}>
              {describeReason(r, names)}
            </li>
          ))}</ul>
        )}
        {direct.length > 0 && (<>
          <h4>Откуда пришла замена</h4>
          <ul data-testid="comparison-replacements">{direct.map(change)}</ul>
        </>)}
        {indirect.length > 0 && (<>
          <h4>Другие изменения из-за перераспределения бюджета и остатков</h4>
          <ul data-testid="comparison-indirect">{indirect.map(change)}</ul>
        </>)}
        <CompareTable testId="comparison-totals" title="Весь город" before={c.totals.before} after={c.totals.after} deficits={[]} c={c} />
        <div className="grid compare-grid">
          {c.points.map((p) => (
            <CompareTable key={p.pickup_point_id ?? 'none'} testId={`compare-${p.pickup_point_id ?? 'none'}`}
              title={p.name ?? 'Пункт не назначен'} before={p.before} after={p.after} deficits={p.deficits} c={c} />
          ))}
        </div>
      </details>
    </section>
  )
}

function CompareTable({ testId, title, before, after, deficits, c }: {
  testId: string; title: string; before: Figures; after: Figures
  deficits: { category: string; before: number; after: number }[]; c: Comparison
}) {
  const rows: [string, string, string, string, string][] = [
    ['store', 'Из магазинов', `${before.store_packs} уп.`, `${after.store_packs} уп.`, delta(after.store_packs - before.store_packs)],
    ['purchase-packs', 'Закупки', `${before.purchase_packs} уп.`, `${after.purchase_packs} уп.`, delta(after.purchase_packs - before.purchase_packs)],
    ['purchase-money', 'Закупки, сумма', money(before.purchase_kopecks), money(after.purchase_kopecks), moneyDelta(after.purchase_kopecks - before.purchase_kopecks)],
    ['missing', 'Не закрыто', `${before.missing_packs} уп.`, `${after.missing_packs} уп.`, delta(after.missing_packs - before.missing_packs)],
    ...deficits.map((d): [string, string, string, string, string] =>
      [`deficit-${d.category}`, `—\u00a0${category(d.category)}`, `${d.before} уп.`, `${d.after} уп.`, delta(d.after - d.before)]),
  ]
  return (
    <div className="compare" data-testid={testId}>
      <table>
        <caption>{title}</caption>
        <thead><tr><th scope="col">Показатель</th><th scope="col">План №{c.previous_plan_id}</th><th scope="col">План №{c.plan_id}</th><th scope="col">Разница</th></tr></thead>
        <tbody>{rows.map(([key, label, b, a, d]) => (
          <tr key={key} data-testid={`row-${key}`}>
            <th scope="row">{label}</th><td data-testid="before">{b}</td><td data-testid="after">{a}</td>
            <td data-testid="delta" className={d === '0' || d === '0,00 ₽' ? '' : 'changed'}>{d}</td>
          </tr>
        ))}</tbody>
      </table>
    </div>
  )
}
