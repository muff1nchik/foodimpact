import { useId, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import type { Distribution, Plan, PointSummary, Reference } from './api'
import { category } from './text'

export function distributionStatus(d: Distribution, stale: boolean) {
  if (stale) return { text: 'Устарел — пересчитайте план', tone: 'bad' }
  return d.status === 'approved' ? { text: 'Утверждено к передаче', tone: 'good' } : { text: 'Запланировано (черновик)', tone: '' }
}

const pointId = (point: PointSummary) => point.pickup_point_id ?? 'none'
const pointName = (point: PointSummary) => point.name ?? 'Пункт не назначен'
const sources = (point: PointSummary) => point.sources.filter((source) => source.packs > 0)
const STORAGE = 'foodimpact-fund-map-node'
const MODES = [['flow', 'Схема потоков'], ['point', 'По пунктам'], ['store', 'По магазинам']] as const

export function AidMap({ plan, previous, names, stale }: { plan: Plan; previous?: Plan; names: Reference; stale: boolean }) {
  const [mode, setMode] = useState<(typeof MODES)[number][0]>('flow')
  const [viewedPreviousFor, setViewedPreviousFor] = useState<number | null>(null)
  const [selected, setSelected] = useState<string | null>(() => sessionStorage.getItem(STORAGE))
  const [storeAt, setStoreAt] = useState<string | null>(null)
  const shown = previous && viewedPreviousFor === plan.id ? previous : plan
  const d = shown.distribution
  const status = distributionStatus(d, shown.id === plan.id ? stale : shown.stale)
  const stores = new Map(Object.entries(names.stores))
  let maxPacks = 1
  for (const point of d.points) for (const source of sources(point)) {
    stores.set(source.store_id, source.store_name)
    maxPacks = Math.max(maxPacks, source.packs)
  }
  const storeId = selected?.startsWith('store:') ? selected.slice('store:'.length) : null
  const storePoints = storeId ? d.points.filter((point) => sources(point).some((source) => source.store_id === storeId)) : []
  const activeStorePoint = storePoints.find((point) => pointId(point) === storeAt) ?? storePoints[0]
  const select = (key: string, open: boolean, at: string | null = null) => {
    if (open) sessionStorage.setItem(STORAGE, key)
    else sessionStorage.removeItem(STORAGE)
    setSelected(open ? key : null)
    setStoreAt(at)
  }

  return (
    <section className="card distribution" data-testid="aid-map" aria-labelledby="aid-map-title">
      <header>
        <div>
          <h3 id="aid-map-title">Куда магазины отправят продукты</h3>
          <p className="hint" data-testid="map-status" aria-live="polite">
            План №{shown.id}: <span data-testid="distribution-status" className={status.tone === 'bad' ? 'deficit' : undefined}>{status.text}</span>
          </p>
        </div>
        {previous && (
          <div className="segments" role="group" aria-label="План распределения">
            {[previous, plan].map((choice) => (
              <button type="button" key={choice.id} aria-pressed={choice.id === shown.id}
                onClick={() => setViewedPreviousFor(choice.id === previous.id ? plan.id : null)}>План №{choice.id}</button>
            ))}
          </div>
        )}
      </header>
      <div className="distribution-modes" role="group" aria-label="Вид распределения">
        {MODES.map(([id, label]) => (
          <button type="button" key={id} aria-pressed={mode === id} onClick={() => setMode(id)}>{label}</button>
        ))}
      </div>
      {mode === 'flow' && (
        <p className="hint flow-reading" data-testid="map-note">
          Линии идут от магазинов к пунктам выдачи. Чем толще линия, тем больше упаковок. Пункты условные.
        </p>
      )}
      {shown.lines.length === 0 ? <p className="hint" data-testid="map-empty">В плане нет позиций — связей нет.</p>
        : d.totals.store_packs === 0 && <p className="hint" data-testid="map-empty">В этом плане только закупки фонда.</p>}
      {mode === 'flow' && (
        <div className="distribution-grid" data-testid="flow-groups">
          {d.points.map((point) => {
            const id = pointId(point)
            const key = `point:${id}`
            const pointOpen = selected === key
            const activeStore = activeStorePoint === point ? storeId : null
            return (
              <FlowGroup key={id} point={point} maxPacks={maxPacks} pointOpen={pointOpen} activeStore={activeStore}
                togglePoint={() => select(key, !pointOpen)}
                toggleStore={(sourceId) => select(`store:${sourceId}`, activeStore !== sourceId, id)}>
                {activeStore && (
                  <StoreDetails id={activeStore} name={stores.get(activeStore) ?? activeStore} plan={shown} names={names} />
                )}
              </FlowGroup>
            )
          })}
        </div>
      )}
      {mode === 'point' && (
        <div className="distribution-grid" data-testid="distribution">
          {d.points.map((point) => (
            <article key={pointId(point)} className="distribution-card" data-testid={`point-${pointId(point)}`}>
              <PointDetails point={point} />
            </article>
          ))}
        </div>
      )}
      {mode === 'store' && (
        <div className="distribution-grid" data-testid="distribution-stores">
          {[...stores].sort(([a], [b]) => a.localeCompare(b)).map(([id, name]) => (
            <article key={id} className="distribution-card">
              <StoreDetails id={id} name={name} plan={shown} names={names} />
            </article>
          ))}
        </div>
      )}
      <p className="hint distribution-totals" data-testid="distribution-totals">
        Всего: из магазинов {d.totals.store_packs} уп., из закупок {d.totals.purchase_packs} уп.,
        семей с помощью {d.totals.households_helped}, не закрыто {d.totals.missing_packs} уп.
      </p>
    </section>
  )
}

function FlowGroup({ point, maxPacks, pointOpen, activeStore, togglePoint, toggleStore, children }: {
  point: PointSummary; maxPacks: number; pointOpen: boolean; activeStore: string | null
  togglePoint: () => void; toggleStore: (storeId: string) => void; children: ReactNode
}) {
  const details = useId()
  const plot = useRef<HTMLDivElement>(null)
  const gridSources = useRef<HTMLUListElement>(null)
  const destination = useRef<HTMLButtonElement>(null)
  const drawing = useRef<SVGSVGElement>(null)
  const [paths, setPaths] = useState<string[]>([])
  const rows = sources(point)

  useLayoutEffect(() => {
    const target = destination.current
    const list = gridSources.current
    const svg = drawing.current
    if (!target || !list || !svg || !plot.current) return

    const align = () => {
      const canvas = svg.getBoundingClientRect()
      const end = target.getBoundingClientRect()
      const items = Array.from(list.children)
      // Начала и входы в пункт упорядочены одинаково. У всех кривых одни
      // x-координаты опор, поэтому их вертикальный порядок сохраняется.
      setPaths(items.map((item, index) => {
        const start = item.getBoundingClientRect()
        const x1 = start.right - canvas.left
        const x2 = end.left - canvas.left
        const middle = (x1 + x2) / 2
        const y1 = start.top + start.height / 2 - canvas.top
        const y2 = end.top + end.height * ((index + 1) / (items.length + 1)) - canvas.top
        return `M${x1},${y1} C${middle},${y1} ${middle},${y2} ${x2},${y2}`
      }))
    }
    align()
    const observer = new ResizeObserver(align)
    for (const element of [plot.current, target, list, ...list.children]) observer.observe(element)
    return () => observer.disconnect()
  }, [point])

  const id = pointId(point)
  const name = pointName(point)
  return (
    <article className="distribution-card" data-testid={`flow-point-${id}`}>
      <div className="flow-labels" aria-hidden="true"><span>Магазины</span><span>Пункт выдачи</span></div>
      <div className="flow-plot" ref={plot}>
        {rows.length > 0 ? (
          <>
            <svg className="flow-lines" ref={drawing} aria-hidden="true">
              {rows.map((source, index) => paths[index] && (
                <path key={source.store_id} d={paths[index]} data-store={source.store_id}
                  strokeWidth={2 + 6 * source.packs / maxPacks} />
              ))}
            </svg>
            <ul className="flow-sources" ref={gridSources}>
              {rows.map((source) => (
                <li key={source.store_id}>
                  <button className="flow-source" type="button" aria-expanded={activeStore === source.store_id}
                    aria-controls={details} onClick={() => toggleStore(source.store_id)}>
                    <span>{source.store_name}</span>
                    <b data-testid={`map-edge-${source.store_id}-${id}`} data-packs={source.packs}>{source.packs} уп.</b>
                  </button>
                </li>
              ))}
            </ul>
          </>
        ) : <p className="hint flow-empty">Нет поставок из магазинов</p>}
        <button type="button" ref={destination} className="flow-destination"
          style={{ minHeight: Math.max(76, (rows.length + 1) * 14) }}
          data-testid={`map-node-point-${id}`} aria-label={`Пункт: ${name}, ${point.store_packs} уп. из магазинов`}
          aria-expanded={pointOpen} aria-controls={details} onClick={togglePoint}>
          <span>{name.replace(/ \(условный\)$/, '')}</span>
          <strong data-testid="flow-point-packs">{point.store_packs} уп.</strong>
          <small>из магазинов</small>
        </button>
      </div>
      <div className="flow-footer">
        <div className="flow-totals">
          <span>Закупки фонда <b>{point.purchase_packs} уп.</b></span>
          <span className="shortage">Дефицит <b>{point.missing_packs} уп.</b></span>
        </div>
        <button className="flow-detail-button" type="button" aria-expanded={pointOpen} aria-controls={details} onClick={togglePoint}>
          По категориям <span aria-hidden="true">⌄</span>
        </button>
      </div>
      <div id={details} hidden={!pointOpen && !activeStore} className="flow-details" data-testid="map-details">
        {pointOpen ? <PointDetails point={point} /> : children}
      </div>
    </article>
  )
}

function PointDetails({ point }: { point: PointSummary }) {
  return (
    <div data-testid="map-point-details">
      <h4 data-testid="point-name">{pointName(point)}</h4>
      <dl>
        <dt>Семей с помощью</dt><dd data-testid="households">{point.households_helped} из {point.households_total}</dd>
        <dt>Из магазинов</dt><dd data-testid="store-packs">{point.store_packs} уп.</dd>
        <dt>Закупки фонда</dt><dd data-testid="purchase-packs">{point.purchase_packs} уп.</dd>
        <dt>Не закрыто</dt><dd data-testid="missing">{point.missing_packs} уп.</dd>
      </dl>
      <ul data-testid="sources">
        {sources(point).map((source) => (
          <li key={source.store_id} data-testid={`map-source-${source.store_id}`}>{source.store_name} — {source.packs} уп.</li>
        ))}
      </ul>
      {point.deficits.length > 0 ? (
        <>
          <h4>Не закрыто по категориям</h4>
          <ul className="deficit" data-testid="deficits">{point.deficits.map((item) => (
            <li key={item.category}>{category(item.category)}: {item.missing_packs} уп.</li>
          ))}</ul>
        </>
      ) : <p className="hint">Дефицита по категориям нет.</p>}
    </div>
  )
}

function StoreDetails({ id, name, plan, names }: { id: string; name: string; plan: Plan; names: Reference }) {
  const targets = plan.distribution.points.flatMap((point) => {
    const source = sources(point).find((item) => item.store_id === id)
    return source ? [{ point, packs: source.packs }] : []
  })
  const products = new Map<string | null, Map<string, number>>()
  for (const line of plan.lines) {
    if (line.source !== 'batch' || !line.batch_id || names.batch_stores[line.batch_id] !== id) continue
    const point = names.household_points[line.household_id] ?? null
    const sku = names.skus[line.sku_id] ?? line.sku_id
    const items = products.get(point) ?? new Map<string, number>()
    items.set(sku, (items.get(sku) ?? 0) + line.packs)
    products.set(point, items)
  }
  return (
    <div data-testid="map-store-details" data-store={id}>
      <h4>{name}</h4>
      {targets.length === 0 ? <p>По этому плану из магазина ничего не направлено.</p> : (
        <>
          <p>Направлено в пункты: <b data-testid="map-store-total">{targets.reduce((sum, target) => sum + target.packs, 0)} уп.</b></p>
          <ul>{targets.map(({ point, packs }) => (
            <li key={pointId(point)} data-testid={`map-store-target-${pointId(point)}`}>
              <b>{pointName(point)}</b> — {packs} уп.
              {[...(products.get(point.pickup_point_id) ?? [])].map(([sku, amount]) => (
                <div className="hint" key={sku}>{sku} — {amount} уп.</div>
              ))}
            </li>
          ))}</ul>
        </>
      )}
    </div>
  )
}
