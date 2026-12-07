import { useEffect, useState } from 'react'
import { distributionStatus } from './AidMap'
import type { Plan, Reference } from './api'
import {
  BASE, MINUTE, SERVICE_MINUTES, compareRides, demoTransport, nodeName, type Ride, type Scenario,
} from './logistics'
import { money, when } from './text'

export function RideComparison({ plan, names, stale }: { plan: Plan; names: Reference; stale: boolean }) {
  const [scenario, setScenario] = useState<Scenario>('normal')
  const transport = demoTransport(scenario)
  const { start, storePacks, purchasePacks, purchaseKopecks, separate, combined } = compareRides(plan, names, transport)
  const individualRides = separate.flatMap(({ result }) => 'stops' in result ? [result] : [])
  const allSeparate = individualRides.length === separate.length
  const status = distributionStatus(plan.distribution, stale)
  const canCompare = !stale && combined !== null
  const sharedRide = combined && 'stops' in combined ? combined : null
  const savedKm = sharedRide && allSeparate ? individualRides.reduce((total, ride) => total + ride.km, 0) - sharedRide.km : 0

  return (
    <section className="card ride-lab" data-testid="ride-comparison" aria-labelledby="ride-comparison-title">
      <header>
        <div>
          <p className="ride-kicker">Логистика · план №{plan.id}{stale && ` · ${status.text}`}</p>
          <h3 id="ride-comparison-title" tabIndex={-1}>Сравнение рейсов</h3>
        </div>
        {canCompare && (
          <div className="segments" role="group" aria-label="Сценарий окон">
            <button type="button" aria-pressed={scenario === 'normal'} onClick={() => setScenario('normal')}>Обычные окна</button>
            <button type="button" aria-pressed={scenario === 'conflict'} onClick={() => setScenario('conflict')}>Конфликт окон</button>
          </div>
        )}
      </header>
      <dl className="ride-cargo">
        <dt>Из магазинов</dt><dd data-testid="ride-store-packs">{storePacks} уп.</dd>
        <dt>Закупки фонда</dt><dd data-testid="ride-purchase-packs">{purchasePacks} уп. · {money(purchaseKopecks)}</dd>
      </dl>
      {stale ? (
        <p>Пересчитайте план, чтобы обновить сравнение рейсов.</p>
      ) : !combined ? (
        <p>В плане нет магазинных партий для перевозки.</p>
      ) : (
        <>
          <div className="ride-grid">
            <article className="ride-option" data-testid="separate-rides">
              <h4>Отдельные поездки</h4>
              {allSeparate ? <RideTotals rides={individualRides} /> : (
                <p data-testid="separate-incomplete">Выполнимые поездки — {individualRides.length} из {separate.length}.
                  Итог для всего плана пока недоступен.</p>
              )}
              <details className="separate-details">
                <summary>Остановки отдельных поездок</summary>
                <ol className="ride-list">
                  {separate.map(({ store, point, result }) => (
                    <li key={JSON.stringify([store, point])}>
                      {'stops' in result ? <RideView ride={result} names={names} start={start} /> : (
                        <>
                          <b>{store ? nodeName(store, names) : 'Магазин неизвестен'} → {point ? nodeName(point, names) : 'Пункт не назначен'}</b>
                          <Reasons reasons={result.reasons} />
                        </>
                      )}
                    </li>
                  ))}
                </ol>
              </details>
            </article>
            <article className="ride-option" data-testid="combined-ride">
              <h4>Объединённый рейс</h4>
              {'stops' in combined ? (
                <>
                  <RideTotals rides={[combined]} />
                  <RideView ride={combined} names={names} start={start} showTotals={false} />
                </>
              ) : (
                <>
                  <p><b>Рейс недоступен</b></p>
                  <Reasons reasons={combined.reasons} />
                </>
              )}
            </article>
          </div>
          {savedKm > 0 && <p className="ride-savings"><b>−{savedKm} км</b> для тех же {storePacks} уп.</p>}
          {sharedRide && <RideTimeline key={plan.id} ride={sharedRide} start={start} names={names} />}
          <details className="ride-rules">
            <summary>Условия расчёта</summary>
            <p>Каждый рейс выезжает с базы {Number.isFinite(start) ? when(new Date(start).toISOString()) : 'за два часа до передачи'} и возвращается на базу.
              Окна открыты от выезда до времени передачи. {scenario === 'conflict' &&
                'У магазинов 1 и 2 забор возможен только с 20-й по 25-ю минуту после выезда.'}</p>
            <p>Погрузка и выгрузка занимают по {SERVICE_MINUTES.pickup} мин на остановку. При раннем приезде машина ждёт открытия.
              Обслуживание нужно закончить к закрытию окна. Магазин и пункт посещаются по одному разу за рейс.</p>
            <p>Машина вмещает {transport.capacity} уп. и поддерживает комнатную температуру и охлаждение в разных отсеках.
              До забора партия хранится в подходящих условиях в магазине.</p>
            <p>Время отдельных поездок суммируется. Они рассчитываются как независимые выезды.</p>
          </details>
        </>
      )}
      <p className="hint">Демосимуляция на условной матрице. Закупки фонда учтены отдельно.</p>
    </section>
  )
}

const rideClock = new Intl.DateTimeFormat('ru-RU', { timeZone: 'Europe/Moscow', hour: '2-digit', minute: '2-digit' })

function RideTimeline({ ride, start, names }: { ride: Ride; start: number; names: Reference }) {
  const [step, setStep] = useState(0)
  const [playing, setPlaying] = useState(false)
  const finish = ride.stops.length + 1
  useEffect(() => {
    if (!playing) return
    const timer = window.setTimeout(() => {
      setStep(step + 1)
      if (step + 1 === finish) setPlaying(false)
    }, 800)
    return () => window.clearTimeout(timer)
  }, [playing, step, finish])

  const stops = [{ node: BASE, end: 0 }, ...ride.stops, { node: BASE, end: ride.minutes }]
  const active = stops[step]
  const handling = ride.stops[step - 1]
  const packs = handling?.cargo.reduce((total, item) => total + item.packs, 0)
  return (
    <div className="ride-timeline">
      <header>
        <h4>Остановки объединённого рейса</h4>
        <button type="button" onClick={() => {
          if (!playing && step === finish) setStep(0)
          setPlaying(!playing)
        }}>{playing ? 'Пауза' : 'Воспроизвести'}</button>
      </header>
      <label className="ride-progress">
        <span>Время в пути с остановками</span>
        <b>{active.end} из {ride.minutes} мин</b>
        <progress value={active.end} max={ride.minutes} />
      </label>
      <ol>
        {stops.map((stop, index) => (
          <li key={index}>
            <button type="button" aria-pressed={step === index} onClick={() => { setPlaying(false); setStep(index) }}>
              {nodeName(stop.node, names)}<small>{rideClock.format(start + stop.end * MINUTE)} МСК</small>
            </button>
          </li>
        ))}
      </ol>
      <p className="hint">
        {handling ? `${handling.kind === 'pickup' ? 'Погрузка' : 'Выгрузка'} завершена · ${packs} уп.`
          : step === 0 ? 'Выезд с базы. Машина пуста.' : 'Возвращение на базу. Все партии доставлены.'}
      </p>
    </div>
  )
}

function RideTotals({ rides }: { rides: Ride[] }) {
  return (
    <dl className="ride-metrics">
      <div><dt>Рейсов</dt><dd data-testid="ride-count">{rides.length}</dd></div>
      <div><dt>Пробег</dt><dd data-testid="ride-distance">{rides.reduce((sum, ride) => sum + ride.km, 0)} км</dd></div>
      <div><dt>Время</dt><dd data-testid="ride-time">{rides.reduce((sum, ride) => sum + ride.minutes, 0)} мин</dd></div>
    </dl>
  )
}

function RideView({ ride, names, start, showTotals = true }: { ride: Ride; names: Reference; start: number; showTotals?: boolean }) {
  const path = [BASE, ...ride.stops.map((stop) => stop.node), BASE]
  return (
    <>
      <p className="ride-path" data-testid="ride-path">{path.map((node) => nodeName(node, names)).join(' → ')}</p>
      {showTotals && <p className="hint">{ride.km} км · {ride.minutes} мин</p>}
      <details>
        <summary>Партии и время на остановках</summary>
        <p className="hint">Максимальная загрузка — {ride.peakPacks} уп.</p>
        <ol className="ride-stops">
          {ride.stops.map((stop) => {
            const operation = stop.kind === 'pickup' ? 'Погрузка' : 'Выгрузка'
            const waiting = stop.end - SERVICE_MINUTES[stop.kind] - stop.arrival
            return (
              <li key={stop.node} data-stop={stop.node} data-operation={stop.kind}>
                <b>{nodeName(stop.node, names)}</b>
                <div className="hint">{operation} завершена {when(new Date(start + stop.end * MINUTE).toISOString())}
                  {waiting > 0 && ` · ожидание ${waiting} мин`}</div>
                <ul>{stop.cargo.map((item) => (
                  <li key={item.batchId} data-batch={item.batchId} data-packs={item.packs}>
                    {item.name} ({item.batchId}) — {item.packs} уп.
                  </li>
                ))}</ul>
              </li>
            )
          })}
        </ol>
      </details>
    </>
  )
}

function Reasons({ reasons }: { reasons: string[] }) {
  return <ul className="deficit" data-testid="ride-reasons">{reasons.map((reason) => <li key={reason}>{reason}</li>)}</ul>
}
