import { useCallback } from 'react'
import { api, type HouseholdSet } from './api'
import { ScreenIcon } from './ScreenIcon'
import { category, money, reason } from './text'
import { ErrorBox, Loading, useResource } from './ui'

type Product = { name: string; packs: number; sources: Map<string, number> }
type Handover = { planId: number; date: string; products: Map<string, Product> }

const handoverFormat = new Intl.DateTimeFormat('ru-RU', {
  timeZone: 'Europe/Moscow', day: 'numeric', month: 'long', year: 'numeric', hour: '2-digit', minute: '2-digit',
})

function groupHandovers(items: HouseholdSet['items']) {
  const handovers = new Map<string, Handover>()
  for (const item of items) {
    const key = JSON.stringify([item.plan_id, item.handover_at])
    const handover = handovers.get(key) ?? { planId: item.plan_id, date: item.handover_at, products: new Map<string, Product>() }
    const product = handover.products.get(item.sku_id) ?? { name: item.sku_name, packs: 0, sources: new Map<string, number>() }
    product.packs += item.packs
    product.sources.set(item.source, (product.sources.get(item.source) ?? 0) + item.packs)
    handover.products.set(item.sku_id, product)
    handovers.set(key, handover)
  }
  return [...handovers.values()].sort((a, b) => Date.parse(a.date) - Date.parse(b.date) || a.planId - b.planId)
}

const sourceLabels: Record<string, string> = { batch: 'Из магазина', purchase: 'Закупка фонда' }

function HandoverTime({ date }: { date: string }) {
  return <time dateTime={date}>{handoverFormat.format(new Date(date))} МСК</time>
}

export function Family({ token }: { token: string }) {
  const load = useCallback(() => api<HouseholdSet>(token, '/household/set'), [token])
  const { data, error } = useResource(load)
  if (!data) return <section><h2>Мой набор</h2><ErrorBox error={error} /><Loading failed={!!error} /></section>

  const handovers = groupHandovers(data.items)
  const totalPacks = data.items.reduce((total, item) => total + item.packs, 0)
  const missing = data.needs.filter((need) => need.missing_packs > 0)
    .sort((a, b) => b.missing_packs - a.missing_packs)
  const covered = data.needs.filter((need) => need.missing_packs === 0)
  return (
    <section className="family-screen" aria-labelledby="family-title">
      <header className="family-heading">
        <span>{data.label}{handovers.length === 1 && ` · план №${handovers[0].planId}`}</span>
        <span data-testid="family-status" className={`badge ${handovers.length ? 'good' : ''}`}>
          {handovers.length ? (handovers.length === 1 ? 'Утверждён' : 'Наборы утверждены') : 'Утверждённого набора пока нет.'}
        </span>
        <h1 id="family-title">Мой набор</h1>
      </header>
      <ErrorBox error={error} />
      <section className="family-pickup" aria-labelledby="family-pickup-title">
        {data.pickup_point && <div className="family-pickup-art" aria-hidden="true"><ScreenIcon name="pin" /></div>}
        <p className="family-pickup-label"><ScreenIcon name="pin" /> Где получить</p>
        <h2 id="family-pickup-title" data-testid="family-point">
          {data.pickup_point?.name ?? 'Пункт выдачи пока не назначен'}
        </h2>
        {!data.pickup_point && <p>Фонд сообщит, где можно будет получить набор.</p>}
        {handovers.length > 0 ? (
          <div className="family-schedule" data-testid="family-schedule">
            <p className="family-pickup-label"><ScreenIcon name="clock" /> {handovers.length === 1 ? 'Передача по плану' : 'Передачи по планам'}</p>
            <ul>{handovers.map(({ planId, date }) => (
              <li key={JSON.stringify([planId, date])}>
                <HandoverTime date={date} />
                {handovers.length > 1 && <small>План №{planId}</small>}
              </li>
            ))}</ul>
          </div>
        ) : <p>Время передачи появится после утверждения набора.</p>}
      </section>

      {handovers.length > 0 && (
        <section className="family-section" data-testid="family-items" aria-labelledby="family-items-title">
          <div className="family-section-heading">
            <h2 id="family-items-title">Что в наборе</h2><span>{totalPacks} уп.</span>
          </div>
          {handovers.map(({ planId, date, products }) => (
            <div className="family-set" key={JSON.stringify([planId, date])} data-testid="family-handover" data-plan={planId}>
              <h3 className="family-set-heading">План №{planId}<span aria-hidden="true"> · </span><HandoverTime date={date} /></h3>
              <ul className="family-food">
                {[...products].map(([skuId, product]) => (
                  <li className="family-food-row" key={skuId} data-sku={skuId}>
                    <div>
                      <strong>{product.name}</strong>
                      <small className="family-sources">
                        {[...product.sources].map(([source, packs]) => (
                          <span key={source} data-source={source} data-packs={packs}>
                            {sourceLabels[source] ?? 'Источник не указан'}{product.sources.size > 1 && ` · ${packs} уп.`}
                          </span>
                        ))}
                      </small>
                    </div>
                    <b className="family-quantity" data-testid="family-product-quantity">{product.packs} уп.</b>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </section>
      )}

      <section className="family-section" aria-labelledby="family-needs-title">
        <div className="family-section-heading">
          <h2 id="family-needs-title">Чего не хватает</h2>
          {missing.length > 0 && <span>{missing.reduce((total, need) => total + need.missing_packs, 0)} уп.</span>}
        </div>
        {missing.length ? (
          <div className="family-needs">
            {missing.map((need, index) => (
              <details key={need.category} open={handovers.length > 0 && index === 0} data-testid={`need-${need.category}`}>
                <summary>
                  <b>{category(need.category)}</b>
                  <span className="family-missing">Не хватает {need.missing_packs} уп.</span>
                </summary>
                <div className="family-need-body">
                  <p>В утверждённых наборах {need.covered_packs} из {need.required_packs} уп.</p>
                  {need.reason && <p>Причина: {reason(need.reason)}.</p>}
                  {need.purchase_options.length ? (
                    <>
                      <h3>Допустимые покупки</h3>
                      <ul>{need.purchase_options.map((offer) => (
                        <li key={offer.sku_id}><span>{offer.name}</span><b>{money(offer.price_kopecks)}</b></li>
                      ))}</ul>
                    </>
                  ) : <p>Безопасных вариантов в каталоге нет.</p>}
                </div>
              </details>
            ))}
          </div>
        ) : <p>Все потребности закрыты.</p>}
        {covered.length > 0 && (
          <details className="family-extra">
            <summary>Закрытые потребности</summary>
            <ul>{covered.map((need) => (
              <li key={need.category} data-testid={`need-${need.category}`}>
                {category(need.category)}. В утверждённых наборах {need.covered_packs} из {need.required_packs} уп.
              </li>
            ))}</ul>
          </details>
        )}
      </section>
      {data.excluded.length > 0 && (
        <details className="family-extra" data-testid="family-exclusions">
          <summary>Почему некоторые партии не вошли</summary>
          <ul>{data.excluded.map((item, index) => (
            <li key={`${item.batch_id}-${index}`}>{item.sku_name}: {item.reasons.map(reason).join(', ')}</li>
          ))}</ul>
        </details>
      )}
    </section>
  )
}
