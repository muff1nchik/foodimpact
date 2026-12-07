import { useCallback } from 'react'
import { api, type Experiment as Data } from './api'
import { money } from './text'
import { ErrorBox, Loading, useResource } from './ui'

const SCENARIOS: Record<string, string> = {
  normal: 'Обычный', low_budget: 'Мало бюджета', zero_budget: 'Нулевой бюджет',
  perishable_surplus: 'Избыток скоропорта', more_households: 'Больше семей',
  forecast_error: 'Ошибка прогноза', no_transport: 'Нет транспорта',
}
const STRATEGIES: Record<string, string> = {
  even: 'Равномерная', greedy: 'Жадная по приросту покрытия', fefo: 'FEFO: сначала ближайший срок', current: 'Текущая эвристика',
}

const percent = (share: number) => `${(share * 100).toFixed(1).replace('.', ',')} %`
const points = (delta: number) => `${delta > 0 ? '+' : delta < 0 ? '−' : ''}${Math.abs(delta * 100).toFixed(1).replace('.', ',')} п.п.`

export function Experiment({ scenario }: { scenario?: string }) {
  const load = useCallback(() => api<Data>('demo-fund', '/fund/experiment'), [])
  const { data, error } = useResource(load)
  return (
    <section className="simulation" data-testid="experiment">
      <h2>Симуляция: сравнение стратегий</h2>
      <ErrorBox error={error} />
      {!data ? <Loading failed={!!error} /> : <Results data={data} scenario={scenario} />}
    </section>
  )
}

function Results({ data, scenario }: { data: Data; scenario?: string }) {
  const selected = data.scenarios.find((s) => s.id === scenario) ?? data.scenarios[0]
  if (!selected) return <p>В сохранённой сводке нет сценариев.</p>
  const current = selected.strategies.find((s) => s.id === 'current')
  const best = [...selected.strategies].sort((a, b) => b.coverage_mean - a.coverage_mean)[0]
  return (
    <>
      <p>
        <b>Это результаты синтетических прогонов по {data.seeds} seed на сценарий ({data.name}).</b> Они не относятся к
        текущему плану, бюджету и семьям демо и не говорят о пользе на реальных данных.
      </p>
      <label className="picker">Сценарий
        <select value={selected.id} onChange={(e) => (location.hash = `#/fund/experiment/${e.target.value}`)}>
          {data.scenarios.map((s) => <option key={s.id} value={s.id}>{SCENARIOS[s.id] ?? s.id}</option>)}
        </select>
      </label>
      <p data-testid="scenario-budget">Бюджет закупок в одном прогоне: {money(selected.budget_kopecks)}.</p>
      {current && (
        <p className="card" data-testid="tradeoff">
          {best.id === 'current' ? 'Текущая эвристика даёт и самое высокое среднее покрытие в этом сценарии.' : (<>
            Цена приоритета наименее обеспеченной семьи: против стратегии с самым высоким средним покрытием
            («{STRATEGIES[best.id] ?? best.id}») у текущей эвристики среднее покрытие {points(current.coverage_mean - best.coverage_mean)},
            покрытие наименее обеспеченной семьи {points(current.coverage_min_mean - best.coverage_min_mean)}
          </>)}
        </p>
      )}
      <div className="grid">
        {selected.strategies.map((s) => (
          <article key={s.id} className={`card ${s.id === 'current' ? 'chosen' : ''}`} data-testid={`strategy-${s.id}`}>
            <header>
              <h3>{STRATEGIES[s.id] ?? s.id}</h3>
              {s.id === 'current' && <span className="badge good">используется в демо</span>}
            </header>
            <dl>
              <dt>Среднее покрытие</dt><dd className="main" data-testid="coverage-mean">{percent(s.coverage_mean)}</dd>
              <dt>Наименее обеспеченная семья</dt><dd className="main" data-testid="coverage-min">{percent(s.coverage_min_mean)}</dd>
              <dt>Расходы на закупки, в среднем</dt><dd data-testid="spent">{money(s.spent_kopecks_mean)}</dd>
              <dt>Нарушения ограничений, всего</dt><dd data-testid="violations">{s.violations}</dd>
              <dt>Прогонов</dt><dd data-testid="runs">{s.runs}</dd>
            </dl>
          </article>
        ))}
      </div>
      <p className="hint">
        Покрытие семьи — средняя по категориям доля закрытой потребности. «Среднее» усреднено по семьям и прогонам;
        «наименее обеспеченная семья» — минимум в каждом прогоне, усреднённый по прогонам. Все стратегии — эвристики,
        оптимальность не гарантируется. Прогноз в распределении не участвует.
      </p>
      <h3>Не оценивались</h3>
      <ul className="hint">
        {Object.entries(data.not_applicable).map(([id, why]) => <li key={id}>{SCENARIOS[id] ?? id}: {why}.</li>)}
      </ul>
    </>
  )
}
