import { useLayoutEffect, useRef, useState } from 'react'
import evaluation from './data/freshretail-eval.json'

const SERIES = [
  { key: 'actual', label: 'Факт', color: 'var(--ink)', dash: undefined },
  { key: 'FourWeekMean', label: 'Среднее четырёх одноимённых дней (FourWeekMean)', color: 'var(--amber)', dash: '8 5' },
  { key: 'C2', label: 'CatBoost C2', color: 'var(--green)', dash: '2 4' },
] as const

const { dates, examples, methods, pairs, predictionsPerMethod, maeRelativeDifferencePercent } = evaluation
type Example = (typeof examples)[number]

const axisLabel = 'Нормализованные продажи'
const number = new Intl.NumberFormat('ru-RU')
const exact = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 20 })
const mae = new Intl.NumberFormat('ru-RU', { minimumFractionDigits: 4, maximumFractionDigits: 4 })
const percent = new Intl.NumberFormat('ru-RU', { style: 'percent', minimumFractionDigits: 1, maximumFractionDigits: 1 })
const shortDate = (date: string) => date.slice(8, 10) + '.' + date.slice(5, 7)
const longDate = new Intl.DateTimeFormat('ru-RU', { day: 'numeric', month: 'long', timeZone: 'UTC' })
const period = longDate.formatRange(new Date(dates[0]), new Date(dates[dates.length - 1])) + ' ' + dates[0].slice(0, 4)
const pairId = (example: Example) => example.storeId + '-' + example.productId
const pairLabel = (example: Example) => 'Магазин ' + example.storeId + ' × товар ' + example.productId

// Фиксируем шкалу по всем примерам, чтобы смена пары не меняла высоту одинаковых значений.
const tickStep = 0.5
const maxSales = Math.max(...examples.flatMap(({ series }) => Object.values(series).flat()))
const tickCount = Math.max(1, Math.ceil(maxSales / tickStep))
const ticks = Array.from({ length: tickCount + 1 }, (_, k) => k * tickStep)
const yMax = ticks[tickCount]

function ForecastPlot({ example }: { example: Example }) {
  const container = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(320)
  useLayoutEffect(() => {
    const node = container.current
    if (!node) return
    const resize = () => setWidth(node.clientWidth)
    resize()
    const observer = new ResizeObserver(resize)
    observer.observe(node)
    return () => observer.disconnect()
  }, [])

  const height = 224
  const left = 31, right = width - 20, top = 12, bottom = height - 33
  const x = (index: number) => left + index * (right - left) / (dates.length - 1)
  const y = (value: number) => bottom - value * (bottom - top) / yMax
  return (
    <>
      <ul className="forecast-legend" aria-label="Линии графика">
        {SERIES.map(({ key, label, color, dash }) => (
          <li key={key}>
            <svg width="26" height="12" aria-hidden="true">
              <line x1="1" x2="25" y1="6" y2="6" stroke={color} strokeWidth="2.5"
                strokeDasharray={dash} strokeLinecap="round" />
            </svg>
            {label}
          </li>
        ))}
      </ul>
      <figure className="forecast-figure">
        <figcaption>{axisLabel}</figcaption>
        <div ref={container}>
          <svg className="forecast-plot" width="100%" height={height} viewBox={`0 0 ${width} ${height}`}
            role="img" aria-label={pairLabel(example) + '. Факт и два прогноза на общей шкале. Период ' + period}
            data-testid="forecast-plot">
            <g className="forecast-gridlines">
              {ticks.map((tick) => (
                <g key={tick} data-tick={tick}>
                  <line x1={left} x2={right} y1={y(tick)} y2={y(tick)} stroke="var(--line)" />
                  <text x={left - 7} y={y(tick)} textAnchor="end" dominantBaseline="middle">{number.format(tick)}</text>
                </g>
              ))}
            </g>
            <line x1={left} x2={left} y1={top} y2={bottom} stroke="var(--muted)" />
            <line x1={left} x2={right} y1={bottom} y2={bottom} stroke="var(--muted)" />
            {dates.map((date, i) => (
              <g key={date} data-date={date}>
                <line x1={x(i)} x2={x(i)} y1={bottom} y2={bottom + 4} stroke="var(--muted)" />
                <text x={x(i)} y={bottom + 18} textAnchor="middle">{shortDate(date)}</text>
              </g>
            ))}
            {SERIES.map(({ key, color, dash }) => (
              <polyline key={key} data-series={key}
                points={example.series[key].map((value, i) => x(i) + ',' + y(value)).join(' ')}
                fill="none" stroke={color} strokeDasharray={dash}
                strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
            ))}
            <text x={(left + right) / 2} y={height - 1} textAnchor="middle">
              Даты, {dates[0].slice(0, 4)}
            </text>
          </svg>
        </div>
      </figure>
    </>
  )
}

function ExactValues({ example }: { example: Example }) {
  return (
    <details className="forecast-exact">
      <summary>Точные значения</summary>
      <table className="forecast-table">
        <caption>{axisLabel} · {pairLabel(example)}</caption>
        <thead>
          <tr><th scope="col">Дата</th><th scope="col">Факт</th><th scope="col">FourWeekMean</th><th scope="col">CatBoost C2</th></tr>
        </thead>
        <tbody>
          {dates.map((date, i) => (
            <tr key={date}>
              <th scope="row"><time dateTime={date}>{shortDate(date)}</time></th>
              {SERIES.map(({ key }) => <td key={key}>{exact.format(example.series[key][i])}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  )
}

function TestMetrics() {
  return (
    <section className="card forecast-metrics" aria-labelledby="forecast-metrics">
      <h2 id="forecast-metrics">Вся тестовая выборка</h2>
      <p className="hint">{number.format(pairs)} пар · {number.format(predictionsPerMethod)} прогнозов на метод</p>
      <table className="forecast-table">
        <thead><tr><th scope="col">Метод</th><th scope="col">MAE</th><th scope="col">WAPE</th></tr></thead>
        <tbody>
          <tr>
            <th scope="row">FourWeekMean</th>
            <td>{mae.format(methods.FourWeekMean.mae)}</td>
            <td>{percent.format(methods.FourWeekMean.wape)}</td>
          </tr>
          <tr>
            <th scope="row">CatBoost C2</th>
            <td>{mae.format(methods.C2.mae)}</td>
            <td>{percent.format(methods.C2.wape)}</td>
          </tr>
        </tbody>
      </table>
      <p className="forecast-improvement">MAE C2 к FourWeekMean <strong>{percent.format(maeRelativeDifferencePercent / 100).replace('-', '−')}</strong></p>
      <p className="hint forecast-units">MAE в нормализованных единицах. Меньше означает точнее для обеих метрик.</p>
    </section>
  )
}

export function FreshRetailForecast({ pair }: { pair?: string }) {
  const example = examples.find((item) => pairId(item) === pair) ?? examples[0]
  return (
    <div className="forecast-page">
      <header className="forecast-header">
        <h1>Прогноз на реальных продажах</h1>
        <p>FreshRetailNet-50K · официальный тест {period} · прогноз на день вперёд</p>
      </header>
      <div className="forecast-layout">
        <section className="card forecast-chart" aria-labelledby="forecast-examples">
          <div className="forecast-example-heading">
            <h2 id="forecast-examples">Примеры «магазин × товар»</h2>
            <label className="picker">
              Пара «магазин × товар»
              <select value={pairId(example)} onChange={(event) => { location.hash = '#/fund/forecast/' + event.target.value }}>
                {examples.map((item) => <option key={pairId(item)} value={pairId(item)}>{pairLabel(item)}</option>)}
              </select>
            </label>
          </div>
          <p className="hint forecast-selection">Первые {examples.length} пар по ID магазина, затем товара, с данными за все семь дней и меняющимся фактом.</p>
          <ForecastPlot example={example} />
          <ExactValues example={example} />
        </section>
        <TestMetrics />
      </div>
      <section className="card forecast-protocol" aria-labelledby="forecast-protocol">
        <h2 id="forecast-protocol">Как проверяли прогноз</h2>
        <p>CatBoost C2 обучили один раз на данных с 4 апреля по 25 июня 2024 года. Среднее четырёх одноимённых дней берёт продажи в тот же день недели за предыдущие четыре недели.</p>
        <p>Оценка идёт по наблюдаемым продажам. Когда товар заканчивается, продажи могут быть ниже спроса. Это отдельный эксперимент. Кабинет магазина использует текущую модель.</p>
        <p className="hint">Источник <a href="https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K">Dingdong-Inc/FreshRetailNet-50K</a> · лицензия <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.</p>
      </section>
    </div>
  )
}
