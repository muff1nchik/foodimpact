import { useState } from 'react'
import hero from './assets/hero.webp'
import { DEMO_GUIDE } from './DemoGuide'
import { ScreenIcon } from './ScreenIcon'

const STEPS = [
  {
    id: 'store', label: 'Магазин', title: 'Магазин подтверждает партию',
    description: 'Прогноз продаж подсказывает, сколько упаковок может остаться. Сотрудник проверяет пригодность продуктов и подтверждает количество к передаче.',
  },
  {
    id: 'fund', label: 'Фонд', title: 'Фонд распределяет продукты',
    description: 'Фонд рассчитывает наборы для семей, назначает продукты пунктам выдачи и планирует закупки в пределах бюджета.',
  },
  {
    id: 'family', label: 'Семья', title: 'Семья узнаёт, что получит',
    description: 'После утверждения семья видит свой набор, пункт выдачи, время передачи и продукты, которых пока не хватает.',
  },
] as const

// Иллюстрация из утверждённого демосценария. Эти значения не читаются из плана фонда.
const EXAMPLE = {
  storePacks: 14, purchasePacks: 8, families: 4,
  deficits: [{ point: 'Пункт А', before: 1, after: 4 }, { point: 'Пункт Б', before: 3, after: 3 }],
  rides: { separateKm: 60, combinedKm: 18 },
}

export function About() {
  const [stepIndex, setStepIndex] = useState(0)
  const [period, setPeriod] = useState<'before' | 'after'>('after')
  const step = STEPS[stepIndex]
  const ceiling = Math.max(...EXAMPLE.deficits.flatMap(({ before, after }) => [before, after]))
  return (
    <div className="about">
      <section className="about-hero" aria-labelledby="about-title">
        <div className="about-hero-copy">
          <h1 id="about-title">Как продукты из магазинов доходят до семей</h1>
          <p>FoodImpact AI помогает фонду распределять продукты по пунктам выдачи, планировать закупки и сообщать семьям, что они получат.</p>
          <div className="about-hero-actions">
            <a className="about-action primary" href={DEMO_GUIDE}>Пройти демо</a>
            <a className="about-action" href="#/fund">Открыть кабинет фонда</a>
          </div>
        </div>
        <div className="about-hero-media">
          <img src={hero} alt="" width={1200} height={800} fetchPriority="high" />
          <div className="about-example">
            <h2>Помощь в демосценарии</h2>
            <div className="about-equation">
              <span><b>{EXAMPLE.storePacks}</b> из магазинов</span>
              <strong aria-hidden="true">+</strong>
              <span><b>{EXAMPLE.purchasePacks}</b> закупит фонд</span>
            </div>
            <p><b>{EXAMPLE.storePacks + EXAMPLE.purchasePacks} упаковки</b> для {EXAMPLE.families} семей</p>
          </div>
        </div>
      </section>

      <section className="about-block" aria-labelledby="about-process">
        <h2 id="about-process">Как работает</h2>
        <div className="about-flow card">
          <div className="about-flow-options" role="group" aria-label="Этапы передачи продуктов">
            {STEPS.map(({ id, label }, index) => (
              <button type="button" key={id} aria-pressed={stepIndex === index} onClick={() => setStepIndex(index)}>
                <ScreenIcon name={id} />{label}
              </button>
            ))}
          </div>
          <div className="about-flow-progress" aria-hidden="true">
            <span style={{ transform: `translateX(${stepIndex * 100}%)` }} />
          </div>
          <div className="about-step" aria-live="polite">
            <h3>{step.title}</h3>
            <p>{step.description}</p>
          </div>
        </div>
      </section>

      <section className="about-block" aria-labelledby="about-impact">
        <h2 id="about-impact">Чему помогает</h2>
        <p className="hint about-demo-note">Примеры из демосценария с фиксированными числами.</p>
        <div className="about-impact-grid">
          <section className="card about-impact-card" aria-labelledby="about-deficit">
            <h3 id="about-deficit">Увидеть, где не хватает продуктов</h3>
            <div className="segments" role="group" aria-label="Дефицит в демосценарии">
              <button type="button" aria-pressed={period === 'before'} onClick={() => setPeriod('before')}>До пересчёта</button>
              <button type="button" aria-pressed={period === 'after'} onClick={() => setPeriod('after')}>После пересчёта</button>
            </div>
            <ul className="about-deficit-rows" aria-live="polite">
              {EXAMPLE.deficits.map((entry) => (
                <li key={entry.point}>
                  <span>{entry.point}</span>
                  <span className="about-deficit-track" aria-hidden="true"><i style={{ width: `${100 * entry[period] / ceiling}%` }} /></span>
                  <b>{entry[period]} уп.</b>
                </li>
              ))}
            </ul>
            <small>Шкала от 0 до {ceiling} упаковок</small>
          </section>
          <section className="card about-impact-card about-ride" aria-labelledby="about-route">
            <h3 id="about-route">Проверить, можно ли объединить рейсы</h3>
            <p className="about-ride-distance">{EXAMPLE.rides.separateKm} → {EXAMPLE.rides.combinedKm} км</p>
            <p>В демосценарии объединённый рейс перевозит те же {EXAMPLE.storePacks} упаковок. При конфликте окон остаются отдельные рейсы.</p>
            <a className="about-action" href="#/fund/route">Сравнить рейсы в кабинете фонда</a>
          </section>
        </div>
      </section>
    </div>
  )
}
