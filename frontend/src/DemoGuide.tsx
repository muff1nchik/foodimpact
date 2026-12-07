import { useEffect } from 'react'

export const DEMO_GUIDE = '#/about/demo'

const STEPS = [
  {
    id: 1,
    title: 'Подтвердите партии',
    action: <>
      В магазине 1 укажите 5 уп. молока (<code>B-MILK</code>), 4 уп. хлеба (<code>B-BREAD</code>) и 3 уп. курицы (<code>B-CHICKEN</code>).
      {' '}В магазине 2 укажите 8 уп. гречки (<code>B-OTHER-BUCKWHEAT</code>).
      {' '}Для каждой партии отметьте «Пригодность партии проверена» и нажмите «Подтвердить партию».
    </>,
    result: 'У каждой из четырёх партий появится статус «Подтверждена» и выбранное количество.',
    links: [
      { text: 'Демо-магазин 1', path: '#/store/store-1' },
      { text: 'Демо-магазин 2', path: '#/store/store-2' },
    ],
  },
  {
    id: 2,
    title: 'Рассчитайте черновик',
    action: 'В кабинете фонда нажмите «Рассчитать план».',
    result: 'В черновике 18 уп. из магазинов и 860 ₽ запланированных закупок.',
    links: [{ text: 'К расчёту плана', path: '#/fund' }],
  },
  {
    id: 3,
    title: 'Отзовите молоко',
    action: <>
      У партии молока <code>B-MILK</code> в магазине 1 нажмите «Отозвать подтверждение». Затем в фонде нажмите «Утвердить план».
    </>,
    result: 'Фонд сообщает «План устарел и не утверждён». Бюджет и складские остатки сохраняются, потрачено 0 ₽.',
    links: [
      { text: 'В магазин 1 для отзыва', path: '#/store/store-1' },
      { text: 'К черновику фонда', path: '#/fund' },
    ],
  },
  {
    id: 4,
    title: 'Пересчитайте и утвердите',
    action: 'Нажмите «Пересчитать план», затем «Сравнить планы». После сравнения вернитесь к кнопкам фонда и нажмите «Утвердить план».',
    result: 'Из магазинов 14 уп., закупки — 890 ₽. Дефицит пункта А вырос с 1 до 4 уп. После утверждения набор доступен семье.',
    links: [{ text: 'К пересчёту плана', path: '#/fund' }],
  },
  {
    id: 5,
    title: 'Посмотрите набор семьи',
    action: 'Откройте кабинет демо-семьи 1 и посмотрите набор.',
    result: 'Семья видит 8 уп., пункт выдачи А и время передачи по плану.',
    links: [{ text: 'Демо-семья 1', path: '#/family/hh-1' }],
  },
] as const

export function DemoGuide({ step }: { step?: string }) {
  useEffect(() => {
    const target = STEPS.some(({ id }) => String(id) === step)
      ? document.getElementById('demo-step-' + step)
      : document.getElementById('demo-guide-title')
    target?.focus({ preventScroll: true })
    if (step) target?.scrollIntoView({ block: 'start' })
  }, [step])

  return (
    <div className="demo-guide">
      <h1 id="demo-guide-title" tabIndex={-1}>Пройти демо</h1>
      <p className="demo-guide-intro">
        От подтверждения партий до набора семьи за пять шагов. Контрольные цифры ниже относятся к свежему демостенду с синтетическими данными, где ещё нет планов и подтверждённых партий.
      </p>
      <ol className="demo-guide-steps">
        {STEPS.map(({ id, title, action, result, links }) => (
          <li key={id} className="card">
            <h2 id={`demo-step-${id}`} tabIndex={-1}>{title}</h2>
            <p>{action}</p>
            <p className="demo-guide-result"><strong>Ожидаемый результат.</strong> {result}</p>
            <div className="demo-guide-links">
              {links.map(({ text, path }) => (
                <a key={path} className="about-action" href={`${path}?demo=${id}`}>{text}</a>
              ))}
            </div>
          </li>
        ))}
      </ol>
      <section className="card demo-guide-more" aria-labelledby="demo-guide-more">
        <h2 id="demo-guide-more">После демо</h2>
        <div className="demo-guide-links">
          <a className="about-action" href="#/fund/route?demo=5">Сравнение рейсов</a>
          <a className="about-action" href="#/fund/forecast?demo=5">Прогноз на реальных продажах</a>
        </div>
      </section>
    </div>
  )
}
