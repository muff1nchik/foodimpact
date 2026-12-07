import { readFileSync } from 'node:fs'
import { expect, test } from '@playwright/test'

const results = new URL('../../backend/experiments/results/freshretail-official-eval/', import.meta.url)
const [header, ...lines] = readFileSync(new URL('predictions.csv', results), 'utf8').trim().split(/\r?\n/)
const columns = header.split(',')
const source = lines.map((line) => Object.fromEntries(line.split(',').map((value, i) => [columns[i], value])))
const summary = JSON.parse(readFileSync(new URL('summary.json', results), 'utf8')).test
const dates = Object.keys(summary.by_date).sort()
const fields = ['actual', 'FourWeekMean', 'C2']
const groups = new Map<string, typeof source>()
for (const row of source) {
  const pair = row.store_id + '-' + row.product_id
  const group = groups.get(pair) ?? []
  group.push(row)
  groups.set(pair, group)
}
const examples = [...groups.entries()]
  .filter(([, rows]) => rows.length === dates.length
    && dates.every((date) => rows.some((row) => row.date === date))
    && new Set(rows.map((row) => Number(row.actual))).size > 1)
  .sort(([a], [b]) => a.localeCompare(b, 'en', { numeric: true }))
  .slice(0, 5)

const parse = (text: string) => Number(text.replace(/[\s%]/g, '').replace(',', '.').replace('−', '-'))

test('официальный прогноз: точки из CSV, общие метрики, переключение и прямая ссылка', async ({ page, baseURL }, testInfo) => {
  const errors: string[] = []
  const blockedRequests: string[] = []
  const origin = new URL('/', baseURL).origin
  page.on('pageerror', (error) => errors.push(error.message))
  await page.route('**/*', (route) => {
    const url = new URL(route.request().url())
    if (url.origin === origin && !url.pathname.startsWith('/api/')) return route.continue()
    blockedRequests.push(url.href)
    return route.abort()
  })
  const nav = page.getByRole('navigation', { name: 'Раздел фонда' })
  const tab = nav.getByRole('link', { name: 'Прогноз на реальных продажах' })
  const picker = page.getByRole('combobox', { name: 'Пара «магазин × товар»' })
  const plot = page.getByTestId('forecast-plot')
  const metrics = page.getByRole('region', { name: 'Вся тестовая выборка' })
  const exactValues = page.getByText('Точные значения', { exact: true })
  const dataTable = page.getByRole('table', { name: /^Нормализованные продажи/ })

  await page.goto('/#/fund/forecast')
  await expect(tab).toHaveAttribute('aria-current', 'page')
  await expect(nav.getByRole('link', { name: 'Сравнение стратегий (симуляция)' })).toHaveAttribute('href', '#/fund/experiment')
  await expect(nav.getByRole('link', { name: 'Текущий план' })).toHaveAttribute('href', '#/fund')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Прогноз на реальных продажах')
  await expect(page.getByRole('link', { name: 'Dingdong-Inc/FreshRetailNet-50K' })).toBeVisible()
  await expect(page.getByRole('link', { name: 'CC BY 4.0' })).toBeVisible()

  const options = await picker.locator('option').evaluateAll((nodes) => nodes.map((node) => (node as HTMLOptionElement).value))
  expect(options).toEqual(examples.map(([pair]) => pair))
  await expect(picker).toHaveValue(options[0])
  const baseline = summary.overall.FourWeekMean
  await expect(metrics).toContainText(new RegExp(baseline.pairs.toLocaleString('ru-RU').replace(/\s/g, '\\s') + ' пар'))
  await expect(metrics).toContainText(new RegExp(baseline.predictions.toLocaleString('ru-RU').replace(/\s/g, '\\s') + ' прогнозов на метод'))
  for (const [name, method] of [['FourWeekMean', 'FourWeekMean'], ['CatBoost C2', 'C2']]) {
    const values = await metrics.getByRole('row', { name: new RegExp(name) }).getByRole('cell').allTextContents()
    expect(values.map(parse)).toEqual([
      Number(summary.overall[method].mae.toFixed(4)),
      Number((summary.overall[method].wape * 100).toFixed(1)),
    ])
  }
  await expect(metrics).toContainText('−15,7 %')
  expect(parse(await metrics.locator('strong').innerText())).toBe(Number(summary.mae_relative_difference_percent.toFixed(1)))
  const originalMetrics = await metrics.innerText()
  const plottedDates = plot.locator('[data-date] text')
  expect(await plottedDates.allTextContents()).toEqual(dates.map((date) => date.slice(8) + '.' + date.slice(5, 7)))
  expect(await plot.locator('polyline').evaluateAll((nodes) => nodes.map((node) => node.getAttribute('stroke-dasharray')))).toEqual([null, '8 5', '2 4'])

  await expect(plot).toBeVisible()
  await page.screenshot({ path: `screenshots/${testInfo.project.name}-35-forecast.png`, fullPage: true })
  if (testInfo.project.name === 'mobile') {
    expect(await page.evaluate(() => window.innerWidth)).toBe(360)
    await exactValues.tap()
  } else {
    await exactValues.focus()
    await page.keyboard.press('Enter')
  }
  await expect(dataTable).toBeVisible()

  for (const [pair, rows] of examples) {
    await picker.selectOption(pair)
    await expect(page).toHaveURL(new RegExp(`#/fund/forecast/${pair}$`))
    const [storeId, productId] = pair.split('-')
    await expect(plot).toHaveAccessibleName(new RegExp(`Магазин ${storeId} × товар ${productId}`))
    const tableRows = await dataTable.locator('tbody tr').all()
    expect(tableRows).toHaveLength(7)
    const geometry = await plot.evaluate((svg) => {
      const ticks = svg.querySelectorAll('[data-tick]')
      const plotLines = svg.querySelectorAll<SVGPolylineElement>('[data-series]')
      return {
        scale: Number(ticks[ticks.length - 1].getAttribute('data-tick')),
        top: Number(ticks[ticks.length - 1].querySelector('line')?.getAttribute('y1')),
        baseline: Number(ticks[0].querySelector('line')?.getAttribute('y1')),
        x: [...svg.querySelectorAll('[data-date] line')].map((node) => Number(node.getAttribute('x1'))),
        marks: [...plotLines].map((line) => Array.from(line.points, (point) => [point.x, point.y])),
      }
    })
    for (const [i, date] of dates.entries()) {
      const row = rows.find((entry) => entry.date === date)!
      await expect(tableRows[i].locator('time')).toHaveAttribute('datetime', date)
      const expected = fields.map((field) => Number(row[field]))
      expect((await tableRows[i].getByRole('cell').allTextContents()).map(parse)).toEqual(expected)
      for (const [j, value] of expected.entries()) {
        expect(geometry.marks[j][i][0]).toBeCloseTo(geometry.x[i], 3)
        expect(geometry.marks[j][i][1]).toBeCloseTo(geometry.baseline - value / geometry.scale * (geometry.baseline - geometry.top), 3)
      }
    }
    await expect(metrics).toHaveText(originalMetrics, { useInnerText: true })
    expect(await dataTable.evaluate((table) => table.getBoundingClientRect().right)).toBeLessThanOrEqual(await page.evaluate(() => window.innerWidth))
  }

  await page.goto(`/#/fund/forecast/${options[1]}`)
  await page.reload()
  await expect(picker).toHaveValue(options[1])
  await expect(metrics).toHaveText(originalMetrics, { useInnerText: true })
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(await page.evaluate(() => document.documentElement.clientWidth))
  expect(await plottedDates.evaluateAll((labels) => {
    const boxes = labels.map((node) => node.getBoundingClientRect())
    return boxes.every((box, i) => box.left >= 0 && box.right <= window.innerWidth && (i === 0 || box.left > boxes[i - 1].right))
  })).toBe(true)
  expect(blockedRequests).toEqual([])
  expect(errors).toEqual([])
})
