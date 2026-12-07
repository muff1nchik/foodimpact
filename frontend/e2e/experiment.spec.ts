/** Экран сравнения: значения сверяются с сохранённой сводкой, из которой собран образ. */
import { readFileSync } from 'node:fs'
import { expect, test, type Page } from '@playwright/test'

const results = '../backend/experiments/results/block2-pass1'
const summary = JSON.parse(readFileSync(`${results}/summary.json`, 'utf-8')).allocation
const SCENARIOS = ['normal', 'low_budget', 'zero_budget', 'perishable_surplus', 'more_households']
const BUDGETS = ['2 400,00 ₽', '720,00 ₽', '0,00 ₽', '2 400,00 ₽', '2 400,00 ₽']

const plain = (s: string) => s.replace(/\s/g, ' ')
const percent = (v: number) => `${(v * 100).toFixed(1).replace('.', ',')} %`
const rubles = (kopecks: number) => {
  const k = Math.round(kopecks)
  return plain(`${Math.floor(k / 100).toLocaleString('ru-RU')},${String(k % 100).padStart(2, '0')} ₽`)
}

async function noHorizontalScroll(page: Page) {
  expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBeLessThanOrEqual(0)
}

test('пять сценариев и четыре стратегии совпадают со сводкой', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  await page.goto('/#/fund')
  await expect(page.getByTestId('experiment')).toHaveCount(0)
  await page.getByRole('link', { name: 'Сравнение стратегий (симуляция)' }).click()
  const section = page.getByTestId('experiment')
  await expect(section).toContainText('результаты синтетических прогонов по 30 seed')
  // Экран отделён от рабочего плана: бюджета и кнопок утверждения здесь нет.
  await expect(page.getByTestId('budget-total')).toHaveCount(0)
  await expect(page.getByRole('button', { name: /план/ })).toHaveCount(0)
  const picker = page.getByLabel('Сценарий')
  await expect(picker.locator('option')).toHaveCount(5)
  await expect(picker).toHaveValue('normal')
  expect(await picker.locator('option').evaluateAll((o) => o.map((x) => (x as HTMLOptionElement).value))).toEqual(SCENARIOS)

  for (const [index, scenario] of SCENARIOS.entries()) {
    await picker.selectOption(scenario)
    await expect(page).toHaveURL(new RegExp(`#/fund/experiment/${scenario}$`))
    expect(plain(await page.getByTestId('scenario-budget').innerText())).toContain(BUDGETS[index])
    const rows = summary.table.filter((r: { scenario: string }) => r.scenario === scenario)
    expect(rows).toHaveLength(4)
    for (const row of rows) {
      const card = page.getByTestId(`strategy-${row.strategy}`)
      await expect(card.getByTestId('coverage-mean')).toHaveText(percent(row.coverage_mean.mean))
      await expect(card.getByTestId('coverage-min')).toHaveText(percent(row.coverage_min.mean))
      expect(plain(await card.getByTestId('spent').innerText())).toBe(rubles(row.spent_kopecks.mean))
      await expect(card.getByTestId('violations')).toHaveText(String(Math.round(row.violations.mean * row.runs)))
      await expect(card.getByTestId('runs')).toHaveText('30')
    }
    await noHorizontalScroll(page)
  }

  // Контрольные значения из отчёта первого прохода.
  await picker.selectOption('normal')
  await expect(page.getByTestId('strategy-current').getByTestId('coverage-mean')).toHaveText('75,6 %')
  await expect(page.getByTestId('strategy-current').getByTestId('coverage-min')).toHaveText('53,1 %')
  await expect(page.getByTestId('tradeoff')).toContainText('среднее покрытие −7,2 п.п.')
  await expect(page.getByTestId('tradeoff')).toContainText('семьи +19,7 п.п.')
  await expect(page.getByTestId('tradeoff')).not.toContainText('..')
  await picker.selectOption('low_budget')
  await page.reload()
  await expect(picker).toHaveValue('low_budget')
  await page.screenshot({ path: `screenshots/${test.info().project.name}-9-experiment.png`, fullPage: true })
  expect(errors).toEqual([])
})

test('без сохранённых результатов показано объяснение, а план доступен', async ({ page }) => {
  await page.route('**/api/fund/experiment', (r) => r.fulfill({ status: 404, json: { error: 'experiment_unavailable', details: [] } }))
  await page.goto('/#/fund/experiment')
  await expect(page.getByRole('alert')).toContainText('Сохранённых результатов эксперимента нет')
  await expect(page.locator('[data-testid^="strategy-"]')).toHaveCount(0)
  await noHorizontalScroll(page)
  await page.getByRole('link', { name: 'Текущий план' }).click()
  await expect(page.getByTestId('budget-total')).toBeVisible()
})
