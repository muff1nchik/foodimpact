/** Потеря ответа при утверждении плана: сервер сохранил план, браузер ответа не получил.
 *  Запускается через scripts/e2e.sh на изолированном стенде. */
import { execFileSync } from 'node:child_process'
import { expect, test, type APIRequestContext } from '@playwright/test'
import { expectFamilyProduct } from './family-checks'

const project = process.env.E2E_COMPOSE_PROJECT
const FUND = { 'X-Demo-Token': 'demo-fund' }
const STORE = { 'X-Demo-Token': 'demo-store-1' }
const CONFIRMED = { 'B-MILK': 5, 'B-BREAD': 4, 'B-CHICKEN': 3, 'B-MILK-EXPIRING': 12, 'B-BREAD-UNKNOWN': 8 }

test.beforeEach(async ({ page }) => {
  if (!project?.endsWith('-e2e')) throw new Error('Запускайте тест через scripts/e2e.sh')
  execFileSync('docker', ['compose', '-p', project, '-f', '../compose.yaml', 'exec', '-T', 'api', 'python', '-m', 'app.seed', '--reset'])
  await page.clock.setFixedTime(new Date('2031-07-01T12:00:00Z'))
})

async function state(request: APIRequestContext) {
  const budget = await (await request.get('/api/fund/budget', { headers: FUND })).json()
  const batches = await (await request.get('/api/store/batches', { headers: STORE })).json()
  const stock = Object.fromEntries(batches.map((b: { id: string; on_hand_packs: number; available_packs: number }) =>
    [b.id, [b.on_hand_packs, b.available_packs]]))
  return { spent: budget.spent_kopecks as number, stock: stock as Record<string, [number, number]> }
}

test('ответ на утверждение потерян после сохранения: план утверждён один раз', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  for (const [id, packs] of Object.entries(CONFIRMED)) {
    const r = await page.request.post(`/api/store/batches/${id}/confirm`, { headers: STORE, data: { packs, condition_checked: true } })
    expect(r.ok()).toBe(true)
  }

  await page.goto('/#/fund')
  await page.getByRole('button', { name: 'Рассчитать план' }).click()
  await expect(page.getByTestId('plan-status')).toHaveText('Черновик — не утверждён')
  const [plan] = await (await page.request.get('/api/fund/plans', { headers: FUND })).json()
  const before = await state(page.request)

  // Запрос доходит до сервера и успешно сохраняется; браузер вместо ответа получает обрыв соединения.
  let saved: { status: number; body: { already_approved: boolean } } | null = null
  await page.route('**/api/fund/plans/*/approve', async (route) => {
    const response = await route.fetch()
    saved = { status: response.status(), body: await response.json() }
    await route.abort('connectionreset')
  }, { times: 1 })
  await page.getByRole('button', { name: 'Утвердить план' }).click()
  await expect.poll(() => saved).not.toBeNull()
  expect(saved!.status).toBe(200)
  expect(saved!.body.already_approved).toBe(false)

  // Сразу после сбоя: состояние перечитано с сервера, ложного сообщения о неудаче нет.
  await expect(page.getByTestId('plan-status')).toHaveText('Утверждён')
  await expect(page.getByTestId('approve-notice')).toContainText('ответ сервера не дошёл')
  await expect(page.getByTestId('approve-notice')).toContainText('план утверждён')
  await expect(page.getByRole('alert')).toHaveCount(0)
  await expect(page.getByTestId('budget-spent')).toHaveText('896,00 ₽')
  await expect(page.getByRole('button', { name: 'Утвердить план' })).toHaveCount(0)
  await page.screenshot({ path: `screenshots/${test.info().project.name}-10-fund-lost-response.png`, fullPage: true })

  // Списано ровно один раз: бюджет на сумму закупок, остатки — на строки партий.
  const after = await state(page.request)
  expect(after.spent - before.spent).toBe(plan.purchase_total_kopecks)
  const taken: Record<string, number> = {}
  for (const l of plan.lines) if (l.source === 'batch') taken[l.batch_id] = (taken[l.batch_id] ?? 0) + l.packs
  expect(Object.keys(taken).length).toBeGreaterThan(0)
  for (const [id, [onHand, available]] of Object.entries(before.stock)) {
    expect(after.stock[id], id).toEqual([onHand - (taken[id] ?? 0), available - (taken[id] ?? 0)])
  }

  // После обновления страницы фонд видит утверждённый план.
  await page.reload()
  await expect(page.getByTestId('plan-status')).toHaveText('Утверждён')
  await expect(page.getByTestId('budget-spent')).toHaveText('896,00 ₽')
  await expect(page.getByTestId('approve-notice')).toHaveCount(0)

  // Повторное утверждение ничего не меняет.
  const again = await page.request.post(`/api/fund/plans/${plan.id}/approve`, { headers: FUND })
  expect(again.ok()).toBe(true)
  expect((await again.json()).already_approved).toBe(true)
  expect(await state(page.request)).toEqual(after)

  // Семья видит утверждённый набор.
  await page.getByRole('navigation', { name: 'Роль' }).getByRole('link', { name: 'Семья' }).click()
  await expectFamilyProduct(page, 'milk', 'batch', 4)
  await expect(page.getByTestId('family-items')).toContainText(`План №${plan.id}`)
  expect(errors).toEqual([])
})

test('связь пропала и при проверке: сотрудник не видит ложного «утверждён» и может повторить', async ({ page }) => {
  for (const [id, packs] of Object.entries(CONFIRMED)) {
    await page.request.post(`/api/store/batches/${id}/confirm`, { headers: STORE, data: { packs, condition_checked: true } })
  }
  await page.goto('/#/fund')
  await page.getByRole('button', { name: 'Рассчитать план' }).click()
  await expect(page.getByTestId('plan-status')).toHaveText('Черновик — не утверждён')
  const before = await state(page.request)

  // Сервер сохраняет план, после этого браузер теряет связь полностью.
  await page.route('**/api/**', async (route) => {
    if (route.request().url().includes('/approve')) await route.fetch()
    await route.abort('connectionreset')
  })
  await page.getByRole('button', { name: 'Утвердить план' }).click()
  await expect(page.getByRole('alert')).toContainText('неизвестно, утверждён ли план')
  await expect(page.getByTestId('plan-status')).not.toHaveText('Утверждён')

  // Связь вернулась: обновление показывает утверждённый план, повтор ничего не списывает.
  await page.unroute('**/api/**')
  await page.reload()
  await expect(page.getByTestId('plan-status')).toHaveText('Утверждён')
  const after = await state(page.request)
  expect(after.spent - before.spent).toBe(89_600)
  const [plan] = await (await page.request.get('/api/fund/plans', { headers: FUND })).json()
  await page.request.post(`/api/fund/plans/${plan.id}/approve`, { headers: FUND })
  expect(await state(page.request)).toEqual(after)
})
