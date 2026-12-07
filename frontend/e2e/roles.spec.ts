/** Путь трёх ролей в браузере. Запускается через scripts/e2e.sh на изолированном стенде. */
import { execFileSync } from 'node:child_process'
import { expect, test, type Page } from '@playwright/test'
import { expectFamilyProduct, expectFamilySetMatchesApi } from './family-checks'
import type { Batch } from '../src/api'

const project = process.env.E2E_COMPOSE_PROJECT

test.beforeEach(async ({ page }) => {
  // Сброс базы разрешён только изолированному тестовому проекту.
  if (!project?.endsWith('-e2e')) throw new Error('Запускайте тест через scripts/e2e.sh')
  execFileSync('docker', ['compose', '-p', project, '-f', '../compose.yaml', 'exec', '-T', 'api', 'python', '-m', 'app.seed', '--reset'])
  // Часы браузера намеренно далеки от демо-часов API.
  await page.clock.setFixedTime(new Date('2031-07-01T12:00:00Z'))
})

async function noHorizontalScroll(page: Page) {
  const extra = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(extra, `горизонтальная прокрутка на ${page.url()}`).toBeLessThanOrEqual(0)
}

async function snapshot(page: Page, name: string) {
  await noHorizontalScroll(page)
  await page.screenshot({ path: `screenshots/${test.info().project.name}-${name}.png`, fullPage: true })
}

async function confirmBatch(page: Page, id: string, packs: number) {
  const card = page.getByTestId(`batch-${id}`)
  await expect(card.getByRole('button', { name: 'Подтвердить партию' })).toBeDisabled()
  await card.getByLabel('Упаковок к передаче').fill(String(packs))
  await card.getByLabel('Пригодность партии проверена').check()
  await card.getByRole('button', { name: 'Подтвердить партию' }).click()
  await expect(card.getByText('Подтверждена', { exact: true })).toBeVisible()
  await expect(card.getByTestId('available')).toHaveText(`${packs} уп.`)
}

const role = (page: Page, name: string) => page.getByRole('navigation', { name: 'Роль' }).getByRole('link', { name }).click()

test('магазин → фонд → семья с сохранением после обновления', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))

  await page.goto('/#/family/hh-1')
  await expect(page.getByText('Утверждённого набора пока нет.')).toBeVisible()
  await snapshot(page, '1-family-before')

  await role(page, 'Магазин')
  await confirmBatch(page, 'B-MILK', 5)
  await confirmBatch(page, 'B-BREAD', 4)
  await confirmBatch(page, 'B-CHICKEN', 3)
  await confirmBatch(page, 'B-MILK-EXPIRING', 12)
  await confirmBatch(page, 'B-BREAD-UNKNOWN', 8)
  await page.reload()
  await expect(page.getByTestId('batch-B-MILK').getByTestId('available')).toHaveText('5 уп.')
  await snapshot(page, '2-store')

  await role(page, 'Фонд')
  await expect(page.getByTestId('budget-total')).toHaveText('900,00 ₽')
  const request = page.waitForRequest((r) => r.url().endsWith('/api/fund/plans') && r.method() === 'POST')
  await page.getByRole('button', { name: 'Рассчитать план' }).click()
  // Демо-часы API + сутки, несмотря на 2031 год в браузере.
  const { demo_now } = await (await page.request.get('/api/health')).json()
  expect((await request).postDataJSON().handover_at).toBe(new Date(Date.parse(demo_now) + 86_400_000).toISOString())
  await expect(page.getByTestId('plan-status')).toHaveText('Черновик — не утверждён')
  await expect(page.getByTestId('budget-spent')).toHaveText('0,00 ₽')
  await expect(page.getByTestId('excluded-batches')).toContainText('срок истекает к моменту передачи')
  await expect(page.getByTestId('excluded-batches')).toContainText('состав по аллергенам неизвестен')
  await expect(page.getByTestId('excluded-batches')).toContainText('магазин не подтвердил партию')
  await snapshot(page, '3-fund-draft')

  // Магазин отзывает партию, пока фонд смотрит на старый черновик.
  const store = await page.context().newPage()
  await store.goto('/#/store')
  await store.getByTestId('batch-B-MILK').getByRole('button', { name: 'Отозвать подтверждение' }).click()
  await expect(store.getByTestId('batch-B-MILK').getByText('Не подтверждена')).toBeVisible()
  await page.getByRole('button', { name: 'Утвердить план' }).click()
  await expect(page.getByRole('alert')).toContainText('План устарел и не утверждён')
  await expect(page.getByRole('alert')).toContainText('магазин не подтвердил партию')
  await expect(page.getByTestId('plan-status')).toHaveText('Устарел')
  await expect(page.getByRole('button', { name: 'Утвердить план' })).toBeDisabled()
  await expect(page.getByTestId('budget-spent')).toHaveText('0,00 ₽')
  await snapshot(page, '4-fund-stale')

  await confirmBatch(store, 'B-MILK', 5)
  await store.close()
  await page.getByRole('button', { name: 'Пересчитать план' }).click()
  await expect(page.getByTestId('plan-status')).toHaveText('Черновик — не утверждён')
  await page.getByRole('button', { name: 'Утвердить план' }).click()
  await expect(page.getByTestId('plan-status')).toHaveText('Утверждён')
  await expect(page.getByTestId('budget-spent')).toHaveText('896,00 ₽')
  await expect(page.getByTestId('budget-remaining')).toHaveText('4,00 ₽')
  await page.reload()
  await expect(page.getByTestId('plan-status')).toHaveText('Утверждён')
  await expect(page.getByTestId('budget-spent')).toHaveText('896,00 ₽')
  await expect(page.getByRole('button', { name: 'Утвердить план' })).toHaveCount(0)
  await snapshot(page, '5-fund-approved')

  await role(page, 'Семья')
  await expectFamilyProduct(page, 'milk', 'batch', 4)
  const grain = page.getByTestId('need-grain')
  await expect(grain).toContainText('Не хватает 2 уп.')
  const grainWasOpen = (await grain.getAttribute('open')) !== null
  if (!grainWasOpen) await grain.locator('summary').click()
  await expect(grain).toContainText('не хватает бюджета на закупку')
  const offer = grain.getByRole('listitem').filter({ hasText: 'Гречка 800 г' })
  await expect(offer.getByText('89,00 ₽')).toBeVisible()
  await expect(grain.getByText(/В утверждённых наборах/)).toBeVisible()
  const excluded = page.getByTestId('family-exclusions')
  await excluded.locator('summary').click()
  await expect(excluded.getByText(/срок истекает к моменту передачи/)).toBeVisible()
  await expect(excluded.getByText(/состав по аллергенам неизвестен/)).toBeVisible()
  await excluded.locator('summary').click()
  if (!grainWasOpen) await grain.locator('summary').click()
  await expectFamilySetMatchesApi(page, 'demo-hh-1')
  const before = await page.getByRole('main').innerText()
  await page.reload()
  await expectFamilyProduct(page, 'milk', 'batch', 4)
  expect(await page.getByRole('main').innerText()).toBe(before)
  await snapshot(page, '6-family-after')

  await page.getByLabel('Семья').selectOption('hh-4')
  await expect(page.getByTestId('need-bread')).toContainText('нет подходящего безопасного товара')
  await expect(page.getByTestId('need-bread')).toContainText('Безопасных вариантов в каталоге нет.')
  await snapshot(page, '7-family-4')
  expect(errors).toEqual([])
})

test('семья видит один и тот же товар раздельно по утверждённым планам и датам', async ({ page }) => {
  const fund = { 'X-Demo-Token': 'demo-fund' }
  const store = { 'X-Demo-Token': 'demo-store-1' }
  const batch = '/api/store/batches/B-MILK'
  const { demo_now } = await (await page.request.get('/api/health')).json()
  expect((await page.request.put('/api/fund/budget', { headers: fund, data: { total_kopecks: 0 } })).ok()).toBe(true)
  // Два разных плана намеренно назначаются на одну дату. Ещё один — на более раннюю.
  const dates = [48, 24, 48].map((hours) => new Date(Date.parse(demo_now) + hours * 3_600_000).toISOString())
  const ids: number[] = []
  for (const handover_at of dates) {
    if (ids.length) expect((await page.request.post(`${batch}/withdraw`, { headers: store })).ok()).toBe(true)
    expect((await page.request.post(`${batch}/confirm`, { headers: store, data: { packs: 1, condition_checked: true } })).ok()).toBe(true)
    const response = await page.request.post('/api/fund/plans', { headers: fund, data: { handover_at } })
    expect(response.status()).toBe(201)
    const { id } = await response.json()
    ids.push(id)
    expect((await page.request.post(`/api/fund/plans/${id}/approve`, { headers: fund })).ok()).toBe(true)
  }
  await page.goto('/#/family/hh-1')
  await expect(page.getByTestId('family-status')).toHaveText('Наборы утверждены')
  const groups = page.getByTestId('family-handover')
  await expect(groups).toHaveCount(3)
  for (const [index, original] of [1, 0, 2].entries()) {
    const group = groups.nth(index)
    await expect(group).toHaveAttribute('data-plan', String(ids[original]))
    expect(Date.parse((await group.locator('time').getAttribute('datetime'))!)).toBe(Date.parse(dates[original]))
    await expectFamilyProduct(group, 'milk', 'batch', 1)
  }
  const data = await expectFamilySetMatchesApi(page, 'demo-hh-1')
  expect(data.items).toHaveLength(3)
  await noHorizontalScroll(page)
})

test('партия со сроком сегодня: излишек неизвестен, количество вводится вручную', async ({ page }) => {
  sql(`INSERT INTO batches (id, store_id, sku_id, on_hand_packs, available_packs, expires_at, status, allergens)
       VALUES ('B-EXPIRED', 'store-1', 'milk', 6, 0, '2020-01-01T09:00:00+03:00', 'unconfirmed', '["milk"]')`)
  await page.goto('/#/store')
  const card = page.getByTestId('batch-B-MILK-EXPIRING')
  await expect(card.getByTestId('surplus')).toContainText('остаток спроса до конца дня неизвестен')
  await expect(card.getByTestId('surplus-value')).toHaveText('Нет оценки')
  await expect(card).not.toContainText('потенциальный излишек')
  await expect(card.getByLabel('Упаковок к передаче')).toHaveValue('')
  await card.getByLabel('Пригодность партии проверена').check()
  await expect(card.getByRole('button', { name: 'Подтвердить партию' })).toBeDisabled()
  await card.getByLabel('Упаковок к передаче').fill('2')
  await expect(card.getByRole('button', { name: 'Подтвердить партию' })).toBeEnabled()
  // У партии с более поздним сроком подсказка прогноза остаётся.
  await expect(page.getByTestId('batch-B-MILK').getByLabel('Упаковок к передаче')).not.toHaveValue('')
  await card.getByRole('button', { name: 'Подтвердить партию' }).click()
  await expect(card.getByTestId('available')).toHaveText('2 уп.')
  const expired = page.getByTestId('batch-B-EXPIRED')
  await expect(expired.getByText('Срок истёк', { exact: true })).toBeVisible()
  await expect(expired.getByTestId('on-hand')).toHaveText('6 уп.')
  await expect(expired.getByRole('button', { name: 'Подтвердить партию' })).toHaveCount(0)
  await expect(expired.getByLabel('Пригодность партии проверена')).toHaveCount(0)
  await snapshot(page, '8-store-expires-today')
})

/** SQL только в изолированной базе тестового проекта: партия товара, по которому у магазина нет продаж. */
function sql(statement: string) {
  if (!project?.endsWith('-e2e')) throw new Error('Запускайте тест через scripts/e2e.sh')
  execFileSync('docker', ['compose', '-p', project, '-f', '../compose.yaml', 'exec', '-T', 'db',
    'psql', '-v', 'ON_ERROR_STOP=1', '-U', 'foodimpact', '-d', 'foodimpact', '-c', statement])
}

test('ввод упаковок: ноль, неверный ввод, склад и остаток по прогнозу', async ({ page }) => {
  // Продажи 2 уп. в день, срок через двое суток, на складе 12. Прогноз оставляет 8 уп.
  sql(`INSERT INTO batches (id, store_id, sku_id, on_hand_packs, available_packs, expires_at, status, allergens)
       VALUES ('B-OAT-FORECAST', 'store-1', 'oat-drink', 12, 0, '2026-12-07T09:00:00+03:00', 'unconfirmed', '[]');
       INSERT INTO sales (store_id, sku_id, day, packs)
       SELECT 'store-1', 'oat-drink', DATE '2026-12-05' - days, 2 FROM generate_series(1, 28) AS days`)
  const writes: string[] = []
  page.on('request', (request) => {
    if (request.method() === 'POST' && new URL(request.url()).pathname.endsWith('/confirm')) writes.push(request.url())
  })
  await page.goto('/#/store')
  const card = page.getByTestId('batch-B-OAT-FORECAST')
  await expect(card.getByTestId('surplus-value')).toHaveText('8 уп.')
  const amount = card.getByLabel('Упаковок к передаче')
  const checked = card.getByLabel('Пригодность партии проверена')
  const button = card.getByRole('button', { name: 'Подтвердить партию' })
  await checked.check()
  for (const value of ['0', '−2', '-2', '1,5', '1.5', 'abc', '13']) {
    await amount.fill(value)
    const message = value === '0' ? 'Эта партия не будет передана'
      : value === '13' ? 'На складе 12 уп. Укажите количество до 12'
        : 'Введите целое число упаковок от 0 до 12'
    await expect(amount).toHaveAccessibleDescription(message)
    await expect(button).toBeDisabled()
    await amount.press('Enter')
  }
  expect(writes).toEqual([])
  await expect(card.getByTestId('available')).toHaveText('0 уп.')
  await amount.fill('4')
  await expect(amount).toHaveAccessibleDescription('По прогнозу можно добавить ещё 4 уп.')
  await checked.uncheck()
  await expect(button).toBeDisabled()
  await checked.check()
  await button.click()
  await expect(card.getByTestId('available')).toHaveText('4 уп.')
  expect(writes).toHaveLength(1)
  await card.getByRole('button', { name: 'Отозвать подтверждение' }).click()
  await expect(checked).not.toBeChecked()
  await noHorizontalScroll(page)
})

test('товар без истории продаж: количество не подставляется, вводится вручную', async ({ page }) => {
  // 12 уп., срок через двое суток от демо-часов API (2026-12-05 09:00 +03:00), продаж овсяного напитка нет.
  sql(`INSERT INTO batches (id, store_id, sku_id, on_hand_packs, available_packs, expires_at, status, allergens)
       VALUES ('B-OAT-NEW', 'store-1', 'oat-drink', 12, 0, '2026-12-07T09:00:00+03:00', 'unconfirmed', '[]')`)
  await page.goto('/#/store')
  const card = page.getByTestId('batch-B-OAT-NEW')
  await expect(card.getByTestId('surplus')).toContainText('Недостаточно истории продаж')
  await expect(card.getByTestId('surplus-value')).toHaveText('Нет оценки')
  await expect(card.getByLabel('Упаковок к передаче')).toHaveValue('')
  await card.getByLabel('Пригодность партии проверена').check()
  await expect(card.getByRole('button', { name: 'Подтвердить партию' })).toBeDisabled()
  await card.getByLabel('Упаковок к передаче').fill('3')
  await expect(card.getByLabel('Упаковок к передаче')).toHaveAccessibleDescription('')
  await card.getByRole('button', { name: 'Подтвердить партию' }).click()
  await expect(card.getByText('Подтверждена', { exact: true })).toBeVisible()
  await expect(card.getByTestId('available')).toHaveText('3 уп.')
  // Остальные сообщения не изменились.
  await expect(page.getByTestId('batch-B-MILK').getByTestId('surplus-value')).toHaveText(/^\d+ уп\.$/)
  await expect(page.getByTestId('batch-B-MILK-EXPIRING').getByTestId('surplus')).toContainText('остаток спроса до конца дня неизвестен')
  await snapshot(page, '9-store-no-history')
})

test('после отзыва пригодность нужно проверить заново', async ({ page }) => {
  await page.goto('/#/store')
  const card = page.getByTestId('batch-B-MILK')
  const batches: Batch[] = await (await page.request.get('/api/store/batches', {
    headers: { 'X-Demo-Token': 'demo-store-1' },
  })).json()
  const milk = batches.find((batch) => batch.id === 'B-MILK')!
  const stock = card.getByTestId('on-hand')
  const forecast = card.getByTestId('surplus-value')
  const confirmed = card.getByTestId('available')
  await expect(stock).toHaveText(`${milk.on_hand_packs} уп.`)
  await expect(forecast).toHaveText(`${milk.potential_surplus_packs} уп.`)
  await expect(confirmed).toHaveText('0 уп.')
  await expect(card.locator('time')).toHaveAttribute('datetime', milk.expires_at)
  const metadata = card.getByText('Хранение и аллергены')
  await metadata.click()
  await expect(card.getByText('холодильник', { exact: true })).toBeVisible()
  await expect(card.getByText('молоко', { exact: true })).toBeVisible()
  await metadata.click()
  await confirmBatch(page, 'B-MILK', 5)
  await expect(stock).toHaveText(`${milk.on_hand_packs} уп.`)
  await expect(forecast).toHaveText(`${milk.potential_surplus_packs} уп.`)
  await expect(confirmed).toHaveText('5 уп.')
  await page.evaluate(() => window.scrollTo(0, 0))
  await snapshot(page, '33-store-confirmed')
  await card.getByRole('button', { name: 'Отозвать подтверждение' }).click()
  await expect(card.getByText('Не подтверждена')).toBeVisible()
  await expect(confirmed).toHaveText('0 уп.')
  await expect(card.getByLabel('Пригодность партии проверена')).not.toBeChecked()
  await expect(card.getByRole('button', { name: 'Подтвердить партию' })).toBeDisabled()
  await noHorizontalScroll(page)
  await card.screenshot({
    path: `screenshots/${test.info().project.name}-34-store-after-withdrawal.png`,
    style: '.top { visibility: hidden; }',
  })
})

test('ошибка связи показана по-русски', async ({ page }) => {
  await page.route('**/api/**', (r) => r.abort())
  await page.goto('/#/fund')
  await expect(page.getByRole('alert')).toContainText('Нет связи с сервером')
  await noHorizontalScroll(page)
})
