/** Городской план: несколько магазинов, пункты выдачи, сводка «Куда пойдёт помощь».
 *  Запускается через scripts/e2e.sh на изолированном стенде. */
import { execFileSync } from 'node:child_process'
import { expect, test, type Locator, type Page } from '@playwright/test'
import { expectFamilyProduct, expectFamilySetMatchesApi } from './family-checks'

const project = process.env.E2E_COMPOSE_PROJECT
const guestMode = process.env.E2E_GUEST_MODE === '1'
const FUND = { 'X-Demo-Token': 'demo-fund' }
const token = (t: string) => ({ 'X-Demo-Token': t })

test.beforeEach(async ({ page }) => {
  if (!project?.endsWith('-e2e')) throw new Error('Запускайте тест через scripts/e2e.sh')
  if (!guestMode) execFileSync('docker', ['compose', '-p', project, '-f', '../compose.yaml', 'exec', '-T', 'api', 'python', '-m', 'app.seed', '--reset'])
  await page.clock.setFixedTime(new Date('2031-07-01T12:00:00Z'))
})

/** SQL только в изолированной базе тестового проекта. */
function sql(statement: string) {
  if (!project?.endsWith('-e2e')) throw new Error('Запускайте тест через scripts/e2e.sh')
  execFileSync('docker', ['compose', '-p', project, '-f', '../compose.yaml', 'exec', '-T', 'db',
    'psql', '-v', 'ON_ERROR_STOP=1', '-U', 'foodimpact', '-d', 'foodimpact', '-c', statement])
}

async function confirmInUi(page: Page, id: string, packs: number) {
  const card = page.getByTestId(`batch-${id}`)
  await card.getByLabel('Упаковок к передаче').fill(String(packs))
  await card.getByLabel('Пригодность партии проверена').check()
  const confirm = card.getByRole('button', { name: 'Подтвердить партию' })
  await expectClearOfHeader(confirm)
  await confirm.click()
  await expect(card.getByTestId('available')).toHaveText(`${packs} уп.`)
}

async function selectStore(page: Page, name: string, id: string) {
  await page.getByRole('combobox', { name: /^Магазин/ }).selectOption({ label: name })
  await expect(page).toHaveURL(new RegExp(`#/store/${id}$`))
  await expect(page.getByRole('heading', { level: 2 })).toHaveText(`Партии магазина: ${name}`)
}

type Line = { household_id: string; category: string; sku_id: string; source: string; batch_id: string | null; packs: number; unit_price_kopecks: number }
type Plan = { id: number; status: string; handover_at: string; lines: Line[]; deficits: { household_id: string; category: string; missing_packs: number }[] }

async function expectClearOfHeader(control: Locator) {
  await control.evaluate((node) => node.scrollIntoView({ block: 'start' }))
  const position = await control.evaluate((node) => {
    const area = node.getBoundingClientRect()
    const header = document.querySelector('header.top')!.getBoundingClientRect()
    return {
      top: area.top, header: header.bottom,
      hit: node.contains(document.elementFromPoint(area.x + area.width / 2, area.y + area.height / 2)),
    }
  })
  expect(position.top).toBeGreaterThanOrEqual(position.header)
  expect(position.hit).toBe(true)
}

async function expectRideDestination(page: Page) {
  const heading = page.getByRole('heading', { name: 'Сравнение рейсов', exact: true })
  await expect(heading).toBeFocused()
  await expect(heading).toBeInViewport()
  expect(await heading.evaluate((node) =>
    node.getBoundingClientRect().top >= document.querySelector('header.top')!.getBoundingClientRect().bottom,
  )).toBe(true)
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
}

async function distributionMode(page: Page, view: 'Схема потоков' | 'По пунктам' | 'По магазинам') {
  const button = page.getByRole('group', { name: 'Вид распределения' }).getByRole('button', { name: view })
  await button.click()
  await expect(button).toHaveAttribute('aria-pressed', 'true')
}

/** Ожидаемая сводка считается в тесте заново из строк и дефицитов плана и сверяется с экраном. */
async function expectSummaryMatchesPlan(page: Page) {
  const [plan]: Plan[] = await (await page.request.get('/api/fund/plans', { headers: FUND })).json()
  const ref = await (await page.request.get('/api/fund/reference', { headers: FUND })).json()
  const pointOf = (h: string): string => ref.household_points[h] ?? 'none'
  const groups = new Map<string, { store: number; bought: number; helped: Set<string>; sources: Map<string, number>; missing: number }>()
  const group = (p: string) => {
    if (!groups.has(p)) groups.set(p, { store: 0, bought: 0, helped: new Set(), sources: new Map(), missing: 0 })
    return groups.get(p)!
  }
  for (const p of Object.keys(ref.pickup_points)) group(p)
  for (const l of plan.lines) {
    const g = group(pointOf(l.household_id))
    g.helped.add(l.household_id)
    if (l.source === 'batch') {
      g.store += l.packs
      const store = ref.batch_stores[l.batch_id!]
      g.sources.set(store, (g.sources.get(store) ?? 0) + l.packs)
    } else g.bought += l.packs
  }
  for (const d of plan.deficits) group(pointOf(d.household_id)).missing += d.missing_packs

  await distributionMode(page, 'По пунктам')
  const summary = page.getByTestId('distribution')
  await expect(summary.locator('article')).toHaveCount(groups.size)
  let packs = 0
  let families = 0
  for (const [p, g] of groups) {
    const card = summary.getByTestId(`point-${p}`)
    const total = Object.keys(ref.household_points).filter((h) => pointOf(h) === p).length
    await expect(card.getByTestId('point-name')).toHaveText(p === 'none' ? 'Пункт не назначен' : ref.pickup_points[p])
    await expect(card.getByTestId('households')).toHaveText(`${g.helped.size} из ${total}`)
    await expect(card.getByTestId('store-packs')).toHaveText(`${g.store} уп.`)
    await expect(card.getByTestId('purchase-packs')).toHaveText(`${g.bought} уп.`)
    await expect(card.getByTestId('missing')).toHaveText(`${g.missing} уп.`)
    for (const [store, n] of g.sources) await expect(card.getByTestId('sources')).toContainText(`${ref.stores[store]} — ${n} уп.`)
    if (g.sources.size) await expect(card.getByTestId('sources').locator('li')).toHaveCount(g.sources.size)
    packs += g.store + g.bought
    families += g.helped.size
  }
  // Итоги по пунктам сходятся со строками плана; каждая семья учтена в одном пункте.
  expect(packs).toBe(plan.lines.reduce((s, l) => s + l.packs, 0))
  expect(families).toBe(new Set(plan.lines.map((l) => l.household_id)).size)
  return { plan, groups }
}

/** Связи и итоги групп выводятся из строк плана. Толщина использует одну шкалу. */
async function expectMapMatchesPlan(page: Page, plan: Plan) {
  const ref = await (await page.request.get('/api/fund/reference', { headers: FUND })).json()
  const points = new Map<string, number>(Object.keys(ref.pickup_points).map((id) => [id, 0]))
  if (Object.values(ref.household_points).includes(null)) points.set('none', 0)
  const edges = new Map<string, number>()
  const links = new Map<string, { store: string; point: string }>()
  for (const line of plan.lines) {
    if (line.source !== 'batch') continue
    const store = ref.batch_stores[line.batch_id!]
    const point = ref.household_points[line.household_id] ?? 'none'
    const key = `${store}-${point}`
    links.set(key, { store, point })
    edges.set(key, (edges.get(key) ?? 0) + line.packs)
    points.set(point, (points.get(point) ?? 0) + line.packs)
  }
  await distributionMode(page, 'Схема потоков')
  const map = page.getByTestId('aid-map')
  const status = await page.getByTestId('distribution-status').textContent()
  await expect(map.getByTestId('map-status')).toHaveText(`План №${plan.id}: ${status}`)
  await expect(map.getByTestId('map-note')).toContainText('Чем толще линия, тем больше упаковок')
  await expect(map.getByTestId('flow-groups').locator('article')).toHaveCount(points.size)
  await expect(map.locator('[data-testid^="map-edge-"]')).toHaveCount(edges.size)
  const max = Math.max(1, ...edges.values())
  for (const [key, n] of edges) {
    const { store, point } = links.get(key)!
    const group = map.getByTestId(`flow-point-${point}`)
    const edge = group.getByTestId(`map-edge-${key}`)
    await expect(edge).toBeVisible()
    await expect(edge).toHaveAttribute('data-packs', String(n))
    await expect(edge).toHaveText(`${n} уп.`)
    await expect(group.getByRole('button', { name: `${ref.stores[store]} ${n} уп.` })).toBeVisible()
    const path = group.locator(`path[data-store="${store}"]`)
    await expect(path).toHaveCount(1)
    expect(Number(await path.getAttribute('stroke-width'))).toBeCloseTo(2 + 6 * n / max)
  }
  for (const [point, n] of points) {
    const group = map.getByTestId(`flow-point-${point}`)
    await expect(group.getByTestId('flow-point-packs')).toHaveText(`${n} уп.`)
    // У всех кривых в группе общие x-опоры, а y на входе и выходе строго
    // возрастают. При такой геометрии линии между колонками не пересекаются.
    const paths = await group.locator('path').evaluateAll((items) => items.map((item) =>
      item.getAttribute('d')!.match(/-?[0-9.]+/g)!.map(Number),
    ))
    for (let index = 1; index < paths.length; index++) {
      const first = paths[index - 1], next = paths[index]
      for (const x of [0, 2, 4, 6]) expect(first[x]).toBeCloseTo(next[x])
      expect(next[1]).toBeGreaterThan(first[1])
      expect(next[7]).toBeGreaterThan(first[7] + 8)
    }
  }
  return { edges, total: [...edges.values()].reduce((a, b) => a + b, 0), ref }
}

async function expectRidesMatchPlan(page: Page, plan: Plan, ref: Record<string, Record<string, string>>) {
  const block = page.getByTestId('ride-comparison')
  await expect(block).toContainText(`план №${plan.id}`)
  await expect(block).toContainText('условной матрице')
  const sum = (lines: Line[]) => lines.reduce((total, line) => total + line.packs, 0)
  const separate = block.getByTestId('separate-rides')
  const combined = block.getByTestId('combined-ride')
  const batches = plan.lines.filter((line) => line.source === 'batch')
  const purchases = plan.lines.filter((line) => line.source === 'purchase')
  await expect(block.getByTestId('ride-store-packs')).toHaveText(`${sum(batches)} уп.`)
  await expect(block.getByTestId('ride-purchase-packs')).toHaveText(
    `${sum(purchases)} уп. · ${rub(purchases.reduce((total, line) => total + line.packs * line.unit_price_kopecks, 0))}`,
  )

  const expected: Record<string, number> = {}
  const storePoint = new Set<string>()
  for (const line of batches) {
    const batch = line.batch_id!
    const point = ref.household_points[line.household_id]
    storePoint.add(`${ref.batch_stores[batch]}:${point}`)
    for (const key of [`pickup:${ref.batch_stores[batch]}:${batch}`, `dropoff:${point}:${batch}`]) {
      expected[key] = (expected[key] ?? 0) + line.packs
    }
  }
  for (const [variant, count] of [[separate, storePoint.size], [combined, 1]] as const) {
    await expect(variant.getByTestId('ride-count')).toHaveText(String(count))
    const delivered = await variant.locator('[data-stop] [data-batch]').evaluateAll((items) => {
      const totals: Record<string, number> = {}
      for (const item of items) {
        const stop = item.closest<HTMLElement>('[data-stop]')!
        const key = `${stop.dataset.operation}:${stop.dataset.stop}:${item.getAttribute('data-batch')}`
        totals[key] = (totals[key] ?? 0) + Number(item.getAttribute('data-packs'))
      }
      return totals
    })
    expect(delivered).toEqual(expected)
  }
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
  return { block, separate, combined }
}

/** Клик по источнику в графе открывает все назначения магазина и состав по товарам. */
async function expectStoreDetails(page: Page, store: string, edges: Map<string, number>, ref: Record<string, Record<string, string>>) {
  const details = page.getByTestId('map-store-details')
  const mine = [...edges].filter(([k]) => k.startsWith(`${store}-`))
  const source = page.getByRole('button', { name: new RegExp(`^${ref.stores[store]} `) }).first()
  if (await source.getAttribute('aria-expanded') !== 'true') await source.click()
  await expect(details.getByRole('heading')).toHaveText(ref.stores[store])
  await expect(details.locator('[data-testid^="map-store-target-"]')).toHaveCount(mine.length)
  for (const [k, n] of mine) {
    await expect(details.getByTestId(`map-store-target-${k.slice(store.length + 1)}`)).toContainText(`— ${n} уп.`)
  }
  await expect(details.getByTestId('map-store-total')).toHaveText(`${mine.reduce((s, [, n]) => s + n, 0)} уп.`)
  return details
}

/** Детали пункта совпадают с карточкой в режиме «По пунктам». */
async function expectPointDetails(page: Page, point: string, viaKeyboard = false) {
  const keys = ['point-name', 'households', 'store-packs', 'purchase-packs', 'missing']
  await distributionMode(page, 'По пунктам')
  const card = page.getByTestId('distribution').getByTestId(`point-${point}`)
  const summary = await Promise.all(keys.map((key) => card.getByTestId(key).textContent()))
  await distributionMode(page, 'Схема потоков')
  const node = page.getByTestId(`map-node-point-${point}`)
  if (viaKeyboard) {
    await node.focus()
    await expect(node).toBeFocused()
    await page.keyboard.press('Space')
    await expect(node).toHaveAttribute('aria-expanded', 'true')
    await page.keyboard.press('Enter')
    await expect(node).toHaveAttribute('aria-expanded', 'false')
    await page.keyboard.press('Enter')
  } else if (await node.getAttribute('aria-expanded') !== 'true') await node.click()
  await expect(node).toHaveAttribute('aria-expanded', 'true')
  const details = page.getByTestId(`flow-point-${point}`).getByTestId('map-point-details')
  await expect(details).toBeVisible()
  for (const [index, key] of keys.entries()) await expect(details.getByTestId(key)).toHaveText(summary[index]!)
  return details
}

async function expectMapFits(page: Page) {
  const view = page.viewportSize()!
  const boxes = await page.getByTestId('aid-map').locator('.flow-plot, .flow-details:visible').all()
  for (const element of boxes) {
    const box = (await element.boundingBox())!
    expect(box.x).toBeGreaterThanOrEqual(0)
    expect(box.x + box.width).toBeLessThanOrEqual(view.width)
  }
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
}

test('старые ссылки открывают нужный магазин и семью', async ({ page }) => {
  await page.goto('/#/store/2')
  await expect(page.getByRole('combobox', { name: /^Магазин/ })).toHaveValue('store-2')
  await expect(page.getByTestId('batch-B-OTHER-BUCKWHEAT')).toBeVisible()

  await page.goto('/#/family/3')
  await expect(page.getByLabel('Семья')).toHaveValue('hh-3')
  await expect(page.getByRole('heading', { name: 'Мой набор' })).toBeVisible()
  await expect(page.getByRole('region', { name: 'Мой набор' }).getByText('Демо-семья 3', { exact: true })).toBeVisible()
  await page.reload()
  await expect(page.getByLabel('Семья')).toHaveValue('hh-3')
})

test('два магазина подтверждают партии, фонд утверждает общий план, семья видит набор и пункт', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))

  await page.goto('/#/store')
  await expect(page.getByRole('combobox', { name: /^Магазин/ }).locator('option')).toHaveText(['Демо-магазин 1', 'Демо-магазин 2'])
  await expect(page.getByRole('heading', { level: 2 })).toHaveText('Партии магазина: Демо-магазин 1')
  await confirmInUi(page, 'B-MILK', 5)
  await confirmInUi(page, 'B-BREAD', 4)
  await confirmInUi(page, 'B-CHICKEN', 3)

  await selectStore(page, 'Демо-магазин 2', 'store-2')
  await expect(page.getByTestId('batch-B-MILK')).toHaveCount(0)
  await confirmInUi(page, 'B-OTHER-BUCKWHEAT', 20)
  await page.reload()
  await expect(page.getByRole('heading', { level: 2 })).toHaveText('Партии магазина: Демо-магазин 2')
  await expect(page.getByTestId('batch-B-OTHER-BUCKWHEAT').getByTestId('available')).toHaveText('20 уп.')
  await page.screenshot({ path: `screenshots/${test.info().project.name}-11-store-2.png`, fullPage: true })

  await page.goto('/#/fund')
  await page.getByRole('button', { name: 'Рассчитать план' }).click()
  await expect(page.getByTestId('plan-status')).toHaveText('Черновик — не утверждён')
  await expect(page.getByTestId('distribution-status')).toHaveText('Запланировано (черновик)')
  const { groups } = await expectSummaryMatchesPlan(page)
  // В сводке видны оба источника; группы «без пункта» нет — у всех семей демо пункт назначен.
  const summary = page.getByTestId('distribution')
  await expect(summary.getByTestId('sources').first()).toContainText('Демо-магазин 1')
  await expect(summary).toContainText('Демо-магазин 2')
  expect([...groups.keys()]).toEqual(['pp-1', 'pp-2'])
  await expect(page.getByTestId('plan-hh-1')).toContainText('из партии B-OTHER-BUCKWHEAT, Демо-магазин 2')
  await expect(page.getByTestId('plan-hh-1')).toContainText('из партии B-MILK, Демо-магазин 1')
  await expect(page.getByTestId('distribution-totals')).toContainText('из магазинов 18 уп.')
  await expect(page.getByTestId('budget-spent')).toHaveText('0,00 ₽')
  await page.screenshot({ path: `screenshots/${test.info().project.name}-12-fund-city-draft.png`, fullPage: true })

  await page.getByRole('button', { name: 'Утвердить план' }).click()
  await expect(page.getByTestId('plan-status')).toHaveText('Утверждён')
  await expect(page.getByTestId('distribution-status')).toHaveText('Утверждено к передаче')
  await expect(page.getByTestId('budget-spent')).toHaveText('860,00 ₽')
  await page.reload()
  await expect(page.getByTestId('distribution-status')).toHaveText('Утверждено к передаче')
  await expectSummaryMatchesPlan(page)
  await page.screenshot({ path: `screenshots/${test.info().project.name}-13-fund-city-approved.png`, fullPage: true })

  await page.goto('/#/family/hh-3')
  await expect(page.getByTestId('family-point')).toHaveText('Пункт выдачи Б (условный)')
  await expectFamilyProduct(page, 'bread', 'batch', 2)
  await page.reload()
  await expect(page.getByTestId('family-point')).toHaveText('Пункт выдачи Б (условный)')
  await expectFamilyProduct(page, 'bread', 'batch', 2)
  await page.getByLabel('Семья').selectOption({ label: 'Демо-семья 1' })
  await expect(page.getByTestId('family-point')).toHaveText('Пункт выдачи А (условный)')
  await expectFamilyProduct(page, 'buckwheat', 'batch', 2)
  await page.screenshot({ path: `screenshots/${test.info().project.name}-14-family-point.png`, fullPage: true })
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(0)
  expect(errors).toEqual([])
})

test('три магазина и два пункта: партия третьего магазина попадает в план, чужую партию подтвердить нельзя', async ({ page }) => {
  // Третий магазин, его демо-вход и партия фасоли — только в базе тестового стенда.
  sql(`INSERT INTO stores (id, name) VALUES ('store-3', 'Демо-магазин 3');
       INSERT INTO demo_users (token, role, store_id) VALUES ('demo-store-3', 'store', 'store-3');
       INSERT INTO batches (id, store_id, sku_id, on_hand_packs, available_packs, expires_at, status, allergens)
         VALUES ('B-S3-BEANS', 'store-3', 'beans', 10, 0, '2027-01-05T09:00:00+03:00', 'unconfirmed', '[]');
       INSERT INTO sales (store_id, sku_id, day, packs)
         SELECT 'store-3', 'beans', DATE '2026-12-05' - d, 1 FROM generate_series(1, 7) AS d`)

  // Чужие партии: магазин 1 не может подтвердить партию магазина 3 и наоборот.
  for (const [who, batch] of [['demo-store-1', 'B-S3-BEANS'], ['demo-store-2', 'B-S3-BEANS'], ['demo-store-3', 'B-MILK']]) {
    const r = await page.request.post(`/api/store/batches/${batch}/confirm`, { headers: token(who), data: { packs: 1, condition_checked: true } })
    expect(r.status()).toBe(404)
    expect((await r.json()).error).toBe('batch_not_found')
  }

  await page.goto('/#/store')
  await expect(page.getByRole('combobox', { name: /^Магазин/ }).locator('option')).toHaveText(['Демо-магазин 1', 'Демо-магазин 2', 'Демо-магазин 3'])
  await selectStore(page, 'Демо-магазин 3', 'store-3')
  await expect(page.getByTestId('batch-B-S3-BEANS').getByTestId('available')).toHaveText('0 уп.')
  await confirmInUi(page, 'B-S3-BEANS', 10)
  for (const [who, batch, packs] of [['demo-store-1', 'B-MILK', 5], ['demo-store-1', 'B-BREAD', 4], ['demo-store-1', 'B-CHICKEN', 3], ['demo-store-2', 'B-OTHER-BUCKWHEAT', 20]] as const) {
    expect((await page.request.post(`/api/store/batches/${batch}/confirm`, { headers: token(who), data: { packs, condition_checked: true } })).ok()).toBe(true)
  }

  await page.goto('/#/fund')
  await page.getByRole('button', { name: 'Рассчитать план' }).click()
  await expect(page.getByTestId('distribution-status')).toHaveText('Запланировано (черновик)')
  const { plan } = await expectSummaryMatchesPlan(page)
  const beans = plan.lines.filter((l) => l.batch_id === 'B-S3-BEANS')
  expect(beans.length).toBeGreaterThan(0)
  await expect(page.getByTestId('point-pp-2').getByTestId('sources')).toContainText('Демо-магазин 3')
  await expect(page.getByTestId('plan-hh-3')).toContainText('из партии B-S3-BEANS, Демо-магазин 3')
  // Карта: третий магазин — отдельный узел, его связь с пунктом Б равна строкам плана.
  const map3 = await expectMapMatchesPlan(page, plan)
  expect(map3.edges.get('store-3-pp-2')).toBe(beans.filter((l) => map3.ref.household_points[l.household_id] === 'pp-2').reduce((s, l) => s + l.packs, 0))
  await expect(await expectStoreDetails(page, 'store-3', map3.edges, map3.ref)).toContainText('Фасоль консервированная 400 г')
  await expectPointDetails(page, 'pp-2')
  await expect(page.getByTestId('map-source-store-3')).toContainText('Демо-магазин 3')
  await expectMapFits(page)
  await page.getByTestId('aid-map').screenshot({ path: `screenshots/${test.info().project.name}-23-map-three-stores.png` })

  await page.getByRole('button', { name: 'Утвердить план' }).click()
  await expect(page.getByTestId('distribution-status')).toHaveText('Утверждено к передаче')
  const taken = beans.reduce((s, l) => s + l.packs, 0)
  const [after] = await (await page.request.get('/api/store/batches', { headers: token('demo-store-3') })).json()
  expect([after.on_hand_packs, after.available_packs]).toEqual([10 - taken, 10 - taken])
  await page.goto('/#/family/hh-3')
  await expect(page.getByTestId('family-items')).toContainText('Фасоль консервированная 400 г')
})

test('семья без пункта: группа «Пункт не назначен», набор доступен', async ({ page }) => {
  sql(`INSERT INTO pickup_points (id, name) VALUES ('pp-3', 'Третий условный пункт');
       UPDATE households SET pickup_point_id = 'pp-3' WHERE id = 'hh-2';
       UPDATE households SET pickup_point_id = NULL WHERE id = 'hh-4'`)
  for (const [batch, packs] of [['B-MILK', 5], ['B-BREAD', 4], ['B-CHICKEN', 3]] as const) {
    await page.request.post(`/api/store/batches/${batch}/confirm`, { headers: token('demo-store-1'), data: { packs, condition_checked: true } })
  }
  await page.goto('/#/fund')
  await page.getByRole('button', { name: 'Рассчитать план' }).click()
  await distributionMode(page, 'По пунктам')
  await expect(page.getByTestId('point-none').getByTestId('point-name')).toHaveText('Пункт не назначен')
  await expect(page.getByTestId('plan-hh-4')).toContainText('Пункт не назначен')
  const { plan } = await expectSummaryMatchesPlan(page)
  await expectMapMatchesPlan(page, plan)
  await expect(page.getByTestId('flow-point-pp-3')).toContainText('Третий условный пункт')
  await expect(page.getByTestId('map-node-point-none')).toHaveAccessibleName(/^Пункт: Пункт не назначен,/)
  await expectPointDetails(page, 'none')
  await page.getByRole('button', { name: 'Утвердить план' }).click()
  await expect(page.getByTestId('distribution-status')).toHaveText('Утверждено к передаче')

  await page.goto('/#/family/hh-4')
  await expect(page.getByTestId('family-point')).toContainText('Пункт выдачи пока не назначен')
  await expect(page.getByTestId('family-items').locator('[data-source="batch"]').first()).toHaveText('Из магазина')
  await expect(page.getByTestId('family-status')).toHaveText('Утверждён')
  await expect(page.getByTestId('family-schedule').locator('time')).toBeVisible()
  const data = await expectFamilySetMatchesApi(page, 'demo-hh-4')
  expect(data.pickup_point).toBeNull()
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
})

test('пустой план и план только с закупками: группы без магазинных связей', async ({ page }) => {
  expect((await page.request.put('/api/fund/budget', { headers: FUND, data: { total_kopecks: 0 } })).ok()).toBe(true)
  await page.goto('/')
  await page.getByRole('link', { name: 'Сравнить рейсы в кабинете фонда' }).press('Enter')
  await expect(page).toHaveURL(/#\/fund\/route$/)
  const emptyRides = page.getByRole('region', { name: 'Сравнение рейсов' })
  await expect(emptyRides).toContainText('Планов ещё нет. Рассчитайте план, чтобы сравнить рейсы.')
  await expectRideDestination(page)
  const calculate = emptyRides.getByRole('button', { name: 'Рассчитать план' })
  await page.keyboard.press('Tab')
  await expect(calculate).toBeFocused()
  await calculate.press('Enter')
  await expect(page.getByTestId('ride-comparison')).toBeVisible()
  await expectRideDestination(page)
  await expect(page.getByTestId('plan-status')).toHaveText('Черновик — не утверждён')
  const { plan } = await expectSummaryMatchesPlan(page)
  expect(plan.lines).toEqual([])
  expect((await expectMapMatchesPlan(page, plan)).edges.size).toBe(0)
  await expect(page.getByTestId('map-empty')).toHaveText('В плане нет позиций — связей нет.')
  await expect((await expectPointDetails(page, 'pp-1')).getByTestId('purchase-packs')).toHaveText('0 уп.')
  await expect(page.getByTestId('ride-comparison')).toContainText('В плане нет магазинных партий для перевозки.')
  await distributionMode(page, 'По магазинам')
  const stores = page.getByTestId('distribution-stores')
  await expect(stores.getByTestId('map-store-details')).toHaveCount(2)
  await expect(stores.getByTestId('map-store-details').first()).toContainText('По этому плану из магазина ничего не направлено.')

  await page.getByText('Управление бюджетом').click()
  await page.getByLabel('Новый общий бюджет, ₽').fill('900')
  await page.getByRole('button', { name: 'Изменить бюджет' }).click()
  await expect(page.getByTestId('budget-total')).toHaveText('900,00 ₽')
  await page.getByRole('button', { name: 'Пересчитать план' }).click()
  await expect(page.getByTestId('map-empty')).toHaveText('В этом плане только закупки фонда.')
  const { plan: purchases } = await expectSummaryMatchesPlan(page)
  expect(purchases.lines.length).toBeGreaterThan(0)
  expect(purchases.lines.every((line) => line.source === 'purchase')).toBe(true)
  expect((await expectMapMatchesPlan(page, purchases)).edges.size).toBe(0)
  await expect(page.getByTestId('flow-groups').locator('path')).toHaveCount(0)
  await expectMapFits(page)
})

/** Снимок бюджета и остатков обоих магазинов для проверки «ничего не списано». */
async function ledger(page: Page) {
  const budget = await (await page.request.get('/api/fund/budget', { headers: FUND })).json()
  const stock: Record<string, [number, number]> = {}
  for (const who of ['demo-store-1', 'demo-store-2']) {
    for (const b of await (await page.request.get('/api/store/batches', { headers: token(who) })).json()) stock[b.id] = [b.on_hand_packs, b.available_packs]
  }
  return { budget, stock }
}

/** Те же правила вывода, что в интерфейсе: «−4», «+3», «0», «30,00 ₽». */
const rub = (k: number) => `${Math.floor(k / 100).toLocaleString('ru-RU')},${String(k % 100).padStart(2, '0')} ₽`
const signed = (n: number) => (n > 0 ? `+${n}` : n < 0 ? `−${-n}` : '0')
const signedRub = (k: number) => (k > 0 ? '+' : k < 0 ? '−' : '') + rub(Math.abs(k))

/** Таблицы «До и после пересчёта» сверяются с показателями, посчитанными в тесте из строк двух планов. */
async function expectComparisonMatchesPlans(page: Page, old: Plan, next: Plan) {
  const ref = await (await page.request.get('/api/fund/reference', { headers: FUND })).json()
  const figures = (plan: Plan) => {
    const out = new Map<string, { store: number; packs: number; kopecks: number; missing: Map<string, number> }>()
    const get = (p: string) => {
      if (!out.has(p)) out.set(p, { store: 0, packs: 0, kopecks: 0, missing: new Map() })
      return out.get(p)!
    }
    for (const p of Object.keys(ref.pickup_points)) get(p)
    for (const l of plan.lines) {
      const g = get(ref.household_points[l.household_id] ?? 'none')
      if (l.source === 'batch') g.store += l.packs
      else { g.packs += l.packs; g.kopecks += l.packs * l.unit_price_kopecks }
    }
    for (const d of plan.deficits) {
      const g = get(ref.household_points[d.household_id] ?? 'none')
      g.missing.set(d.category, (g.missing.get(d.category) ?? 0) + d.missing_packs)
    }
    return out
  }
  const [b, a] = [figures(old), figures(next)]
  const sum = (m: Map<string, number>) => [...m.values()].reduce((x, y) => x + y, 0)
  const row = async (table: string, key: string, before: string, after: string, diff: string) => {
    const r = page.getByTestId(table).getByTestId(`row-${key}`)
    await expect(r.getByTestId('before')).toHaveText(before)
    await expect(r.getByTestId('after')).toHaveText(after)
    await expect(r.getByTestId('delta')).toHaveText(diff)
  }
  // Число пунктов — из справочника, а не из кода теста.
  await expect(page.getByTestId('comparison').locator('[data-testid^="compare-"]')).toHaveCount(new Set([...b.keys(), ...a.keys()]).size)
  for (const p of new Set([...b.keys(), ...a.keys()])) {
    const [x, y] = [b.get(p)!, a.get(p)!]
    const t = `compare-${p}`
    await row(t, 'store', `${x.store} уп.`, `${y.store} уп.`, signed(y.store - x.store))
    await row(t, 'purchase-packs', `${x.packs} уп.`, `${y.packs} уп.`, signed(y.packs - x.packs))
    await row(t, 'purchase-money', rub(x.kopecks), rub(y.kopecks), signedRub(y.kopecks - x.kopecks))
    await row(t, 'missing', `${sum(x.missing)} уп.`, `${sum(y.missing)} уп.`, signed(sum(y.missing) - sum(x.missing)))
    const cats = new Set([...x.missing.keys(), ...y.missing.keys()])
    await expect(page.getByTestId(t).locator('[data-testid^="row-deficit-"]')).toHaveCount(cats.size)
    for (const c of cats) {
      const [m, n] = [x.missing.get(c) ?? 0, y.missing.get(c) ?? 0]
      await row(t, `deficit-${c}`, `${m} уп.`, `${n} уп.`, signed(n - m))
    }
  }
  const total = (plan: Plan, f: (l: Line) => boolean) => plan.lines.filter(f).reduce((s, l) => s + l.packs, 0)
  const store = (l: Line) => l.source === 'batch'
  await row('comparison-totals', 'store', `${total(old, store)} уп.`, `${total(next, store)} уп.`, signed(total(next, store) - total(old, store)))
  const spend = (plan: Plan) => plan.lines.filter((l) => !store(l)).reduce((s, l) => s + l.packs * l.unit_price_kopecks, 0)
  await row('comparison-totals', 'purchase-money', rub(spend(old)), rub(spend(next)), signedRub(spend(next) - spend(old)))
  return { before: b, after: a }
}

test('отзыв партии до утверждения: старый черновик не утверждается, пересчёт обновляет пункты, семья видит новый набор', async ({ page, browser, baseURL }) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  const shot = (name: string) => page.screenshot({ path: `screenshots/${test.info().project.name}-${name}.png`, fullPage: true })
  const nav = page.getByRole('navigation', { name: 'Роль' })

  const guideTitle = page.getByRole('heading', { name: 'Пройти демо' })
  const startDemo = page.getByRole('link', { name: 'Пройти демо' })
  const guideLink = (name: string) => page.getByRole('main').getByRole('link', { name, exact: true })
  const clickVisible = async (control: Locator) => {
    await expectClearOfHeader(control)
    await control.click()
  }
  const fundButton = (name: string) => page.getByRole('button', { name, exact: true })
  const returnToStep = async (step: number, title: string) => {
    const back = page.getByRole('link', { name: `Вернуться к шагу ${step} инструкции` })
    await expect(back).toBeInViewport()
    await back.click()
    await expect(page).toHaveURL(new RegExp(`#/about/demo/${step}$`))
    const heading = page.getByRole('heading', { name: title, exact: true })
    await expect(heading).toBeFocused()
    await expect(heading).toBeInViewport()
  }

  // Прямая ссылка только открывает инструкцию. Контролируем запросы и состояние стенда.
  const fresh = guestMode ? null : await ledger(page)
  const apiRequests: string[] = []
  const recordApi = (request: { method(): string; url(): string }) => {
    if (new URL(request.url()).pathname.startsWith('/api/')) apiRequests.push(request.method())
  }
  page.on('request', recordApi)
  await page.goto('/#/about/demo')
  await expect(guideTitle).toBeFocused()
  await expect(page.getByText(/свежему демостенду с синтетическими данными/)).toBeVisible()
  expect(await page.getByRole('main').locator('code').allTextContents()).toEqual([
    'B-MILK', 'B-BREAD', 'B-CHICKEN', 'B-OTHER-BUCKWHEAT', 'B-MILK',
  ])
  await page.reload()
  await expect(guideTitle).toBeFocused()
  page.off('request', recordApi)
  expect(apiRequests).toEqual([])
  expect((await page.context().cookies()).find(({ name }) => name === 'foodimpact_guest')).toBeUndefined()
  if (fresh) {
    expect(await ledger(page)).toEqual(fresh)
    expect(await (await page.request.get('/api/fund/plans', { headers: FUND })).json()).toEqual([])
  }

  await page.goto('/')
  await expect(nav.getByRole('link', { name: 'О проекте' })).toHaveAttribute('aria-current', 'page')
  await expect(page.getByRole('heading', { name: 'Как продукты из магазинов доходят до семей' })).toBeVisible()
  const openFund = page.getByRole('link', { name: 'Открыть кабинет фонда' })
  await expect(openFund).toBeInViewport()
  await expectClearOfHeader(openFund)
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
  await page.evaluate(() => window.scrollTo(0, 0))
  await shot('30-about-home')
  const steps = page.getByRole('group', { name: 'Этапы передачи продуктов' })
  const fundStep = steps.getByRole('button', { name: 'Фонд' })
  await expectClearOfHeader(fundStep)
  await fundStep.click()
  await expect(page.getByRole('heading', { name: 'Фонд распределяет продукты' })).toBeVisible()
  const familyStep = steps.getByRole('button', { name: 'Семья' })
  await familyStep.focus()
  await expect(familyStep).toBeFocused()
  await page.keyboard.press('Space')
  await expect(familyStep).toHaveAttribute('aria-pressed', 'true')
  await expect(page.getByRole('heading', { name: 'Семья узнаёт, что получит' })).toBeVisible()
  await steps.getByRole('button', { name: 'Магазин' }).press('Enter')
  await expect(page.getByRole('heading', { name: 'Магазин подтверждает партию' })).toBeVisible()
  const deficit = page.getByRole('region', { name: 'Увидеть, где не хватает продуктов' })
  await expect(deficit.getByRole('listitem').first()).toHaveText(/Пункт А\s*4 уп\./)
  await deficit.getByRole('button', { name: 'До пересчёта' }).click()
  await expect(deficit.getByRole('listitem').first()).toHaveText(/Пункт А\s*1 уп\./)
  await expect(page.getByRole('region', { name: 'Чему помогает' })).toContainText('Примеры из демосценария')
  await expect(page.getByRole('region', { name: 'Чему помогает' })).toContainText('60 → 18 км')
  await expect(openFund).toHaveAttribute('href', '#/fund')

  // Шаг 1. Открываем кабинеты по ссылкам инструкции, затем возвращаемся к нужному шагу.
  await clickVisible(startDemo)
  await expect(page).toHaveURL(/#\/about\/demo$/)
  await expect(guideTitle).toBeFocused()
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
  if (test.info().project.name === 'mobile') {
    expect(await page.evaluate(() => window.innerWidth)).toBe(360)
    await shot(guestMode ? '38-guest-guide' : '36-demo-guide')
  }
  await clickVisible(guideLink('Демо-магазин 1'))
  await expect(page).toHaveURL(/#\/store\/store-1\?demo=1$/)
  await expect(page.getByTestId('batch-B-MILK').getByTestId('available')).toHaveText('0 уп.')
  const initialState = await ledger(page)
  const initialCookie = (await page.context().cookies()).find(({ name }) => name === 'foodimpact_guest')
  if (guestMode) {
    expect(initialCookie).toMatchObject({ httpOnly: true, sameSite: 'Lax', path: '/api' })
    expect(await page.evaluate(() => document.cookie)).not.toContain('foodimpact_guest')
  }
  await confirmInUi(page, 'B-MILK', 5)
  await confirmInUi(page, 'B-BREAD', 4)
  await confirmInUi(page, 'B-CHICKEN', 3)
  await returnToStep(1, 'Подтвердите партии')
  await clickVisible(guideLink('Демо-магазин 2'))
  await expect(page).toHaveURL(/#\/store\/store-2\?demo=1$/)
  await confirmInUi(page, 'B-OTHER-BUCKWHEAT', 8)
  await returnToStep(1, 'Подтвердите партии')

  // Шаг 2. Рассчитываем черновик.
  await clickVisible(guideLink('К расчёту плана'))
  await expect(page).toHaveURL(/#\/fund\?demo=2$/)
  await clickVisible(fundButton('Рассчитать план'))
  await expect(page.getByTestId('distribution-status')).toHaveText('Запланировано (черновик)')
  const first = await expectSummaryMatchesPlan(page)
  expect(first.plan.lines.some((l) => l.batch_id === 'B-MILK')).toBe(true)
  expect([first.groups.get('pp-1')!.missing, first.groups.get('pp-2')!.missing]).toEqual([1, 3])
  await expect(page.getByTestId('distribution-totals')).toContainText('из магазинов 18 уп.')
  await expect(page.getByTestId('plan-total')).toHaveText('860,00 ₽')
  // Прежние переходы с главной проверяем отдельно, сохраняя открытый шаг инструкции.
  const preview = await page.context().newPage()
  preview.on('pageerror', (e) => errors.push(e.message))
  await preview.goto('/#/about')
  const previewNav = preview.getByRole('navigation', { name: 'Роль' })
  let release = () => {}
  const planRequest = new Promise<void>((resolve) => { release = resolve })
  const path = '**/api/fund/plans'
  await preview.route(path, async (route) => { await planRequest; await route.continue() })
  try {
    await preview.getByRole('link', { name: 'Сравнить рейсы в кабинете фонда' }).press('Enter')
    await expect(preview).toHaveURL(/#\/fund\/route$/)
    await expect(preview.getByText('Загрузка…')).toBeVisible()
    await expect(preview.getByTestId('ride-comparison')).toHaveCount(0)
  } finally {
    release()
  }
  await expectRideDestination(preview)
  await expect(preview.getByTestId('ride-store-packs')).toHaveText('18 уп.')
  await preview.keyboard.press('Tab')
  await expect(preview.getByRole('button', { name: 'Обычные окна' })).toBeFocused()
  await preview.unroute(path)
  await preview.reload()
  await expectRideDestination(preview)
  await previewNav.getByRole('link', { name: 'Семья' }).click()
  await expect(preview.getByTestId('family-status')).toHaveText('Утверждённого набора пока нет.')
  await expect(preview.getByTestId('family-point')).toHaveText('Пункт выдачи А (условный)')
  await expect(preview.getByTestId('family-schedule')).toHaveCount(0)
  await expect(preview.getByTestId('family-handover')).toHaveCount(0)
  expect(await preview.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
  await preview.screenshot({ path: `screenshots/${test.info().project.name}-31-family-before-approval.png`, fullPage: true })
  await preview.close()
  // Карта до отзыва: все связи вместе — 18 уп.; молоко магазина 1 и гречка магазина 2 на схеме.
  const map1 = await expectMapMatchesPlan(page, first.plan)
  expect(map1.total).toBe(18)
  await expect(await expectStoreDetails(page, 'store-1', map1.edges, map1.ref)).toContainText('Молоко 1 л')
  await expect(await expectStoreDetails(page, 'store-2', map1.edges, map1.ref)).toContainText('Гречка 800 г')
  await expectPointDetails(page, 'pp-1')
  await expectPointDetails(page, 'pp-2', true)
  await expectMapFits(page)
  await page.getByTestId('aid-map').screenshot({ path: `screenshots/${test.info().project.name}-20-map-draft.png` })

  // Оба варианта обслуживают один набор партий из строк плана; все выезды идут через одну базу.
  const { block: rides, separate, combined } = await expectRidesMatchPlan(page, first.plan, map1.ref)
  await expect(separate.getByTestId('ride-distance')).toHaveText('60 км')
  await expect(separate.getByTestId('ride-time')).toHaveText('209 мин')
  await expect(combined.getByTestId('ride-distance')).toHaveText('18 км')
  await expect(combined.getByTestId('ride-time')).toHaveText('72 мин')
  await expect(combined.getByTestId('ride-path')).toHaveText(
    'База → Демо-магазин 1 → Демо-магазин 2 → Пункт выдачи А (условный) → Пункт выдачи Б (условный) → База',
  )
  const play = rides.getByRole('button', { name: 'Воспроизвести' })
  await play.click()
  await expect(rides.getByRole('button', { name: 'Пауза' })).toBeVisible()
  await rides.getByRole('button', { name: /^База/ }).last().click()
  await expect(rides.getByText('72 из 72 мин')).toBeVisible()
  const paths = await separate.getByTestId('ride-path').allTextContents()
  await combined.getByText('Партии и время на остановках').click()
  await expect(combined.getByText('Молоко 1 л (B-MILK) — 4 уп.').first()).toBeVisible()
  await rides.screenshot({ path: `screenshots/${test.info().project.name}-24-rides-normal.png` })

  // Меняются только условные окна, а строки и номер плана остаются прежними.
  await rides.getByRole('button', { name: 'Конфликт окон' }).click()
  await expect(combined.getByTestId('ride-reasons')).toContainText('не удаётся уложиться в окно забора')
  await expect(combined.getByTestId('ride-path')).toHaveCount(0)
  await expect(separate.getByTestId('ride-count')).toHaveText('4')
  await expect(separate.getByTestId('ride-distance')).toHaveText('60 км')
  await expect(separate.getByTestId('ride-time')).toHaveText('237 мин')
  expect(await separate.getByTestId('ride-path').allTextContents()).toEqual(paths)
  await expect(rides).toContainText(`план №${first.plan.id}`)
  await expect(rides.getByTestId('ride-store-packs')).toHaveText('18 уп.')
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
  await rides.screenshot({ path: `screenshots/${test.info().project.name}-25-rides-conflict.png` })
  await rides.getByRole('button', { name: 'Обычные окна' }).click()
  await shot('15-recall-draft')

  // Шаг 3. Отзыв и попытка утвердить старый черновик через ссылки инструкции.
  await returnToStep(2, 'Рассчитайте черновик')
  await clickVisible(guideLink('В магазин 1 для отзыва'))
  await expect(page).toHaveURL(/#\/store\/store-1\?demo=3$/)
  const milkBatch = page.getByTestId('batch-B-MILK')
  await clickVisible(milkBatch.getByRole('button', { name: 'Отозвать подтверждение' }))
  await expect(milkBatch.getByText('Не подтверждена')).toBeVisible()
  await returnToStep(3, 'Отзовите молоко')
  await clickVisible(guideLink('К черновику фонда'))
  await expect(page).toHaveURL(/#\/fund\?demo=3$/)
  const before = await ledger(page)
  const denied = page.waitForResponse((response) => response.url().endsWith(`/fund/plans/${first.plan.id}/approve`))
  await clickVisible(fundButton('Утвердить план'))
  expect((await denied).status()).toBe(409)
  await expect(page.getByRole('alert')).toContainText('План устарел и не утверждён')
  await expect(page.getByRole('alert')).toContainText('Молоко 1 л: магазин не подтвердил партию')
  await expect(page.getByTestId('plan-status')).toHaveText('Устарел')
  // Сводка не должна выдавать устаревший черновик за действующий план.
  await expect(page.getByTestId('distribution-status')).toHaveText('Устарел — пересчитайте план')
  await expect(page.getByTestId('map-status')).toHaveText(`План №${first.plan.id}: Устарел — пересчитайте план`)
  await expect(rides).toContainText('Пересчитайте план, чтобы обновить сравнение рейсов.')
  await expect(rides.getByTestId('ride-path')).toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Утвердить план' })).toBeDisabled()
  await expect(page.getByTestId('budget-spent')).toHaveText('0,00 ₽')
  expect(await ledger(page)).toEqual(before)

  // Шаг 4. Пересчёт: молока из магазина нет, гречка магазина 2 осталась, пункты обновились.
  await returnToStep(3, 'Отзовите молоко')
  await clickVisible(guideLink('К пересчёту плана'))
  await expect(page).toHaveURL(/#\/fund\?demo=4$/)
  await clickVisible(fundButton('Пересчитать план'))
  await expect(page.getByTestId('plan-total')).toHaveText('890,00 ₽')
  await expect(page.getByTestId('plan-status')).toHaveText('Черновик — не утверждён')
  await expect(page.getByTestId('distribution-status')).toHaveText('Запланировано (черновик)')
  await expect(page.getByRole('alert')).toHaveCount(0)
  const second = await expectSummaryMatchesPlan(page)
  expect(second.plan.id).toBeGreaterThan(first.plan.id)
  expect(second.plan.lines.some((l) => l.batch_id === 'B-MILK')).toBe(false)
  expect(second.plan.lines.filter((l) => l.batch_id === 'B-OTHER-BUCKWHEAT').reduce((s, l) => s + l.packs, 0)).toBe(7)
  await expect(page.getByTestId('point-pp-1').getByTestId('sources')).toContainText('Демо-магазин 2 — 4 уп.')
  await expect(page.getByTestId('point-pp-2').getByTestId('sources')).toContainText('Демо-магазин 2 — 3 уп.')
  // В наборах семей нового плана молока из отозванной партии нет (блок сравнения упоминает её как убранную).
  const cards = page.locator('[data-testid^="plan-hh-"]')
  const families = Object.keys((await (await page.request.get('/api/fund/reference', { headers: FUND })).json()).households)
  await expect(cards).toHaveCount(families.length)
  for (const card of await cards.all()) await expect(card).not.toContainText('из партии B-MILK')
  expect([second.groups.get('pp-1')!.missing, second.groups.get('pp-2')!.missing]).toEqual([4, 3])
  await expect(page.getByTestId('distribution-totals')).toContainText('из магазинов 14 уп.')
  await expect(page.getByTestId('point-pp-1').getByTestId('deficits')).toContainText('Молочные и аналоги: 3 уп.')
  expect(await ledger(page)).toEqual(before)

  // До и после пересчёта: обе колонки и разница — из двух планов.
  const comparison = page.getByTestId('comparison')
  await clickVisible(fundButton('Сравнить планы'))
  await expect(comparison.getByRole('heading', { name: 'Что изменилось' })).toBeFocused()
  await comparison.getByText('Причины и изменения по категориям').click()
  await expect(comparison.getByTestId('comparison-previous')).toHaveText(`План №${first.plan.id}: устарел`)
  await expect(comparison.getByTestId('comparison-current')).toHaveText(`План №${second.plan.id}: черновик`)
  const diff = await expectComparisonMatchesPlans(page, first.plan, second.plan)
  // Ожидаемые числа сценария: они же получились из планов выше.
  await expect(page.getByTestId('comparison-totals').getByTestId('row-store')).toHaveText(/18 уп\.\s*14 уп\.\s*−4/)
  await expect(page.getByTestId('comparison-totals').getByTestId('row-purchase-money')).toHaveText(/860,00 ₽\s*890,00 ₽\s*\+30,00 ₽/)
  expect([diff.before.get('pp-1')!, diff.after.get('pp-1')!].map((g) => [...g.missing.values()].reduce((x, y) => x + y, 0))).toEqual([1, 4])
  await expect(page.getByTestId('compare-pp-1').getByTestId('row-missing')).toHaveText(/1 уп\.\s*4 уп\.\s*\+3/)
  await expect(page.getByTestId('compare-pp-2').getByTestId('row-missing')).toHaveText(/3 уп\.\s*3 уп\.\s*0/)
  await expect(comparison.getByTestId('comparison-reasons')).toContainText('Демо-магазин 1, Молоко 1 л (партия B-MILK): магазин не подтвердил партию')
  const removed = first.plan.lines.find((l) => l.household_id === 'hh-1' && l.batch_id === 'B-MILK')!
  const added = second.plan.lines.find((l) => l.household_id === 'hh-1' && l.category === 'dairy' && l.source === 'purchase')!
  const missing = (p: Plan) => p.deficits.filter((d) => d.household_id === 'hh-1' && d.category === 'dairy').reduce((s, d) => s + d.missing_packs, 0)
  const change = comparison.getByTestId('comparison-replacements').getByTestId('change-hh-1-dairy')
  await expect(change).toContainText(`убрано — Молоко 1 л ${removed.packs} уп. из партии B-MILK (Демо-магазин 1)`)
  await expect(change).toContainText(`Замена — Молоко 1 л ${added.packs} уп., закупка ${rub(added.packs * added.unit_price_kopecks)}`)
  await expect(change).toContainText(`Не закрыто: ${missing(first.plan)} → ${missing(second.plan)} уп.`)
  await expect(comparison.getByTestId('comparison-indirect')).toContainText('Овсяный напиток 1 л 1 уп., закупка')
  // На телефоне таблицы прокручиваются внутри карточки, страница не уезжает вбок.
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)

  // Карта после пересчёта берёт связи из нового плана: 14 уп., молока нет, гречка магазина 2 осталась.
  const map2 = await expectMapMatchesPlan(page, second.plan)
  const planChoices = page.getByRole('group', { name: 'План распределения' })
  await planChoices.getByRole('button', { name: `План №${first.plan.id}` }).click()
  await expect(page.getByTestId('distribution-status')).toHaveText('Устарел — пересчитайте план')
  expect((await expectMapMatchesPlan(page, first.plan)).total).toBe(18)
  await expect(rides.getByTestId('ride-store-packs')).toHaveText('14 уп.')
  await planChoices.getByRole('button', { name: `План №${second.plan.id}` }).click()
  expect((await expectMapMatchesPlan(page, second.plan)).total).toBe(14)
  await expectRidesMatchPlan(page, second.plan, map2.ref)
  await expect(rides.getByTestId('ride-store-packs')).toHaveText('14 уп.')
  await expect(rides.locator('[data-batch="B-MILK"]')).toHaveCount(0)
  await expect(rides.locator('[data-batch="B-OTHER-BUCKWHEAT"]').first()).toBeAttached()
  await rides.screenshot({ path: `screenshots/${test.info().project.name}-26-rides-recalculated.png` })
  expect(map2.total).toBe(14)
  const buckwheat = second.plan.lines.filter((l) => l.batch_id === 'B-OTHER-BUCKWHEAT').reduce((s, l) => s + l.packs, 0)
  expect([...map2.edges].filter(([k]) => k.startsWith('store-2-')).reduce((s, [, n]) => s + n, 0)).toBe(buckwheat)
  await expect(await expectStoreDetails(page, 'store-2', map2.edges, map2.ref)).toContainText('Гречка 800 г')
  const store1 = await expectStoreDetails(page, 'store-1', map2.edges, map2.ref)
  await expect(store1).not.toContainText('Молоко')
  await expectMapFits(page)
  await page.getByTestId('aid-map').screenshot({ path: `screenshots/${test.info().project.name}-21-map-recalculated.png` })
  await shot('16-recall-recalculated')
  await comparison.screenshot({ path: `screenshots/${test.info().project.name}-18-recall-comparison.png` })
  await comparison.getByText('Причины и изменения по категориям').click()
  const source = page.getByRole('button', { name: /^Демо-магазин 1 / }).first()
  await source.click()
  await expect(page.getByTestId('map-store-details')).toHaveCount(0)
  await distributionMode(page, 'По магазинам')
  await expect(page.getByTestId('distribution-stores').getByTestId('map-store-details')).toHaveCount(2)
  await expect(page.getByTestId('distribution-stores').locator('[data-store="store-2"]')).toContainText('Гречка 800 г')
  await distributionMode(page, 'Схема потоков')
  await page.evaluate(() => window.scrollTo(0, 0))
  await shot('27-fund-glass')
  await page.getByTestId('aid-map').screenshot({
    path: `screenshots/${test.info().project.name}-28-flow-graph.png`,
    style: '.top { visibility: hidden; }',
  })

  // Шапка остаётся видимой при прокрутке. Системная настройка даёт сплошной фон.
  const header = page.locator('header.top')
  await expect(header.getByAltText('X5')).toBeVisible()
  await page.getByRole('group', { name: 'Вид распределения' }).evaluate((node) => {
    const headerHeight = document.querySelector('header.top')!.getBoundingClientRect().height
    window.scrollBy(0, node.getBoundingClientRect().top - headerHeight - 5)
  })
  await expect.poll(() => page.evaluate(() => window.scrollY)).toBeGreaterThan(0)
  expect((await header.boundingBox())!.y).toBe(0)
  expect(await header.evaluate((node) => getComputedStyle(node).backdropFilter)).toContain('blur(')
  await page.screenshot({ path: `screenshots/${test.info().project.name}-29-glass-scroll.png` })
  const media = await page.context().newCDPSession(page)
  await media.send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-transparency', value: 'reduce' }] })
  expect(await page.evaluate(() => matchMedia('(prefers-reduced-transparency: reduce)').matches)).toBe(true)
  expect(await header.evaluate((node) => getComputedStyle(node).backdropFilter)).toBe('none')
  expect(await header.evaluate((node) => getComputedStyle(node).backgroundColor)).toBe('rgb(25, 55, 43)')
  await media.send('Emulation.setEmulatedMedia', { features: [] })
  await media.detach()

  await clickVisible(fundButton('Утвердить план'))
  await expect(page.getByTestId('distribution-status')).toHaveText('Утверждено к передаче')
  await expect(page.getByTestId('budget-spent')).toHaveText('890,00 ₽')
  const after = await ledger(page)
  expect(after.stock['B-MILK']).toEqual([40, 0])
  expect(after.stock['B-OTHER-BUCKWHEAT']).toEqual([20 - 7, 8 - 7])
  // Старый черновик остаётся устаревшим и после утверждения нового плана и обновления страницы.
  await expectPointDetails(page, 'pp-1')
  for (let i = 0; i < 2; i++) {
    // Карта — об утверждённом плане №2, выбранный пункт сохраняется после обновления страницы.
    const map3 = await expectMapMatchesPlan(page, second.plan)
    expect(map3.total).toBe(14)
    await expect(page.getByTestId('map-status')).toHaveText(`План №${second.plan.id}: Утверждено к передаче`)
    await expect(page.getByTestId('map-node-point-pp-1')).toHaveAttribute('aria-expanded', 'true')
    await expect(page.getByTestId('map-point-details').getByRole('heading').first()).toHaveText('Пункт выдачи А (условный)')
    const reasons = comparison.getByText('Причины и изменения по категориям')
    if (!await reasons.evaluate((node) => (node.parentElement as HTMLDetailsElement).open)) await reasons.click()
    await expect(comparison.getByTestId('comparison-current')).toHaveText(`План №${second.plan.id}: утверждён`)
    await expect(comparison.getByTestId('comparison-previous')).toHaveText(`План №${first.plan.id}: устарел`)
    await page.getByText(/Предыдущие планы/).click()
    await expect(page.getByTestId(`previous-plan-${first.plan.id}`)).toContainText(`черновик устарел, заменён пересчётом в плане №${second.plan.id}`)
    await expectComparisonMatchesPlans(page, first.plan, second.plan)
    if (i === 0) await page.reload()
  }
  await comparison.screenshot({ path: `screenshots/${test.info().project.name}-19-recall-comparison-approved.png` })
  await expectMapFits(page)
  await page.getByTestId('aid-map').screenshot({ path: `screenshots/${test.info().project.name}-22-map-approved.png` })
  const listed: Plan[] = await (await page.request.get('/api/fund/plans', { headers: FUND })).json()
  expect(listed.find((p) => p.id === first.plan.id)!.status).toBe('draft')

  // Шаг 5. Открываем набор по ссылке на демо-семью 1.
  await returnToStep(4, 'Пересчитайте и утвердите')
  await clickVisible(guideLink('Демо-семья 1'))
  await expect(page).toHaveURL(/#\/family\/hh-1\?demo=5$/)
  for (let i = 0; i < 2; i++) {
    await expect(page.getByTestId('family-point')).toHaveText('Пункт выдачи А (условный)')
    await expect(page.getByTestId('family-status')).toHaveText('Утверждён')
    await expect(page.getByTestId('family-items').getByText('8 уп.', { exact: true })).toBeVisible()
    const handover = page.getByTestId('family-schedule').locator('time')
    await expect(handover).toBeInViewport()
    expect(Date.parse((await handover.getAttribute('datetime'))!)).toBe(Date.parse(second.plan.handover_at))
    await expect(handover).toContainText('09:00 МСК')
    const milk = await expectFamilyProduct(page, 'milk', 'purchase', 2)
    await expect(milk.locator('[data-source="batch"]')).toHaveCount(0)
    await expectFamilyProduct(page, 'buckwheat', 'batch', 2)
    await expectFamilyProduct(page, 'bread', 'batch', 1)
    await expectFamilyProduct(page, 'bread', 'purchase', 1)
    const actual = await expectFamilySetMatchesApi(page, 'demo-hh-1')
    expect(new Set(actual.items.map((item) => item.plan_id))).toEqual(new Set([second.plan.id]))
    await expect(page.getByTestId('need-dairy')).toContainText('Не хватает 2 уп.')
    if (i === 0) await page.reload()
  }
  const breadNeed = page.getByTestId('need-bread')
  const breadSummary = breadNeed.locator('summary')
  await expectClearOfHeader(breadSummary)
  if ((await breadNeed.getAttribute('open')) !== null) await breadSummary.press('Enter')
  await expect(breadNeed).not.toHaveAttribute('open', '')
  await breadSummary.press('Enter')
  await expect(breadNeed).toHaveAttribute('open', '')
  await expect(breadNeed.getByText('В утверждённых наборах 2 из 3 уп.')).toBeVisible()
  await expect(breadNeed.getByText('Хлеб 500 г')).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
  await breadSummary.click()
  await breadSummary.evaluate((summary) => { summary.blur(); window.scrollTo(0, 0) })
  await shot('32-family-after-approval')
  await shot('17-recall-family')
  if (test.info().project.name === 'mobile') await shot(guestMode ? '39-guest-family' : '37-demo-guide-family')

  if (guestMode) {
    expect((await page.context().cookies()).find(({ name }) => name === 'foodimpact_guest')).toEqual(initialCookie)
    const other = await browser.newContext({ baseURL, viewport: { width: 360, height: 740 }, isMobile: true, hasTouch: true })
    try {
      const isolated = await other.newPage()
      const requests: string[] = []
      isolated.on('request', (request) => {
        const path = new URL(request.url()).pathname
        if (path.startsWith('/api/')) requests.push(path)
      })
      // Первый вход сразу в фонд запускает три запроса данных одновременно.
      await isolated.goto('/#/fund')
      await expect(isolated.getByRole('button', { name: 'Рассчитать план' })).toBeVisible()
      expect(requests[0]).toBe('/api/demo/session')
      expect(requests.slice(1).sort()).toEqual(['/api/fund/budget', '/api/fund/plans', '/api/fund/reference'])
      const independentCookie = (await other.cookies()).find(({ name }) => name === 'foodimpact_guest')
      expect(independentCookie).toMatchObject({ httpOnly: true })
      expect(independentCookie?.value === initialCookie?.value).toBe(false)
      expect(await ledger(isolated)).toEqual(initialState)
      expect(await (await isolated.request.get('/api/fund/plans', { headers: FUND })).json()).toEqual([])
      await isolated.goto('/#/family/hh-1')
      await expect(isolated.getByTestId('family-status')).toHaveText('Утверждённого набора пока нет.')
    } finally {
      await other.close()
    }
  }

  await returnToStep(5, 'Посмотрите набор семьи')
  await clickVisible(guideLink('Сравнение рейсов'))
  await expect(page).toHaveURL(/#\/fund\/route\?demo=5$/)
  await expectRideDestination(page)
  await returnToStep(5, 'Посмотрите набор семьи')
  await clickVisible(guideLink('Прогноз на реальных продажах'))
  await expect(page).toHaveURL(/#\/fund\/forecast\?demo=5$/)
  await expect(page.getByRole('heading', { name: 'Прогноз на реальных продажах' })).toBeVisible()
  await returnToStep(5, 'Посмотрите набор семьи')
  expect(errors).toEqual([])
})
