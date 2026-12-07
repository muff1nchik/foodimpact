import { expect, type Locator, type Page } from '@playwright/test'
import type { HouseholdSet } from '../src/api'

export async function expectFamilyProduct(scope: Page | Locator, sku: string, source: 'batch' | 'purchase', packs: number) {
  const row = scope.locator(`[data-sku="${sku}"]`)
  await expect(row).toBeVisible()
  const label = row.locator(`[data-source="${source}"]`)
  await expect(label).toContainText(source === 'batch' ? 'Из магазина' : 'Закупка фонда')
  await expect(label).toHaveAttribute('data-packs', String(packs))
  return row
}

export async function expectFamilySetMatchesApi(page: Page, token: string) {
  const response = await page.request.get('/api/household/set', { headers: { 'X-Demo-Token': token } })
  expect(response.ok()).toBe(true)
  const data: HouseholdSet = await response.json()
  const key = (plan: number, date: string, sku: string, source: string) =>
    JSON.stringify([plan, Date.parse(date), sku, source])
  const packs: Record<string, number> = {}
  for (const item of data.items) {
    const id = key(item.plan_id, item.handover_at, item.sku_id, item.source)
    packs[id] = (packs[id] ?? 0) + item.packs
  }
  const handovers = page.getByTestId('family-handover')
  await expect(handovers).toHaveCount(new Set(data.items.map((item) => `${item.plan_id}/${item.handover_at}`)).size)
  const actual: Record<string, number> = {}
  for (const group of await handovers.all()) {
    const planId = Number(await group.getAttribute('data-plan'))
    const date = (await group.locator('time').getAttribute('datetime'))!
    await expect(group.getByRole('heading')).toContainText(`План №${planId}`)
    for (const row of await group.locator('[data-sku]').all()) {
      const sku = (await row.getAttribute('data-sku'))!
      let total = 0
      for (const source of await row.locator('[data-source]').all()) {
        const id = key(planId, date, sku, (await source.getAttribute('data-source'))!)
        const count = Number(await source.getAttribute('data-packs'))
        expect(actual[id]).toBeUndefined()
        actual[id] = count
        total += count
      }
      await expect(row.getByTestId('family-product-quantity')).toHaveText(`${total} уп.`)
    }
  }
  expect(actual).toEqual(packs)
  const dates = [...await page.getByTestId('family-schedule').locator('time').evaluateAll((times) =>
    times.map((time) => Date.parse(time.getAttribute('datetime')!)),
  )].sort()
  expect(dates).toEqual([...new Set(data.items.map((item) => `${item.plan_id}/${item.handover_at}`))]
    .map((id) => Date.parse(id.slice(id.indexOf('/') + 1))).sort())
  if (data.pickup_point) await expect(page.getByTestId('family-point')).toHaveText(data.pickup_point.name)
  return data
}
