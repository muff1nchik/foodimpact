export type Batch = {
  id: string; sku_id: string; sku_name: string; category: string; storage: string
  status: string; on_hand_packs: number; available_packs: number; expires_at: string
  allergens: string[] | null; expired: boolean
  intraday_demand_unknown: boolean
  insufficient_history: boolean
  expected_sales_packs: number | null; potential_surplus_packs: number | null
}
export type Budget = { total_kopecks: number; spent_kopecks: number; remaining_kopecks: number }
export type Line = {
  household_id: string; category: string; sku_id: string; source: 'batch' | 'purchase'
  batch_id: string | null; packs: number; unit_price_kopecks: number
}
export type Deficit = { household_id: string; category: string; missing_packs: number; reason: string }
export type Exclusion = { batch_id: string; household_id: string | null; reasons: string[] }
export type PointSummary = {
  pickup_point_id: string | null; name: string | null
  households_total: number; households_helped: number; store_packs: number; purchase_packs: number
  sources: { store_id: string; store_name: string; packs: number }[]
  deficits: { category: string; missing_packs: number }[]; missing_packs: number
}
export type Distribution = {
  plan_id: number; status: 'draft' | 'approved'; points: PointSummary[]
  totals: { store_packs: number; purchase_packs: number; households_helped: number; missing_packs: number }
}
export type Figures = { store_packs: number; purchase_packs: number; purchase_kopecks: number; missing_packs: number }
export type ReplacementSource = {
  source: 'batch' | 'purchase'; sku_id: string; batch_id: string | null
  store_id: string | null; store_name: string | null; packs: number; kopecks: number
}
export type Comparison = {
  previous_plan_id: number; plan_id: number; previous_stale: boolean
  reasons: { code: string; batch_id: string | null; sku_id: string | null; category: string | null; store_id: string | null; store_name: string | null; households: string[] }[]
  totals: { before: Figures & { households_helped: number }; after: Figures & { households_helped: number } }
  points: { pickup_point_id: string | null; name: string | null; before: Figures; after: Figures; deficits: { category: string; before: number; after: number }[] }[]
  replacements: {
    household_id: string; pickup_point_id: string | null; category: string; direct: boolean
    removed: ReplacementSource[]; added: ReplacementSource[]; missing_before: number; missing_after: number
  }[]
}
export type Plan = {
  id: number; status: 'draft' | 'approved'; handover_at: string; purchase_total_kopecks: number
  lines: Line[]; deficits: Deficit[]; exclusions: Exclusion[]; distribution: Distribution
  replaces_plan_id: number | null; replaced_by_plan_id: number | null; stale: boolean; comparison: Comparison | null
}
export type Reference = Record<'households' | 'skus' | 'batches' | 'stores' | 'batch_stores' | 'pickup_points', Record<string, string>> & {
  household_points: Record<string, string | null>
  batch_transport: Record<string, { expires_at: string; storage: string }>
}
export type DemoAccounts = {
  stores: { id: string; name: string; token: string }[]
  households: { id: string; label: string; token: string }[]
}
export type HouseholdSet = {
  household_id: string; label: string; pickup_point: { id: string; name: string } | null
  items: { plan_id: number; handover_at: string; sku_id: string; sku_name: string; source: string; batch_id: string | null; packs: number }[]
  needs: {
    category: string; required_packs: number; covered_packs: number; missing_packs: number; reason: string | null
    purchase_options: { sku_id: string; name: string; price_kopecks: number }[]
  }[]
  excluded: { batch_id: string; sku_name: string; reasons: string[] }[]
}
export type Violation = { code: string; batch_id?: string | null; sku_id?: string; household_id?: string }

export type Experiment = {
  name: string; data_origin: string; seeds: number; not_applicable: Record<string, string>
  scenarios: {
    id: string; budget_kopecks: number
    strategies: { id: string; runs: number; coverage_mean: number; coverage_min_mean: number; spent_kopecks_mean: number; violations: number }[]
  }[]
}

export class ApiError extends Error {
  constructor(readonly code: string, readonly details: Violation[] = []) {
    super(code)
  }
}

async function request(token: string, path: string, method: string, body?: unknown) {
  let response: Response
  try {
    response = await fetch(`/api${path}`, {
      method,
      cache: 'no-store',
      headers: {
        'X-Demo-Token': token,
        'Content-Type': 'application/json',
        ...(path === '/demo/session' && { 'X-Demo-Session': 'open' }),
      },
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  } catch {
    throw new ApiError('network')
  }
  if (!response.ok) {
    const data = await response.json().catch(() => null)
    const code = data?.error ?? (typeof data?.detail === 'string' ? data.detail : response.status === 422 ? 'invalid_input' : 'server')
    throw new ApiError(code, data?.details ?? [])
  }
  return response
}

let sessionReady: Promise<void> | undefined

async function openSession() {
  const open = () => request('', '/demo/session', 'POST')
  if (navigator.locks) await navigator.locks.request('foodimpact-demo-session', open)
  else await open()
}

function prepareSession() {
  // Одна инициализация для запросов страницы, одна за раз между вкладками того же браузера.
  sessionReady ??= openSession().catch((error: unknown) => {
    sessionReady = undefined
    throw error
  })
  return sessionReady
}

export async function api<T>(token: string, path: string, method = 'GET', body?: unknown): Promise<T> {
  await prepareSession()
  const response = await request(token, path, method, body)
  const data = await response.json().catch(() => null)
  if (data === null) throw new ApiError('server')
  return data as T
}
