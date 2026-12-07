import type { Plan, Reference } from './api'

export const MINUTE = 60_000
export const BASE = 'base'
export const START_BEFORE_HANDOVER = 120
export const SERVICE_MINUTES = { pickup: 5, dropoff: 5 }
export type Scenario = 'normal' | 'conflict'
type Storage = 'ambient' | 'chilled' | 'frozen'
type Window = readonly [opens: number, closes: number]
type Leg = readonly [km: number, minutes: number]
type Cargo = { batchId: string; name: string; packs: number }
type Shipment = Cargo & { storage: Storage; expires: number }
type Stop = { node: string; kind: 'pickup' | 'dropoff'; cargo: Shipment[]; window: Window; after: string[] }
type StopTime = { node: string; kind: Stop['kind']; cargo: Cargo[]; arrival: number; end: number }
export type Ride = { stops: StopTime[]; km: number; minutes: number; peakPacks: number }
type Failure = { reasons: string[] }
type RouteResult = Ride | Failure
type Link = { store: string | null; point: string | null; cargo: Shipment[]; reasons: string[] }

export type Transport = {
  capacity: number
  vehicleStorage: readonly Storage[]
  pickupWindows: Record<string, Window>
  points: Record<string, { window: Window; storage: readonly Storage[] }>
  legs: Record<string, Readonly<Partial<Record<string, Leg>>>>
}

const WIDE: Window = [0, START_BEFORE_HANDOVER]
const NARROW: Window = [20, 25]
const SUPPORTED = ['ambient', 'chilled'] as const

// Симметричная локальная матрица: [км, мин] для каждой пары условных узлов.
const LEGS: Transport['legs'] = {
  base:      { 'store-1': [4, 12], 'store-2': [5, 14], 'store-3': [6, 16], 'pp-1': [6, 17], 'pp-2': [7, 19] },
  'store-1': { 'store-2': [2, 6], 'store-3': [4, 11], 'pp-1': [4, 11], 'pp-2': [5, 14] },
  'store-2': { 'store-3': [3, 9], 'pp-1': [3, 9], 'pp-2': [4, 11] },
  'store-3': { 'pp-1': [5, 14], 'pp-2': [3, 9] },
  'pp-1': { 'pp-2': [2, 6] },
}

export function demoTransport(scenario: Scenario): Transport {
  const storeWindow = scenario === 'conflict' ? NARROW : WIDE
  return {
    capacity: 24,
    vehicleStorage: SUPPORTED,
    pickupWindows: { 'store-1': storeWindow, 'store-2': storeWindow, 'store-3': WIDE },
    points: { 'pp-1': { window: WIDE, storage: SUPPORTED }, 'pp-2': { window: WIDE, storage: SUPPORTED } },
    legs: LEGS,
  }
}

export const nodeName = (node: string, names: Reference) =>
  node === BASE ? 'База' : names.stores[node] ?? names.pickup_points[node] ?? node

const packs = (cargo: Cargo[]) => cargo.reduce((sum, item) => sum + item.packs, 0)
const unique = (values: string[]) => [...new Set(values)]

function addCargo(cargo: Shipment[], item: Shipment) {
  const existing = cargo.find((shipment) => shipment.batchId === item.batchId)
  if (existing) existing.packs += item.packs
  else cargo.push({ ...item })
}

export function compareRides(plan: Pick<Plan, 'lines' | 'handover_at'>, names: Reference, transport: Transport) {
  const start = Date.parse(plan.handover_at) - START_BEFORE_HANDOVER * MINUTE
  const byLink = new Map<string, Link>()
  let storePacks = 0
  let purchasePacks = 0
  let purchaseKopecks = 0
  for (const line of plan.lines) {
    if (line.source === 'purchase') {
      purchasePacks += line.packs
      purchaseKopecks += line.packs * line.unit_price_kopecks
      continue
    }
    storePacks += line.packs
    const batchId = line.batch_id
    const store = batchId ? names.batch_stores[batchId] ?? null : null
    const point = names.household_points[line.household_id] ?? null
    const key = JSON.stringify([store, point])
    const link = byLink.get(key) ?? { store, point, cargo: [], reasons: [] }
    byLink.set(key, link)
    if (!store) link.reasons.push(`${batchId ?? line.sku_id} — магазин-источник неизвестен.`)
    if (!point) link.reasons.push(`${names.households[line.household_id] ?? line.household_id} — пункт выдачи не назначен.`)
    const batch = batchId ? names.batch_transport?.[batchId] : undefined
    const expires = batch ? Date.parse(batch.expires_at) : NaN
    const storage = batch?.storage
    if (!Number.isFinite(expires)) link.reasons.push(`${batchId ?? line.sku_id} — срок годности неизвестен.`)
    if (storage !== 'ambient' && storage !== 'chilled' && storage !== 'frozen') {
      link.reasons.push(`${batchId ?? line.sku_id} — условия хранения неизвестны.`)
      continue
    }
    if (!batchId || !Number.isFinite(expires)) continue
    addCargo(link.cargo, { batchId, name: names.skus[line.sku_id] ?? line.sku_id, packs: line.packs, storage, expires })
  }
  const links = [...byLink.keys()].sort().map((key) => byLink.get(key)!)
  const solve = (items: Link[]) => findRide(items, start, names, transport)
  const separate = links.map((link) => ({ store: link.store, point: link.point, result: solve([link]) }))
  const combined = links.length ? solve(links) : null
  return { start, storePacks, purchasePacks, purchaseKopecks, separate, combined }
}

function findRide(links: Link[], start: number, names: Reference, transport: Transport): RouteResult {
  const reasons = links.flatMap((link) => link.reasons)
  if (!Number.isFinite(start)) reasons.push('Время передачи в плане неизвестно.')
  const stops = new Map<string, Stop>()
  for (const { store, point, cargo } of links) {
    if (!store || !point) continue
    const pickupWindow = transport.pickupWindows[store]
    const reception = transport.points[point]
    if (!pickupWindow) reasons.push(`${nodeName(store, names)} — нет окна забора.`)
    if (!reception) reasons.push(`${nodeName(point, names)} — нет окна приёмки и условий хранения.`)
    if (!pickupWindow || !reception) continue
    for (const item of cargo) {
      if (!transport.vehicleStorage.includes(item.storage)) reasons.push(`${item.batchId} — в машине нет подходящих условий хранения.`)
      if (!reception.storage.includes(item.storage)) reasons.push(`${item.batchId} — в пункте «${nodeName(point, names)}» нет подходящих условий хранения.`)
    }
    const pickup = stops.get(store) ?? { node: store, kind: 'pickup', cargo: [], window: pickupWindow, after: [] }
    const dropoff = stops.get(point) ?? { node: point, kind: 'dropoff', cargo: [], window: reception.window, after: [] }
    for (const item of cargo) {
      addCargo(pickup.cargo, item)
      addCargo(dropoff.cargo, item)
    }
    dropoff.after.push(store)
    stops.set(store, pickup)
    stops.set(point, dropoff)
  }
  if (reasons.length) return { reasons: unique(reasons) }

  // Полный перебор порядка остановок для небольшой демоматрицы. Выгрузка
  // доступна только после забора всех партий, назначенных в этот пункт.
  const nodes = [...stops.keys()].sort().map((key) => stops.get(key)!)
  const leg = (from: string, to: string) => transport.legs[from]?.[to] ?? transport.legs[to]?.[from]
  const visited = new Set<string>()
  const times: StopTime[] = []
  const search: { best?: Ride; depth: number; reasons: Set<string> } = { depth: -1, reasons: new Set() }
  const reject = (reason: string) => {
    if (times.length < search.depth) return
    if (times.length > search.depth) search.reasons.clear()
    search.depth = times.length
    search.reasons.add(reason)
  }

  const visit = (from: string, minute: number, km: number, load: number, peakPacks: number) => {
    if (visited.size === nodes.length) {
      const back = leg(from, BASE)
      if (!back) {
        reject(`${nodeName(from, names)} — нет расстояния и времени до базы.`)
        return
      }
      const ride = { stops: [...times], km: km + back[0], minutes: minute + back[1], peakPacks }
      const best = search.best
      if (!best || ride.km < best.km || (ride.km === best.km && ride.minutes < best.minutes)) search.best = ride
      return
    }

    for (const stop of nodes) {
      if (visited.has(stop.node) || !stop.after.every((store) => visited.has(store))) continue
      const name = nodeName(stop.node, names)
      const segment = leg(from, stop.node)
      if (!segment) {
        reject(`Нет расстояния и времени между остановками «${nodeName(from, names)}» и «${name}».`)
        continue
      }
      const arrival = minute + segment[1]
      const end = Math.max(arrival, stop.window[0]) + SERVICE_MINUTES[stop.kind]
      if (end > stop.window[1]) {
        reject(`${name} — не удаётся уложиться в окно ${stop.kind === 'pickup' ? 'забора' : 'приёмки'}.`)
        continue
      }
      const size = packs(stop.cargo)
      const nextLoad = load + (stop.kind === 'pickup' ? size : -size)
      if (nextLoad > transport.capacity) {
        reject(`${name} — после погрузки ${nextLoad} уп. при вместимости ${transport.capacity} уп.`)
        continue
      }
      const expired = stop.kind === 'dropoff' && stop.cargo.find((x) => x.expires <= start + end * MINUTE)
      if (expired) {
        reject(`${expired.batchId} — срок годности истекает к завершению выгрузки в пункте «${name}».`)
        continue
      }
      visited.add(stop.node)
      times.push({ node: stop.node, kind: stop.kind, cargo: stop.cargo, arrival, end })
      visit(stop.node, end, km + segment[0], nextLoad, Math.max(peakPacks, nextLoad))
      times.pop()
      visited.delete(stop.node)
    }
  }

  visit(BASE, 0, 0, 0, 0)
  return search.best ?? { reasons: [...search.reasons].sort() }
}
