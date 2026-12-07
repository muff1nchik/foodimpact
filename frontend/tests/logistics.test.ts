import assert from 'node:assert/strict'
import { test } from 'node:test'
import type { Line, Plan, Reference } from '../src/api.ts'
import { compareRides, demoTransport, MINUTE, type Ride } from '../src/logistics.ts'

const handover_at = '2026-12-06T09:00:00+03:00'
const reference = (): Reference => ({
  households: { a: 'Семья А', a2: 'Семья А2', b: 'Семья Б' },
  skus: { milk: 'Молоко', grain: 'Крупа' },
  batches: {},
  stores: { 'store-1': 'Магазин 1', 'store-2': 'Магазин 2' },
  batch_stores: { M: 'store-1', G: 'store-2' },
  household_points: { a: 'pp-1', a2: 'pp-1', b: 'pp-2' },
  pickup_points: { 'pp-1': 'Пункт А', 'pp-2': 'Пункт Б' },
  batch_transport: {
    M: { expires_at: '2026-12-07T09:00:00+03:00', storage: 'chilled' },
    G: { expires_at: '2026-12-07T09:00:00+03:00', storage: 'ambient' },
  },
})

function line(household_id: string, batch_id: 'M' | 'G', packs: number): Line {
  return {
    household_id, batch_id, packs, source: 'batch', unit_price_kopecks: 0,
    sku_id: batch_id === 'M' ? 'milk' : 'grain', category: batch_id === 'M' ? 'dairy' : 'grain',
  }
}

const purchase: Line = {
  household_id: 'a', sku_id: 'grain', category: 'grain', source: 'purchase', batch_id: null,
  packs: 30, unit_price_kopecks: 200,
}
const plan = (lines: Line[]): Pick<Plan, 'lines' | 'handover_at'> => ({ lines, handover_at })
const city = plan([line('a', 'M', 4), line('a2', 'M', 2), line('b', 'M', 3), line('a', 'G', 4), line('b', 'G', 3), purchase])

function feasible(result: ReturnType<typeof compareRides>['combined']): Ride {
  assert.ok(result && 'stops' in result, JSON.stringify(result))
  return result
}

function unavailable(result: ReturnType<typeof compareRides>['combined']) {
  assert.ok(result && 'reasons' in result, JSON.stringify(result))
  return result.reasons.join(' ')
}

const manifest = (rides: Ride[]) => {
  const totals = new Map<string, number>()
  for (const ride of rides) {
    for (const stop of ride.stops.filter((item) => item.kind === 'dropoff')) {
      for (const item of stop.cargo) {
        const key = `${stop.node}:${item.batchId}`
        totals.set(key, (totals.get(key) ?? 0) + item.packs)
      }
    }
  }
  return Object.fromEntries(totals)
}

test('same cargo, four links vs one shorter ride; purchases take no vehicle space', () => {
  const normal = demoTransport('normal')
  const result = compareRides(city, reference(), normal)
  const separate = result.separate.map((link) => feasible(link.result))
  const ride = feasible(result.combined)
  assert.equal(result.storePacks, 16)
  assert.equal(result.purchasePacks, 30)
  assert.equal(result.purchaseKopecks, 6000)
  assert.deepEqual(separate.map(({ km, minutes }) => [km, minutes]), [[14, 50], [16, 55], [14, 50], [16, 54]])
  assert.deepEqual([ride.km, ride.minutes, ride.peakPacks], [18, 72, 16])
  assert.deepEqual(ride.stops.map((stop) => stop.node), ['store-1', 'store-2', 'pp-1', 'pp-2'])
  assert.deepEqual(ride.stops[0].cargo.map(({ batchId, packs }) => [batchId, packs]), [['M', 9]])
  const expected = { 'pp-1:M': 6, 'pp-2:M': 3, 'pp-1:G': 4, 'pp-2:G': 3 }
  assert.deepEqual(manifest(separate), expected)
  assert.deepEqual(manifest([ride]), expected)
  assert.deepEqual(compareRides(city, reference(), normal), result)
})

test('overlapping pickup windows make the combined ride impossible; separate rides wait', () => {
  const result = compareRides(city, reference(), demoTransport('conflict'))
  assert.match(unavailable(result.combined), /окно забора/)
  assert.deepEqual(result.separate.map(({ result }) => {
    const ride = feasible(result)
    const pickup = ride.stops[0]
    return [pickup.arrival, pickup.end, ride.minutes]
  }), [[12, 25, 58], [12, 25, 63], [14, 25, 56], [14, 25, 60]])
})

test('capacity checks the accumulated load and clears it on each dropoff', () => {
  const transport = { ...demoTransport('normal'), capacity: 7 }
  const shared = compareRides(plan([line('a', 'M', 7), line('a', 'G', 7)]), reference(), transport)
  assert.match(unavailable(shared.combined), /14 уп. при вместимости 7 уп./)
  assert.ok(shared.separate.every(({ result }) => feasible(result).peakPacks === 7))
  const distinct = compareRides(plan([line('a', 'M', 7), line('b', 'G', 7)]), reference(), transport)
  const ride = feasible(distinct.combined)
  assert.deepEqual(ride.stops.map((s) => s.kind), ['pickup', 'dropoff', 'pickup', 'dropoff'])
  assert.equal(ride.peakPacks, 7)
})

test('dropoff includes waiting, must end inside reception window and strictly before expiration', () => {
  const ref = reference()
  const transport = demoTransport('normal')
  transport.points['pp-1'].window = [40, 45]
  const input = plan([line('a', 'M', 2)])
  const first = compareRides(input, ref, transport)
  const stop = feasible(first.combined).stops[1]
  assert.deepEqual([stop.arrival, stop.end], [28, 45])
  ref.batch_transport.M.expires_at = new Date(first.start + 45 * MINUTE).toISOString()
  assert.match(unavailable(compareRides(input, ref, transport).combined), /срок годности истекает/)
  ref.batch_transport.M.expires_at = new Date(first.start + 46 * MINUTE).toISOString()
  feasible(compareRides(input, ref, transport).combined)
  transport.points['pp-1'].window = [40, 44]
  assert.match(unavailable(compareRides(input, ref, transport).combined), /окно приёмки/)
})

test('checks storage in the vehicle and at each destination, with explicit reasons', () => {
  const transport = demoTransport('normal')
  const ref = reference()
  ref.batch_transport.M.storage = 'frozen'
  const input = plan([line('a', 'M', 1), line('b', 'G', 2)])
  const result = compareRides(input, ref, transport)
  assert.match(unavailable(result.combined), /в машине нет подходящих условий хранения/)
  assert.match(unavailable(result.combined), /в пункте «Пункт А» нет подходящих условий хранения/)
  feasible(result.separate[1].result)
  assert.match(
    unavailable(compareRides(input, ref, { ...transport, vehicleStorage: ['ambient', 'frozen'] }).combined),
    /в пункте «Пункт А» нет подходящих условий хранения/,
  )
})

test('missing metadata, destination, windows or legs fail closed and preserve unaffected links', () => {
  const ref = reference()
  const transport = demoTransport('normal')
  const input = plan([line('a', 'M', 1), line('b', 'G', 2)])
  delete ref.batch_transport.M
  let result = compareRides(input, ref, transport)
  assert.match(unavailable(result.combined), /срок годности неизвестен.*условия хранения неизвестны/)
  feasible(result.separate[1].result)
  ref.household_points.a = null
  delete transport.pickupWindows['store-2']
  result = compareRides(input, ref, transport)
  assert.match(unavailable(result.combined), /пункт выдачи не назначен.*нет окна забора/)
  const withoutLeg = { ...demoTransport('normal'), legs: { base: { 'store-2': [5, 14], 'pp-2': [7, 19] } } } as const
  assert.match(unavailable(compareRides(plan([line('b', 'G', 2)]), ref, withoutLeg).combined), /нет расстояния и времени/i)
})

test('purchase-only and empty plans have zero store rides', () => {
  for (const lines of [[], [purchase]]) {
    const result = compareRides(plan(lines), reference(), demoTransport('normal'))
    assert.equal(result.combined, null)
    assert.deepEqual(result.separate, [])
    assert.equal(result.storePacks, 0)
  }
})
