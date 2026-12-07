import { execFileSync } from 'node:child_process'
import { expect, test } from '@playwright/test'

test.skip(process.env.E2E_GUEST_MODE !== '1', 'Запускается с scripts/e2e.sh --guest')

function isolatedExec(service: string, ...command: string[]) {
  const project = process.env.E2E_COMPOSE_PROJECT
  if (project !== 'foodimpact-e2e') throw new Error('Проверка разрешена только на foodimpact-e2e')
  return execFileSync('docker', [
    'compose', '-p', project, '-f', '../compose.yaml', 'exec', '-T', service, ...command,
  ], { encoding: 'utf-8' }).trim()
}

const sql = (statement: string) => isolatedExec(
  'db', 'psql', '-v', 'ON_ERROR_STOP=1', '-U', 'foodimpact', '-d', 'foodimpact', '-qAtc', statement,
)

test('гостевая сессия: конкурентный лимит, истечение и очистка схем', async ({ playwright, baseURL }) => {
  // Прогон городского сценария мог оставить две сессии на этом же тестовом стенде.
  sql("UPDATE public.guest_sessions SET expires_at = now() - interval '1 second'")
  const guests = await Promise.all(Array.from({ length: 4 }, () => playwright.request.newContext({ baseURL })))
  const sessionUrl = '/api/demo/session'
  const bootstrap = { 'X-Demo-Session': 'open' }
  const fund = { 'X-Demo-Token': 'demo-fund' }
  try {
    const first = await Promise.all(guests.map((guest) => guest.post(sessionUrl, { headers: bootstrap })))
    expect(first.map((response) => response.status()).sort()).toEqual([204, 204, 204, 503])
    expect(sql('SELECT count(*) FROM public.guest_sessions')).toBe('3')
    const denied = guests[first.findIndex((response) => response.status() === 503)]
    expect((await denied.get('/api/fund/budget', { headers: fund })).status()).toBe(428)
    const accepted = guests[first.findIndex((response) => response.status() === 204)]
    const budget = await accepted.get('/api/fund/budget', { headers: fund })
    expect(budget.status()).toBe(200)
    expect(budget.headers()['cache-control']).toBe('no-store')
    const cookie = (await accepted.storageState()).cookies.find(({ name }) => name === 'foodimpact_guest')
    expect(cookie).toMatchObject({ httpOnly: true, sameSite: 'Lax', path: '/api' })

    sql("UPDATE public.guest_sessions SET expires_at = now() - interval '1 second'")
    expect((await accepted.get('/api/fund/budget', { headers: fund })).status()).toBe(428)
    const renewed = await accepted.post(sessionUrl, { headers: bootstrap })
    expect(renewed.status()).toBe(204)
    const replacement = (await accepted.storageState()).cookies.find(({ name }) => name === 'foodimpact_guest')
    expect(replacement?.value === cookie?.value).toBe(false)
    expect(sql('SELECT count(*) FROM public.guest_sessions')).toBe('1')
    expect(sql("SELECT count(*) FROM pg_namespace WHERE nspname ~ '^guest_[0-9a-f]{48}$'")).toBe('1')
    expect(await (await accepted.get('/api/fund/plans', { headers: fund })).json()).toEqual([])
    expect(await (await accepted.get('/api/fund/budget', { headers: fund })).json()).toMatchObject({ spent_kopecks: 0 })
  } finally {
    await Promise.all(guests.map((guest) => guest.dispose()))
  }
})

test('гостевая сессия: флаги cookie на HTTPS и при завершении TLS на прокси', () => {
  sql("UPDATE public.guest_sessions SET expires_at = now() - interval '1 second'")
  // Тестируем выдачу cookie внутри API с реальной тестовой БД. Прокси передаёт HTTP,
  // поэтому настройка жюри принудительно сохраняет Secure при таком запросе.
  expect(isolatedExec('api', 'python', '-c', `
import os
from http.cookies import SimpleCookie
from fastapi import Request
from app.guest import open_session

for scheme, forced in [("https", "0"), ("http", "1")]:
    os.environ["GUEST_COOKIE_SECURE"] = forced
    request = Request({
        "type": "http", "scheme": scheme, "path": "/demo/session",
        "server": ("jury.test", 443 if scheme == "https" else 80),
        "headers": [(b"x-demo-session", b"open")],
    })
    assert request.url.scheme == scheme
    response = open_session(request)
    assert response.status_code == 204
    cookie = SimpleCookie(response.headers["set-cookie"])["foodimpact_guest"]
    assert cookie["httponly"] and cookie["secure"], (scheme, forced)
    assert cookie["samesite"] == "lax" and cookie["path"] == "/api"
    assert cookie["max-age"] == "3600"
print("cookie flags verified")
`)).toBe('cookie flags verified')
})
